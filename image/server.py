"""Image page for AI บ้านนุ้ย Kit: text to image, edit, up to 4 reference images, LoRA. Linux + NVIDIA 16GB.

    uvicorn image.server:app --host 127.0.0.1 --port 8201     (env KIT_MODELCTL, KIT_IMAGE_URL, KIT_IMAGES)

POST /api/generate (multipart: prompt, width, height, seed, lora, images x1-4) streams small events:
{"stage":"opening"} while modelctl starts the model, {"stage":"generating","progress"}, then
{"stage":"done","image":"/api/result/<id>","seed","elapsed"} or {"error"} in Thai. The picture is saved in KIT_IMAGES."""
import json
import os
from pathlib import Path
from urllib.parse import urlparse

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

HERE = Path(__file__).resolve().parent
STATIC = HERE / "static"
LOCAL_HOSTS = ["127.0.0.1", "localhost", "testserver"]
MODEL = "flux2-klein-4b"
LORAS = json.loads((HERE / "loras.json").read_text())
MAX_REFS = 4
MAX_UPLOAD = 30 * 2**20
DOWN = "ติดต่อ modelctl ไม่ได้ ลองสั่ง ./start.sh ใหม่"


def create_app(modelctl: str, transport: httpx.AsyncBaseTransport | None = None, model_url: str | None = None,
               out_dir: Path | None = None) -> FastAPI:
    model_url = (model_url or os.environ.get("KIT_IMAGE_URL", "http://127.0.0.1:8093")).rstrip("/")
    out = Path(out_dir or os.environ.get("KIT_IMAGES", HERE.parent / "images"))
    app = FastAPI(title="AI บ้านนุ้ย · ทำรูป")
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=LOCAL_HOSTS)

    @app.middleware("http")
    async def same_machine_only(request: Request, call_next):
        origin = request.headers.get("origin")
        if origin and urlparse(origin).hostname not in LOCAL_HOSTS:
            return JSONResponse({"detail": "requests from other web sites are refused"}, status_code=403)
        return await call_next(request)

    client = lambda: httpx.AsyncClient(base_url=modelctl, transport=transport, timeout=httpx.Timeout(None, connect=5))

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/loras")
    def loras():
        return LORAS

    @app.get("/api/result/{rid}")
    def result(rid: str):
        path = out / f"{rid}.png"
        if not rid.isalnum() or not path.is_file():
            raise HTTPException(404, "ไม่มีรูปนี้")
        return FileResponse(path, media_type="image/png")

    @app.post("/api/generate")
    async def generate(request: Request):
        form = await request.form(max_files=MAX_REFS + 1)
        prompt = str(form.get("prompt") or "").strip()
        if not prompt:
            raise HTTPException(422, "พิมพ์ prompt ก่อน")
        images = [(f.filename or "ref.png", await f.read()) for f in form.getlist("images") if getattr(f, "filename", None) or getattr(f, "size", 0)]
        if len(images) > MAX_REFS:
            raise HTTPException(422, f"แนบรูปอ้างอิงได้สูงสุด {MAX_REFS} รูป")
        if any(len(b) > MAX_UPLOAD for _, b in images):
            raise HTTPException(422, "รูปอ้างอิงใหญ่เกิน 30MB")
        lora = str(form.get("lora") or "")
        spec = next((l for l in LORAS if l["name"] == lora), None) if lora else None
        if lora and not spec:
            raise HTTPException(422, f"ไม่มี LoRA ชื่อ {lora}")
        if spec and spec["edit"] and not images:
            raise HTTPException(422, f"LoRA {spec['title']} ใช้ตอนแก้รูป ต้องแนบรูป 1 รูป")
        data = {"prompt": prompt, "width": str(int(form.get("width") or 1024)), "height": str(int(form.get("height") or 1024))}
        if str(form.get("seed") or "").strip():
            data["seed"] = str(int(form["seed"]))
        if spec:
            data["loras"] = json.dumps([{"name": spec["name"], "scale": spec["scale"]}])
        ev = lambda d: f"data: {json.dumps(d, ensure_ascii=False)}\n\n"

        async def gen():
            lease = None
            try:
                async with client() as c:
                    yield ev({"stage": "opening"})
                    r = await c.post(f"/models/{MODEL}/acquire", params={"ttl": 900, "wait": 600})
                    if r.status_code != 200:
                        yield ev({"error": f"เปิดโมเดลทำรูปไม่ได้ ({r.status_code}) ถ้าแชตกำลังใช้การ์ดอยู่ รอให้เสร็จก่อน"})
                        return
                    lease = r.json()["lease"]
                    files = [("images", (n, b, "application/octet-stream")) for n, b in images]
                    async with c.stream("POST", f"{model_url}/generate", data=data, files=files or None) as m:
                        if m.status_code != 200:
                            yield ev({"error": f"โมเดลตอบ {m.status_code}: {(await m.aread()).decode(errors='replace')[:200]}"})
                            return
                        async for line in m.aiter_lines():
                            if not line.strip():
                                continue
                            e = json.loads(line)
                            if e["stage"] == "error":
                                yield ev({"error": e.get("error", "สร้างรูปไม่สำเร็จ")})
                                return
                            if e["stage"] != "done":
                                yield ev(e)
                                continue
                            png = await c.get(f"{model_url}/result/{e['id']}")
                            out.mkdir(parents=True, exist_ok=True)
                            (out / f"{e['id']}.png").write_bytes(png.content)
                            yield ev({"stage": "done", "image": f"/api/result/{e['id']}", "seed": e["seed"],
                                      "width": e["width"], "height": e["height"], "elapsed": e["elapsed"]})
            except httpx.HTTPError:
                yield ev({"error": DOWN})
            finally:
                if lease:
                    try:
                        async with client() as c:
                            await c.post(f"/models/{MODEL}/release", params={"lease": lease})
                    except httpx.HTTPError:
                        pass

        return StreamingResponse(gen(), media_type="text/event-stream")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


app = create_app(os.environ.get("KIT_MODELCTL", "http://127.0.0.1:8095"))
