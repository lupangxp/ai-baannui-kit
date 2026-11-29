"""Thai chat page for AI บ้านนุ้ย Kit. Talks to modelctl's OpenAI-style API on this machine.

    uvicorn text.server:app --host 127.0.0.1 --port 8200      (env KIT_MODELCTL, default http://127.0.0.1:8095)

POST /api/chat streams small events: {"status"} while the model opens, {"delta"} per piece of text,
{"done", "tok_s"} at the end, {"error"} in Thai when something fails."""
import json
import os
from pathlib import Path
from urllib.parse import urlparse

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware
from fastapi.staticfiles import StaticFiles

STATIC = Path(__file__).with_name("static")
KIT = Path(__file__).resolve().parents[1]
LOCAL_HOSTS = ["127.0.0.1", "localhost", "testserver"]
DOWN = "ติดต่อ modelctl ไม่ได้ ลองสั่ง ./start.sh ใหม่"


def create_app(modelctl: str, transport: httpx.AsyncBaseTransport | None = None, hardware: Path | None = None) -> FastAPI:
    app = FastAPI(title="AI บ้านนุ้ย · แชต")
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=LOCAL_HOSTS)

    @app.middleware("http")
    async def same_machine_only(request: Request, call_next):
        origin = request.headers.get("origin")
        if origin and urlparse(origin).hostname not in LOCAL_HOSTS:
            return JSONResponse({"detail": "requests from other web sites are refused"}, status_code=403)
        return await call_next(request)

    def default_model():
        try:
            return json.loads(Path(hardware or KIT / "config" / "hardware.json").read_text()).get("default")
        except (OSError, ValueError):
            return None
    client = lambda: httpx.AsyncClient(base_url=modelctl, transport=transport, timeout=httpx.Timeout(None, connect=5))

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/models")
    async def models():
        try:
            async with client() as c:
                ms = (await c.get("/models")).json()
        except httpx.HTTPError:
            return {"default": None, "models": [], "error": DOWN}
        return {"default": default_model(), "models": [{"id": k, "title": v.get("title", k), "state": v.get("state")} for k, v in ms.items() if v.get("state") != "unavailable"]}

    @app.post("/api/chat")
    async def chat(request: Request):
        body = await request.json()
        ev = lambda d: f"data: {json.dumps(d, ensure_ascii=False)}\n\n"

        async def gen():
            try:
                async with client() as c:
                    state = ((await c.get("/models")).json().get(body["model"]) or {}).get("state")
                    if state != "running":
                        yield ev({"status": "กำลังเปิดโมเดล"})
                    req = {"model": body["model"], "messages": body.get("messages", []), "stream": True,
                           "stream_options": {"include_usage": True}}
                    tok_s = None
                    async with c.stream("POST", "/v1/chat/completions", json=req) as r:
                        if r.status_code != 200:
                            yield ev({"error": f"โมเดลตอบ {r.status_code}: {(await r.aread()).decode(errors='replace')[:200]}"})
                            return
                        async for line in r.aiter_lines():
                            if not line.startswith("data: ") or line == "data: [DONE]":
                                continue
                            d = json.loads(line[6:])
                            tok_s = (d.get("timings") or {}).get("predicted_per_second", tok_s)
                            for ch in d.get("choices") or []:
                                if (ch.get("delta") or {}).get("content"):
                                    yield ev({"delta": ch["delta"]["content"]})
                    yield ev({"done": True, "tok_s": round(tok_s, 1) if tok_s else None})
            except httpx.HTTPError:
                yield ev({"error": DOWN})

        return StreamingResponse(gen(), media_type="text/event-stream")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


app = create_app(os.environ.get("KIT_MODELCTL", "http://127.0.0.1:8095"))
