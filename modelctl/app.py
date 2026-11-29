"""modelctl (AI บ้านนุ้ย Kit): starts one local model server on demand and stops it when nobody uses it.

Runs on the host (Linux or Mac), next to the GPU. Clients hold a lease while they use a model; the last
release stops it, and a lease runs out by itself when a client dies. Only one model is loaded at a time:
asking for another model stops the loaded one when nobody holds it, otherwise the request waits.

    POST /models/{name}/acquire?ttl=900&wait=600   start if needed (or wait), then {"lease", "model"}
    POST /models/{name}/renew?lease=ID&ttl=900     push the lease deadline out
    POST /models/{name}/release?lease=ID           give it back
    POST /models/{name}/stop                       stop it when no lease holds it
    GET  /models                                   state of every model
    GET  /v1/models, POST /v1/chat/completions     OpenAI-style API; a request leases the model for itself

Only models listed in the catalog can be started: clients send a name, never a command.
Catalog entries may use {models} (model folder), {kit} (kit folder) and ~ in argv / requires / cwd.

    uvicorn modelctl.app:app --host 127.0.0.1 --port 8095
Environment: KIT_CATALOG, KIT_MODELS, KIT_DIR, KIT_LOG_DIR, KIT_LEASE_TTL."""
import json
import os
import subprocess
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlparse

import asyncio

import anyio
import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .managed_server import ManagedServer

KIT = Path(__file__).resolve().parents[1]
LOCAL_HOSTS = ["127.0.0.1", "localhost", "testserver"]      # testserver = FastAPI's TestClient


class Controller:
    def __init__(self, catalog_path: Path, models_dir: Path, kit_dir: Path, log_dir: Path, default_ttl=900.0, reaper_interval=5.0):
        self.subs = {"{models}": str(models_dir), "{kit}": str(kit_dir)}
        self.catalog = json.loads(Path(catalog_path).read_text())
        self.default_ttl = default_ttl
        log_dir.mkdir(parents=True, exist_ok=True)
        self.servers: dict[str, ManagedServer] = {}
        self.leases: dict[str, dict[str, float]] = {}
        self.lock = threading.Condition()
        for name, cfg in self.catalog.items():
            argv = [self.expand(a) for a in cfg["argv"]]
            reqs = self.requires(name)
            cmd = (lambda argv=argv, reqs=reqs: argv if all(os.path.exists(r) for r in reqs) else None)
            cwd = self.expand(cfg["cwd"]) if cfg.get("cwd") else None
            self.servers[name] = ManagedServer(name, cfg["health_url"], cmd, log_dir / f"{name}.log",
                                               float(cfg.get("start_timeout", 240)), cwd=cwd)
            self.leases[name] = {}
        for name in self.catalog:      # a container left by a hard-killed modelctl would hold the VRAM
            self._clean(name)
        self._stop = threading.Event()
        threading.Thread(target=self._reaper, args=(reaper_interval,), daemon=True).start()

    def _clean(self, name: str) -> None:
        """Run the entry's stop_cmd (Linux: docker rm -f kit-llama-PORT). SIGTERM to the docker CLI usually stops the
        container, but a CLI killed after the 15 s grace leaves it running; this makes sure nothing holds the card."""
        cmd = self.catalog[name].get("stop_cmd")
        if cmd:
            subprocess.run([self.expand(a) for a in cmd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def _force_stop(self, name: str) -> None:
        self.servers[name].force_stop()
        self._clean(name)

    def expand(self, s: str) -> str:
        for k, v in self.subs.items():
            s = s.replace(k, v)
        return os.path.expanduser(s)

    def requires(self, name: str) -> list[str]:
        return [self.expand(r) for r in self.catalog[name].get("requires", [])]

    def lease_count(self, name: str) -> int:
        with self.lock:
            return len(self.leases[name])

    def state(self, name: str) -> str:
        s = self.servers[name]
        if s.running():
            return "running"
        return "stopped" if s.available() else "unavailable"

    def _busy_other(self, name: str) -> str | None:
        return next((n for n, ls in self.leases.items() if n != name and ls), None)

    def acquire(self, name: str, ttl: float, wait: float) -> str:
        if name not in self.servers:
            raise HTTPException(404, f"no model named {name}")
        server = self.servers[name]
        if not server.available():
            raise HTTPException(409, f"{name} is unavailable: a required file is missing (run doctor)")
        deadline = time.time() + wait
        with self.lock:
            while (other := self._busy_other(name)) is not None:
                left = deadline - time.time()
                if left <= 0:
                    raise HTTPException(409, f"{other} is in use; try again when it is released")
                self.lock.wait(timeout=min(left, 1.0))
            idle = [n for n, s in self.servers.items() if n != name and s.started_by_us and not self.leases[n]]
            lease = uuid.uuid4().hex
            self.leases[name][lease] = time.time() + ttl   # reserve before the slow start
        for n in idle:                                      # one model at a time: stop idle ones we started (outside the lock)
            self._force_stop(n)
        if not server.running():
            self._clean(name)                               # a leftover container with this name would block the start
        if not server.acquire():
            with self.lock:
                self.leases[name].pop(lease, None)
                self.lock.notify_all()
            raise HTTPException(503, f"{name} did not start; see logs/{name}.log")
        return lease

    def renew(self, name: str, lease: str, ttl: float) -> None:
        with self.lock:
            if lease not in self.leases.get(name, {}):
                raise HTTPException(404, "unknown lease")
            self.leases[name][lease] = time.time() + ttl

    def release(self, name: str, lease: str) -> None:
        with self.lock:
            if self.leases.get(name, {}).pop(lease, None) is None:
                return
            self.lock.notify_all()
        server = self.servers[name]
        server.release()
        if server.users == 0:
            self._clean(name)

    def stop(self, name: str) -> bool:
        with self.lock:
            if self.leases.get(name):
                return False
        self._force_stop(name)
        return True

    def _reaper(self, every: float) -> None:
        while not self._stop.wait(every):
            now = time.time()
            with self.lock:
                dead = [(n, l) for n, ls in self.leases.items() for l, d in ls.items() if d < now]
            for n, l in dead:
                self.release(n, l)

    def shutdown(self) -> None:
        self._stop.set()
        for n in self.servers:
            self._force_stop(n)


def create_app(catalog_path: Path, models_dir: Path, kit_dir: Path = KIT, log_dir: Path | None = None,
               default_ttl: float = 900.0, reaper_interval: float = 5.0) -> FastAPI:
    ctl = Controller(Path(catalog_path), Path(models_dir), Path(kit_dir), Path(log_dir or Path(kit_dir) / "logs"),
                     default_ttl, reaper_interval)
    @asynccontextmanager
    async def lifespan(_app):
        yield
        ctl.shutdown()      # never leave a model holding the VRAM after modelctl stops

    app = FastAPI(title="modelctl (AI บ้านนุ้ย Kit)", lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=LOCAL_HOSTS)

    @app.middleware("http")
    async def same_machine_only(request: Request, call_next):
        """A web page in the viewer's browser must not drive this API: refuse requests whose Origin is another site."""
        origin = request.headers.get("origin")
        if origin and urlparse(origin).hostname not in LOCAL_HOSTS:
            return JSONResponse({"detail": "requests from other web sites are refused"}, status_code=403)
        return await call_next(request)
    app.state.ctl = ctl

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/models")
    def models():
        return {n: {"state": ctl.state(n), "title": c.get("title", n), "port": c.get("port"), "license": c.get("license"),
                    "leases": ctl.lease_count(n)} for n, c in ctl.catalog.items()}

    @app.post("/models/{name}/acquire")
    def acquire(name: str, ttl: float = default_ttl, wait: float = 600.0):
        return {"lease": ctl.acquire(name, ttl, wait), "model": name}

    @app.post("/models/{name}/renew")
    def renew(name: str, lease: str, ttl: float = default_ttl):
        ctl.renew(name, lease, ttl)
        return {"ok": True}

    @app.post("/models/{name}/release")
    def release(name: str, lease: str):
        ctl.release(name, lease)
        return {"ok": True}

    @app.post("/models/{name}/stop")
    def stop(name: str):
        if name not in ctl.servers:
            raise HTTPException(404, f"no model named {name}")
        if not ctl.stop(name):
            raise HTTPException(409, f"{name} is in use")
        return {"ok": True}

    @app.get("/v1/models")
    def v1_models():
        return {"object": "list", "data": [{"id": n, "object": "model", "owned_by": "local", "title": c.get("title", n)}
                                           for n, c in ctl.catalog.items() if c.get("api", "openai-chat") == "openai-chat"]}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        if not request.headers.get("content-type", "").startswith("application/json"):
            raise HTTPException(415, "send JSON (Content-Type: application/json)")
        body = await request.json()
        name = body.get("model")
        if name not in ctl.catalog:
            raise HTTPException(404, f"no model named {name}")
        task = asyncio.ensure_future(anyio.to_thread.run_sync(ctl.acquire, name, ctl.default_ttl, 600.0))
        try:
            lease = await asyncio.shield(task)
        except asyncio.CancelledError:      # the viewer left while the model was opening: give the lease back when it arrives
            task.add_done_callback(lambda t: t.cancelled() or t.exception() or ctl.release(name, t.result()))
            raise
        url = f"http://127.0.0.1:{ctl.catalog[name]['port']}/v1/chat/completions"
        client = httpx.AsyncClient(timeout=httpx.Timeout(None, connect=10))

        async def done():
            await client.aclose()
            await anyio.to_thread.run_sync(ctl.release, name, lease)

        try:
            if body.get("stream"):
                upstream = await client.send(client.build_request("POST", url, json=body), stream=True)
            else:
                r = await client.post(url, json=body)
                await done()
                return JSONResponse(r.json(), status_code=r.status_code)
        except httpx.HTTPError as e:
            await done()
            raise HTTPException(502, f"ติดต่อโมเดล {name} ไม่ได้ ({e.__class__.__name__})")
        except BaseException:
            await done()
            raise

        async def relay():
            try:
                async for chunk in upstream.aiter_raw():
                    yield chunk
            finally:
                await upstream.aclose()
                await done()

        return StreamingResponse(relay(), status_code=upstream.status_code, media_type="text/event-stream")

    return app


def _from_env() -> FastAPI:
    kit = Path(os.environ.get("KIT_DIR", KIT))
    return create_app(Path(os.environ.get("KIT_CATALOG", kit / "config" / "catalog.json")),
                      Path(os.path.expanduser(os.environ.get("KIT_MODELS", "~/ai-baannui/models"))), kit,
                      Path(os.environ.get("KIT_LOG_DIR", kit / "logs")), float(os.environ.get("KIT_LEASE_TTL", "900")))


app = _from_env() if os.environ.get("KIT_CATALOG") or (KIT / "config" / "catalog.json").is_file() else None
