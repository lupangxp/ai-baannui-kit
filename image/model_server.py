"""FLUX.2 Klein 4B model server (diffusers, CUDA). Started by modelctl, not by hand.

Black Forest Labs Klein 4B, Apache 2.0. Distilled: 4 steps, guidance 1. Text to image and editing from
1-4 reference images, plus LoRA files from FLUX2_LORAS. Weights are read only from disk.
Derived from the producer's imagegen server, cut down to the 4B model.

  GET  /health
  GET  /loras
  POST /generate   multipart, NDJSON events, then GET /result/{id} for the PNG
"""
import json
import os
import queue
import random
import shutil
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse

VARIANTS = {
    "4b": {
        "id": "flux2",
        "resident": "gpu",
        "default_path": "/models/flux2-klein-4b",
        "markers": (
            "model_index.json",
            "transformer/diffusion_pytorch_model.safetensors",
            "text_encoder/model-00002-of-00002.safetensors",
            "vae/diffusion_pytorch_model.safetensors",
        ),
    },
}

_VARIANT = os.environ.get("FLUX2_VARIANT", "4b")
if _VARIANT not in VARIANTS:
    raise RuntimeError(f"FLUX2_VARIANT must be one of {sorted(VARIANTS)}, not {_VARIANT!r}")
_SPEC = VARIANTS[_VARIANT]
MODEL_ID = _SPEC["id"]
MODEL_PATH = os.path.expanduser(os.environ.get("FLUX2_MODEL", _SPEC["default_path"]))
RESIDENT = os.environ.get("FLUX2_RESIDENT", _SPEC["resident"])
LORA_DIR = Path(os.path.expanduser(os.environ.get("FLUX2_LORAS", "/loras")))
TERMINAL = ("done", "error", "cancelled")
RESULTS = Path(tempfile.mkdtemp(prefix=f"{MODEL_ID}-"))
class _CountingExecutor(ThreadPoolExecutor):
    """Counts work from the moment it is accepted until its future finishes, queue time and model load included.

    GET /slots reads the counter under its own lock, never the GPU thread, so it answers during a job.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._count_lock = threading.Lock()
        self._count = 0

    def submit(self, fn, /, *args, **kwargs):
        with self._count_lock:
            self._count += 1
        try:
            future = super().submit(fn, *args, **kwargs)
        except BaseException:
            self._finished()
            raise
        future.add_done_callback(lambda _: self._finished())
        return future

    def _finished(self):
        with self._count_lock:
            self._count -= 1

    @property
    def busy(self) -> bool:
        with self._count_lock:
            return self._count > 0


_gpu = _CountingExecutor(max_workers=1, thread_name_prefix=MODEL_ID)
_pipe = None
_transformer_cache = None
# Total-device target, including workspace and other GPU allocations. Zero restores
# the original offload. `cache` residency enables the same budget for 4B with LoRA.
VRAM_GB = float(os.environ.get("FLUX2_VRAM_GB", "14" if RESIDENT == "cache" else "0"))
WORKSPACE_GB = float(os.environ.get("FLUX2_WORKSPACE_GB", "2"))
_active_loras: tuple[tuple[str, float], ...] = ()
MAX_REFERENCES = 4


class Cancelled(Exception):
    pass


def _ready() -> bool:
    root = Path(MODEL_PATH)
    return all((root / rel).is_file() for rel in _SPEC["markers"])


def _lora_files() -> dict[str, Path]:
    if not LORA_DIR.is_dir():
        return {}
    return {p.stem: p for p in sorted(LORA_DIR.glob("*.safetensors"))}


def _lora_enabled() -> bool:
    # Group offload (RESIDENT=ram) is not set up to swap adapters.
    return _VARIANT == "4b" and RESIDENT != "ram"


def _adapter_id(name: str, used: set[str]) -> str:
    base = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in name)
    if not base or not (base[0].isalpha() or base[0] == "_"):
        base = "lora_" + base
    candidate, n = base, 2
    while candidate in used:
        candidate = f"{base}_{n}"
        n += 1
    used.add(candidate)
    return candidate


def _parse_loras(raw: str) -> list[tuple[str, float]]:
    if raw in ("", "null"):
        raw = "[]"
    try:
        items = json.loads(raw)
        if not isinstance(items, list):
            raise TypeError
        wanted = [(str(item["name"]), float(item.get("scale", 1.0))) for item in items]
    except (ValueError, TypeError, KeyError, AttributeError):
        raise HTTPException(422, 'loras must be JSON like [{"name": "x", "scale": 1.0}]')
    if not _lora_enabled():
        if wanted:
            raise HTTPException(422, "FLUX.2 Klein has no LoRA in this setup")
        return []
    known = _lora_files()
    seen: set[str] = set()
    for name, scale in wanted:
        if not name or name in seen:
            raise HTTPException(422, f"lora {name!r} is missing or listed more than once")
        seen.add(name)
        if name not in known:
            raise HTTPException(422, f"unknown lora {name!r}; available: {sorted(known)}")
        if scale != scale or not -2 <= scale <= 2:
            raise HTTPException(422, "lora scale must be between -2 and 2")
    return wanted


def _drop_adapters() -> None:
    transformer = getattr(_pipe, "transformer", None)
    if transformer is not None and getattr(transformer, "peft_config", None):
        _pipe.unload_lora_weights()


def _install_transformer_cache():
    global _transformer_cache
    from flux2_memory import TransformerCache
    _pipe.vae.to("cuda")
    _transformer_cache = TransformerCache(_pipe.transformer, VRAM_GB, WORKSPACE_GB)
    print(f"{MODEL_ID}: VRAM target {VRAM_GB:g} GiB, "
          f"cached transformer {len(_transformer_cache.selected)} blocks / "
          f"{_transformer_cache.cached_bytes / 1024**3:.2f} GiB, "
          f"workspace reserve {WORKSPACE_GB:g} GiB", flush=True)


def _apply_loras(wanted: list[tuple[str, float]]) -> None:
    """Swap Klein 4B adapters on the GPU thread. An empty list restores the base model.

    enable_model_cpu_offload wraps the transformer. PEFT has to see the plain module, so the
    hooks come off for the swap and the same offload goes back on. The 4B weights stay loaded.
    """
    global _active_loras, _pipe, _transformer_cache
    wanted_t = tuple(wanted)
    if wanted_t == _active_loras:
        return
    if _transformer_cache is not None:
        _transformer_cache.close()
        _transformer_cache = None
        _pipe.transformer.to("cpu")
    _pipe.remove_all_hooks()
    err: Exception | None = None
    try:
        _drop_adapters()
        used: set[str] = set()
        names, scales = [], []
        for name, scale in wanted_t:
            adapter = _adapter_id(name, used)
            _pipe.load_lora_weights(
                str(_lora_files()[name]), adapter_name=adapter,
                local_files_only=True, low_cpu_mem_usage=False)
            names.append(adapter)
            scales.append(scale)
        if names:
            _pipe.set_adapters(names, adapter_weights=scales)
        _active_loras = wanted_t
    except Exception as e:
        err = e
        try:
            _drop_adapters()
        except Exception:
            pass
        _active_loras = ()
    try:
        if RESIDENT == "cache" and VRAM_GB > 0:
            _install_transformer_cache()
        else:
            _pipe.enable_model_cpu_offload()
    except Exception as offload_err:
        # The next job reloads the 4B pipeline instead of drawing with the hooks half off.
        _pipe = None
        _active_loras = ()
        if err is None:
            err = offload_err
    if err is not None:
        raise err


def _load():
    """Load once, on the GPU thread. Nothing here downloads."""
    global _pipe, _transformer_cache
    if _pipe is not None:
        return
    import torch
    from diffusers import Flux2KleinPipeline
    _pipe = Flux2KleinPipeline.from_pretrained(
        MODEL_PATH, torch_dtype=torch.bfloat16, local_files_only=True, low_cpu_mem_usage=True)
    _pipe.set_progress_bar_config(disable=True)
    if RESIDENT == "ram" or (RESIDENT == "cache" and VRAM_GB > 0):
        # Neither the 18 GB transformer nor the 16 GB Qwen3 text encoder fits on the
        # 16 GB card. Keep the weights in system RAM and prefetch the next block while
        # this one runs. Streams only allow one block per group; the next block is the overlap.
        # low_cpu_mem_usage avoids a second pinned copy of the ~35 GB bf16 weights.
        from diffusers.hooks import apply_group_offloading
        offload = dict(
            onload_device=torch.device("cuda"),
            offload_device=torch.device("cpu"),
            offload_type="block_level",
            num_blocks_per_group=1,
            use_stream=True,
            non_blocking=True,
            low_cpu_mem_usage=True,
        )
        if VRAM_GB > 0:
            # Allocate VAE first so the cache budget includes it.
            _install_transformer_cache()
        else:
            apply_group_offloading(_pipe.transformer, **offload)
        # Qwen3's decoder stack is text_encoder.model.layers. Offload that module
        # directly. Nesting it under the outer encoder makes diffusers register the
        # same prefetch hook twice and refuse to start.
        apply_group_offloading(_pipe.text_encoder.model, **offload)
        # The VAE is 168 MB. Group offload leaves a conv weight on CPU during decode.
        _pipe.vae.to("cuda")
        def _text_begin(module, args):
            if _transformer_cache is not None:
                _transformer_cache.release()
            return args

        # 4B ties lm_head to the embedding weight, which .model offloads again
        # before returning. Move it at the head's own forward, after that offload.
        def _lm_head_on(module, args):
            module.to("cuda")
            return args

        def _lm_head_off(module, args, output):
            module.to("cpu")
            return output

        _pipe.text_encoder.register_forward_pre_hook(_text_begin)
        _pipe.text_encoder.lm_head.register_forward_pre_hook(_lm_head_on)
        _pipe.text_encoder.lm_head.register_forward_hook(_lm_head_off)
    else:
        # 4B: one whole component on the GPU at a time. The 4 denoising steps are the fast part.
        _pipe.enable_model_cpu_offload()


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not _ready():
        raise RuntimeError(f"FLUX.2 Klein {_VARIANT} is not on disk ({MODEL_PATH})")
    _gpu.submit(_load).result()
    yield
    _gpu.shutdown(wait=False, cancel_futures=True)
    shutil.rmtree(RESULTS, ignore_errors=True)


app = FastAPI(title=f"{MODEL_ID} model server", lifespan=lifespan)


@app.get("/slots")
async def slots():
    """For modelctl: one slot, busy while any job is queued, loading or running. Needs no key; this server has none.

    async def on purpose: it answers on the event loop, so a busy worker pool cannot delay it.
    """
    return [{"id": 0, "is_processing": _gpu.busy}]


@app.get("/health")
def health():
    result = {"status": "ok", "model": MODEL_ID, "variant": _VARIANT, "resident": RESIDENT, "path": MODEL_PATH}
    if _transformer_cache is not None:
        result["gpu_cache"] = {"target_gib": _transformer_cache.target_bytes / 1024**3,
                               "cached_gib": _transformer_cache.cached_bytes / 1024**3,
                               "cached_blocks": len(_transformer_cache.selected),
                               "workspace_gib": WORKSPACE_GB}
    return result


@app.get("/loras")
def loras():
    return sorted(_lora_files())


def _run(job: dict, events: queue.Queue, cancel: threading.Event):
    try:
        if cancel.is_set():
            raise Cancelled()
        events.put({"stage": "preparing"})
        started = time.time()
        import torch
        from PIL import Image
        _load()
        if _lora_enabled():
            _apply_loras(job["loras"])
        seed = job["seed"] if job["seed"] is not None else random.randrange(2**32)
        width, height = job["width"] or 1024, job["height"] or 1024
        steps = job["steps"] or 4
        images = [Image.open(BytesIO(raw)).convert("RGB") for raw in job["images"]]

        def on_step(pipe, step, timestep, kwargs):
            events.put({"stage": "generating", "progress": round((step + 1) / steps, 4),
                        "step": step + 1, "steps": steps})
            return kwargs

        count = int(job.get("count") or 1)
        # One forward, shared weights. seed, seed+1, ... so the two images differ and can be repeated.
        seeds = [(seed + i) & 0xFFFFFFFF for i in range(count)]
        gens = [torch.Generator(device="cuda").manual_seed(s) for s in seeds]
        kwargs = dict(
            prompt=job["prompt"],
            height=height,
            width=width,
            num_inference_steps=steps,
            num_images_per_prompt=count,
            guidance_scale=float(job["guidance"]) if job["guidance"] is not None else 1.0,
            generator=gens[0] if count == 1 else gens,
            callback_on_step_end=on_step,
        )
        if images:
            kwargs["image"] = images
        made = list(_pipe(**kwargs).images)
        if len(made) != count:
            raise RuntimeError(f"model returned {len(made)} images, expected {count}")
        ids = []
        for image in made:
            rid = uuid.uuid4().hex[:16]
            image.save(RESULTS / f"{rid}.png")
            ids.append(rid)
        torch.cuda.empty_cache()
        events.put({"stage": "done", "id": ids[0], "ids": ids, "seed": seeds[0], "seeds": seeds,
                    "width": made[0].width, "height": made[0].height,
                    "steps": steps, "elapsed": round(time.time() - started, 2)})
    except Cancelled:
        events.put({"stage": "cancelled"})
    except Exception as e:
        if _transformer_cache is not None:
            try:
                _transformer_cache.release()
            except Exception as cleanup_error:
                print(f"{MODEL_ID}: GPU cache cleanup failed: {cleanup_error}", flush=True)
        events.put({"stage": "error", "error": f"{type(e).__name__}: {e}", "status": 500})
    finally:
        shutil.rmtree(job["work"], ignore_errors=True)


@app.post("/generate")
def generate(prompt: str = Form(..., min_length=1, max_length=4000), width: int | None = Form(None),
             height: int | None = Form(None), steps: int = Form(4, ge=1, le=50),
             seed: int | None = Form(None, ge=0, lt=2**32), guidance: float = Form(1.0, ge=0, le=20),
             quantize: int = Form(0), loras: str = Form("[]"), model: str = Form(MODEL_ID),
             count: int = Form(1), images: list[UploadFile] = File(default=[])):
    if not _ready():
        raise HTTPException(503, f"model is not on disk ({MODEL_PATH})")
    if quantize not in (0,):
        raise HTTPException(422, "FLUX.2 Klein does not take quantize on this machine")
    wanted = _parse_loras(loras)
    if count not in (1, 2):
        raise HTTPException(422, "count must be 1 or 2")
    for v in (width, height):
        if v is not None and not (256 <= v <= 2048 and v % 16 == 0):
            raise HTTPException(422, "width/height must be multiples of 16 in 256..2048")
    images = [i for i in images if i.filename or i.size]
    if len(images) > MAX_REFERENCES:
        raise HTTPException(422, f"send at most {MAX_REFERENCES} reference images")
    work = Path(tempfile.mkdtemp(prefix="job-", dir=RESULTS))
    raws = [i.file.read() for i in images]
    job = {"work": str(work), "prompt": prompt.strip(), "width": width, "height": height, "steps": steps,
           "seed": seed, "guidance": guidance, "count": count, "loras": wanted, "images": raws}
    events, cancel = queue.Queue(), threading.Event()
    _gpu.submit(_run, job, events, cancel)

    def lines():
        try:
            yield '{"stage": "queued"}\n'
            while True:
                try:
                    ev = events.get(timeout=15)
                except queue.Empty:
                    yield "\n"
                    continue
                import json
                yield json.dumps(ev, ensure_ascii=False) + "\n"
                if ev["stage"] in TERMINAL:
                    return
        finally:
            cancel.set()

    return StreamingResponse(lines(), media_type="application/x-ndjson")


@app.get("/result/{rid}")
def result(rid: str, background: BackgroundTasks):
    path = RESULTS / f"{rid}.png"
    if not rid.isalnum() or not path.exists():
        raise HTTPException(404, "no such result (already fetched?)")
    background.add_task(path.unlink, missing_ok=True)
    return FileResponse(path, media_type="image/png")
