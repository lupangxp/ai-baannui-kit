"""How llama-server is started on each platform, from ONE pinned llama.cpp release (kit/versions.json).

Linux + NVIDIA: the official CUDA image, one container per model port, removed when it stops.
Mac (Apple Silicon): the official macos-arm64 release binary in <kit>/bin (Metal)."""
import copy
import json
from pathlib import Path

VERSIONS = json.loads((Path(__file__).with_name("versions.json")).read_text())


def llama_prefix(platform: str, kit: Path, models: Path, port: int) -> list[str]:
    if platform == "mac":
        return [str(Path(kit) / "bin" / "llama-server")]
    if platform == "linux-nvidia":
        return ["docker", "run", "--rm", "--init", "--name", f"kit-llama-{port}", "--gpus", "all", "--network", "host",
                "-v", f"{models}:/models:ro", VERSIONS["image"]]
    raise ValueError(f"unknown platform {platform}")


def image_prefix(platform: str, models: Path, port: int) -> list[str]:
    """FLUX.2 Klein model server image (built by install.sh --image). Linux + NVIDIA only; weights and LoRA mounted read-only."""
    if platform != "linux-nvidia":
        raise ValueError("ตัวทำรูปรองรับเฉพาะ Linux + NVIDIA ตอนนี้")
    return ["docker", "run", "--rm", "--init", "--name", f"kit-image-{port}", "--gpus", "all", "--network", "host",
            "-v", f"{models}/flux2-klein-4b:/models/flux2-klein-4b:ro", "-v", f"{models}/flux2-loras:/loras:ro",
            "kit-image-model:1"]


def render_catalog(models_src: dict, platform: str, kit: Path, models: Path) -> dict:
    """Catalog template -> what modelctl runs: {llama} becomes the platform prefix; inside Docker, model
    paths point at the /models mount. requires stay host paths (modelctl checks them on the host)."""
    out = {}
    for name, e in models_src.items():
        e = copy.deepcopy(e)
        argv = []
        for a in e["argv"]:
            if a == "{llama}":
                argv += llama_prefix(platform, kit, models, e["port"])
            elif a == "{image}":
                argv += image_prefix(platform, models, e["port"])
            elif platform == "linux-nvidia" and a.startswith("{models}/"):
                argv.append("/models/" + a[len("{models}/"):])
            else:
                argv.append(a)
        e["argv"] = argv
        out[name] = e
        if platform == "linux-nvidia":
            e["stop_cmd"] = ["docker", "rm", "-f", f"kit-{'image' if e.get('api') == 'image' else 'llama'}-{e['port']}"]
    return out
