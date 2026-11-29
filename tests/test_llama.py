import json
from pathlib import Path

from kit import llama

V = json.loads((Path(__file__).resolve().parents[1] / "kit" / "versions.json").read_text())


def test_linux_prefix_uses_pinned_image(tmp_path):
    p = llama.llama_prefix("linux-nvidia", tmp_path, tmp_path / "models", 8301)
    assert p[:2] == ["docker", "run"] and V["image"] in p
    assert "--gpus" in p and "--network" in p and "host" in p
    assert f"{tmp_path / 'models'}:/models:ro" in p and "kit-llama-8301" in p
    assert V["image"].endswith(V["llama_tag"])


def test_mac_prefix_uses_release_binary(tmp_path):
    assert llama.llama_prefix("mac", tmp_path, tmp_path / "models", 8301) == [str(tmp_path / "bin" / "llama-server")]


def test_render_rewrites_model_paths_for_docker(tmp_path):
    src = {"m": {"port": 8301, "argv": ["{llama}", "-m", "{models}/a/x.gguf", "--port", "8301"],
                 "requires": ["{models}/a/x.gguf"], "health_url": "http://127.0.0.1:8301/health"}}
    out = llama.render_catalog(src, "linux-nvidia", tmp_path, tmp_path / "models")
    argv = out["m"]["argv"]
    assert argv[0] == "docker" and "/models/a/x.gguf" in argv and "{llama}" not in argv
    assert out["m"]["requires"] == ["{models}/a/x.gguf"]       # checked on the host
    mac = llama.render_catalog(src, "mac", tmp_path, tmp_path / "models")["m"]["argv"]
    assert mac[0].endswith("bin/llama-server") and "{models}/a/x.gguf" in mac
