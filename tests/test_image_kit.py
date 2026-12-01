import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from image.server import create_app
from kit import doctor, llama

KIT = Path(__file__).resolve().parents[1]
CAT = json.loads((KIT / "catalogs" / "image" / "nvidia-16gb.json").read_text())


def test_image_catalog_is_apache_and_complete():
    e = CAT["models"]["flux2-klein-4b"]
    assert e["license"] == "Apache-2.0" and e["api"] == "image" and e["port"] == 8093
    assert e["argv"][0] == "{image}" and e["vram_gb"] == 14.0
    assert set(e["requires"]) == {x["path"] for x in e["files"]}
    assert all(x["url"].startswith("https://huggingface.co/") for x in e["files"])
    assert len(e["files"]) == 21         # 18 model files + 3 LoRA


def test_render_image_token_mounts_weights_and_loras(tmp_path):
    out = llama.render_catalog(CAT["models"], "linux-nvidia", tmp_path, tmp_path / "models")["flux2-klein-4b"]
    a = out["argv"]
    assert a[:2] == ["docker", "run"] and "kit-image-8093" in a and "--gpus" in a
    assert f"{tmp_path / 'models'}/flux2-klein-4b:/models/flux2-klein-4b:ro" in a
    assert f"{tmp_path / 'models'}/flux2-loras:/loras:ro" in a
    assert out["stop_cmd"] == ["docker", "rm", "-f", "kit-image-8093"]


def test_image_not_for_mac(tmp_path):
    with pytest.raises(ValueError):
        llama.render_catalog(CAT["models"], "mac", tmp_path, tmp_path / "models")


def _env(monkeypatch, tmp_path):
    monkeypatch.setattr(doctor, "detect", lambda: {"platform": "linux-nvidia", "name": "RTX", "mem_gb": 16.0, "gpus": 1})
    monkeypatch.setattr(doctor, "hf_sizes", lambda url: 2**30)
    monkeypatch.setattr(doctor.kvcalc, "read_shape", lambda p: {"k_elements": 1024, "v_elements": 1024, "n_ctx_train": 8192})
    monkeypatch.setattr(doctor.dl, "download", lambda *a, **k: None)


def test_doctor_skips_image_without_flag(monkeypatch, tmp_path, capsys):
    _env(monkeypatch, tmp_path)
    assert doctor.main(["--dry-run", "--models", str(tmp_path)]) == 0
    assert "FLUX.2" not in capsys.readouterr().out


def test_doctor_image_flag_adds_model_and_catalog_entry(monkeypatch, tmp_path, capsys):
    _env(monkeypatch, tmp_path)
    cfg = tmp_path / "cfg"
    assert doctor.main(["--image", "--models", str(tmp_path), "--config", str(cfg)]) == 0
    cat = json.loads((cfg / "catalog.json").read_text())
    assert "flux2-klein-4b" in cat and cat["flux2-klein-4b"]["argv"][0] == "docker"
    assert json.loads((cfg / "hardware.json").read_text())["default"] != "flux2-klein-4b"   # chat stays the default


def test_doctor_image_on_small_card_says_why(monkeypatch, tmp_path, capsys):
    _env(monkeypatch, tmp_path)
    monkeypatch.setattr(doctor, "detect", lambda: {"platform": "linux-nvidia", "name": "RTX", "mem_gb": 12.0, "gpus": 1})
    assert doctor.main(["--image", "--dry-run", "--models", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "รูป" in out and "16GB" in out


def fake_ctl(state="stopped"):
    calls = []
    def handler(req: httpx.Request):
        calls.append((req.method, req.url.path))
        if req.url.path.endswith("/acquire"):
            return httpx.Response(200, json={"lease": "L1", "model": "flux2-klein-4b"})
        if req.url.path.endswith("/release"):
            return httpx.Response(200, json={})
        if req.url.path == "/models":
            return httpx.Response(200, json={"flux2-klein-4b": {"state": state, "title": "FLUX.2 Klein 4B"}})
        if req.url.port == 8093 and req.url.path == "/generate":
            return httpx.Response(200, text='{"stage":"queued"}\n{"stage":"generating","progress":0.5}\n{"stage":"done","id":"abc","ids":["abc"],"seed":7,"width":512,"height":512,"elapsed":3.2}\n')
        if req.url.port == 8093 and req.url.path == "/result/abc":
            return httpx.Response(200, content=b"\x89PNG", headers={"content-type": "image/png"})
        return httpx.Response(404)
    return httpx.MockTransport(handler), calls


def sse(resp):
    return [json.loads(l[6:]) for l in resp.text.splitlines() if l.startswith("data: ")]


def test_generate_leases_model_streams_progress_and_releases(tmp_path):
    t, calls = fake_ctl()
    c = TestClient(create_app("http://ctl", transport=t, out_dir=tmp_path))
    ev = sse(c.post("/api/generate", data={"prompt": "a cat", "width": "512", "height": "512"}))
    stages = [e.get("stage") for e in ev]
    assert stages[0] == "opening" and "generating" in stages and ev[-1]["stage"] == "done"
    assert ev[-1]["image"] == "/api/result/abc" and ev[-1]["seed"] == 7
    assert ("POST", "/models/flux2-klein-4b/acquire") in calls and ("POST", "/models/flux2-klein-4b/release") in calls


def test_generate_rejects_five_references():
    t, _ = fake_ctl()
    c = TestClient(create_app("http://ctl", transport=t))
    files = [("images", (f"{i}.png", b"x", "image/png")) for i in range(5)]
    r = c.post("/api/generate", data={"prompt": "x"}, files=files)
    assert r.status_code == 422 and "4" in r.json()["detail"]


def test_generate_rejects_empty_prompt():
    t, _ = fake_ctl()
    assert TestClient(create_app("http://ctl", transport=t)).post("/api/generate", data={"prompt": "  "}).status_code == 422


def test_loras_list_has_trigger_and_license():
    t, _ = fake_ctl()
    ls = TestClient(create_app("http://ctl", transport=t)).get("/api/loras").json()
    assert {l["name"] for l in ls} == {"background-remove", "marginalia-medieval", "mythograph-abstract"}
    assert all(l["license"] == "Apache-2.0" and l["title"] for l in ls)


def test_result_saved_then_served(tmp_path):
    t, _ = fake_ctl()
    c = TestClient(create_app("http://ctl", transport=t, out_dir=tmp_path))
    assert c.get("/api/result/abc").status_code == 404
    c.post("/api/generate", data={"prompt": "a cat"})
    assert c.get("/api/result/abc").content == b"\x89PNG" and (tmp_path / "abc.png").is_file()


def test_edit_lora_needs_a_picture():
    t, _ = fake_ctl()
    r = TestClient(create_app("http://ctl", transport=t)).post("/api/generate", data={"prompt": "x", "lora": "background-remove"})
    assert r.status_code == 422


def test_ctl_down_is_thai():
    def dead(req): raise httpx.ConnectError("x")
    ev = sse(TestClient(create_app("http://ctl", transport=httpx.MockTransport(dead))).post("/api/generate", data={"prompt": "a"}))
    assert "modelctl" in ev[-1]["error"]
