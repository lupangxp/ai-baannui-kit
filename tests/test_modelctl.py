import json
import socket
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from modelctl.app import create_app

FAKE = str(Path(__file__).with_name("fake_llama.py"))


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def entry(port, delay=0.2, requires=None):
    return {"title": f"fake {port}", "license": "MIT", "source_url": "https://example.org", "api": "openai-chat",
            "port": port, "argv": [sys.executable, FAKE, str(port), str(delay)],
            "health_url": f"http://127.0.0.1:{port}/health", "requires": requires or [], "start_timeout": 20}


@pytest.fixture
def make(tmp_path):
    apps = []

    def _make(catalog, **kw):
        path = tmp_path / "catalog.json"
        path.write_text(json.dumps(catalog))
        app = create_app(path, models_dir=tmp_path / "models", kit_dir=tmp_path, log_dir=tmp_path / "logs", **kw)
        client = TestClient(app)
        apps.append(app)
        return client, app

    yield _make
    for app in apps:
        app.state.ctl.shutdown()


def up(port):
    try:
        socket.create_connection(("127.0.0.1", port), timeout=0.3).close()
        return True
    except OSError:
        return False


def test_acquire_starts_and_release_stops(make):
    p = free_port()
    c, _ = make({"a": entry(p)})
    r = c.post("/models/a/acquire?ttl=60")
    assert r.status_code == 200 and r.json()["model"] == "a"
    assert up(p) and c.get("/models").json()["a"]["state"] == "running"
    c.post(f"/models/a/release?lease={r.json()['lease']}")
    time.sleep(0.5)
    assert not up(p)


def test_lease_expiry_stops_model(make):
    p = free_port()
    c, _ = make({"a": entry(p)}, reaper_interval=0.2)
    c.post("/models/a/acquire?ttl=0.5")
    assert up(p)
    time.sleep(1.5)
    assert not up(p)


def test_second_model_stops_idle_first(make):
    pa, pb = free_port(), free_port()
    c, _ = make({"a": entry(pa), "b": entry(pb)})
    la = c.post("/models/a/acquire?ttl=60").json()["lease"]
    c.post(f"/models/a/release?lease={la}")
    c.post("/models/b/acquire?ttl=60")
    time.sleep(0.3)
    assert up(pb) and not up(pa)


def test_busy_model_blocks_other_until_released(make):
    pa, pb = free_port(), free_port()
    c, _ = make({"a": entry(pa), "b": entry(pb)})
    la = c.post("/models/a/acquire?ttl=60").json()["lease"]
    r = c.post("/models/b/acquire?ttl=60&wait=0")
    assert r.status_code == 409
    assert up(pa) and not up(pb)
    c.post(f"/models/a/release?lease={la}")
    assert c.post("/models/b/acquire?ttl=60&wait=0").status_code == 200


def test_v1_chat_proxies_and_releases(make):
    p = free_port()
    c, app = make({"a": entry(p)})
    with c.stream("POST", "/v1/chat/completions", json={"model": "a", "stream": True, "messages": [{"role": "user", "content": "hi"}]}) as r:
        text = "".join(r.iter_text())
    assert "สวัสดี" in text and "[DONE]" in text
    assert app.state.ctl.lease_count("a") == 0
    r = c.post("/v1/chat/completions", json={"model": "a", "messages": [{"role": "user", "content": "hi"}]})
    assert r.json()["choices"][0]["message"]["content"] == "สวัสดีครับ"
    assert app.state.ctl.lease_count("a") == 0


def test_v1_models_lists_chat_models(make):
    c, _ = make({"a": entry(free_port())})
    assert [m["id"] for m in c.get("/v1/models").json()["data"]] == ["a"]


def test_missing_requires_reports_unavailable(make):
    c, _ = make({"a": entry(free_port(), requires=["{models}/nope.gguf"])})
    assert c.get("/models").json()["a"]["state"] == "unavailable"
    assert c.post("/models/a/acquire?ttl=60&wait=0").status_code == 409


def test_placeholders_expand(make, tmp_path):
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "m.gguf").write_text("x")
    c, app = make({"a": entry(free_port(), requires=["{models}/m.gguf", "{kit}/catalog.json"])})
    assert c.get("/models").json()["a"]["state"] == "stopped"
    assert app.state.ctl.requires("a") == [str(tmp_path / "models" / "m.gguf"), str(tmp_path / "catalog.json")]


def test_unknown_model_is_404(make):
    c, _ = make({"a": entry(free_port())})
    assert c.post("/models/zzz/acquire").status_code == 404


def test_startup_runs_stop_cmd_to_clear_leftovers(make, tmp_path):
    mark = tmp_path / "cleared"
    e = entry(free_port())
    e["stop_cmd"] = [sys.executable, "-c", f"open({str(mark)!r}, 'w').write('x')"]
    make({"a": e})
    assert mark.read_text() == "x"


def test_shutdown_stops_started_model(tmp_path):
    p = free_port()
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"a": entry(p)}))
    app = create_app(path, models_dir=tmp_path, kit_dir=tmp_path, log_dir=tmp_path / "logs")
    with TestClient(app) as c:
        c.post("/models/a/acquire?ttl=60")
        assert up(p)
    time.sleep(0.5)
    assert not up(p)


def test_v1_upstream_down_releases_lease(make):
    p = free_port()
    e = entry(p)
    e["port"] = free_port()          # health answers on p, but nothing listens on the chat port
    c, app = make({"a": e})
    r = c.post("/v1/chat/completions", json={"model": "a", "stream": True, "messages": []})
    assert r.status_code == 502 and "ติดต่อโมเดล" in r.json()["detail"]
    assert app.state.ctl.lease_count("a") == 0
    r = c.post("/v1/chat/completions", json={"model": "a", "messages": []})
    assert r.status_code == 502 and app.state.ctl.lease_count("a") == 0


def test_stop_cmd_runs_after_every_stop(make, tmp_path):
    log = tmp_path / "stops.log"
    p = free_port()
    e = entry(p)
    e["stop_cmd"] = [sys.executable, "-c", f"open({str(log)!r}, 'a').write('x')"]
    c, _ = make({"a": e})
    n0 = len(log.read_text())
    lease = c.post("/models/a/acquire?ttl=60").json()["lease"]
    c.post(f"/models/a/release?lease={lease}")
    assert len(log.read_text()) >= n0 + 2          # before the start and after the stop


def test_foreign_host_header_refused(make):
    c, _ = make({"a": entry(free_port())})
    assert c.get("/models", headers={"Host": "evil.example"}).status_code == 400
    assert c.get("/models", headers={"Host": "127.0.0.1:8095"}).status_code == 200


def test_post_needs_json_content_type(make):
    c, _ = make({"a": entry(free_port())})
    r = c.post("/v1/chat/completions", content=b'{"model":"a"}', headers={"Content-Type": "text/plain"})
    assert r.status_code == 415
    assert c.post("/models/a/acquire?wait=0", headers={"Origin": "https://evil.example"}).status_code == 403
    assert c.post("/models/a/stop", headers={"Origin": "http://127.0.0.1:8200"}).status_code == 200
