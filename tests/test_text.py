import json

import httpx
from fastapi.testclient import TestClient

from text.server import create_app


def fake_modelctl(state="running", down=False):
    def handler(req: httpx.Request):
        if down:
            raise httpx.ConnectError("refused")
        if req.url.path == "/models":
            return httpx.Response(200, json={"gemma4-12b": {"state": state, "title": "Gemma 4 12B (เปิด MTP)"}})
        if req.url.path == "/v1/chat/completions":
            body = "".join(f"data: {json.dumps({'choices': [{'delta': {'content': w}}]}, ensure_ascii=False)}\n\n" for w in ["สวัส", "ดี"])
            body += 'data: {"choices":[{"delta":{}}],"timings":{"predicted_per_second":150.5}}\n\ndata: [DONE]\n\n'
            return httpx.Response(200, text=body, headers={"Content-Type": "text/event-stream"})
        return httpx.Response(404)
    return httpx.MockTransport(handler)


def events(resp):
    return [json.loads(l[6:]) for l in resp.text.splitlines() if l.startswith("data: ")]


def test_chat_streams_tokens():
    c = TestClient(create_app("http://ctl", transport=fake_modelctl()))
    ev = events(c.post("/api/chat", json={"model": "gemma4-12b", "messages": [{"role": "user", "content": "hi"}]}))
    assert "".join(e.get("delta", "") for e in ev) == "สวัสดี"
    assert ev[-1] == {"done": True, "tok_s": 150.5}


def test_loading_state_sent_before_first_token():
    c = TestClient(create_app("http://ctl", transport=fake_modelctl(state="stopped")))
    ev = events(c.post("/api/chat", json={"model": "gemma4-12b", "messages": []}))
    assert ev[0] == {"status": "กำลังเปิดโมเดล"}


def test_models_lists_catalog_titles():
    c = TestClient(create_app("http://ctl", transport=fake_modelctl()))
    assert c.get("/api/models").json()["models"] == [{"id": "gemma4-12b", "title": "Gemma 4 12B (เปิด MTP)", "state": "running"}]


def test_modelctl_down_gives_thai_error():
    c = TestClient(create_app("http://ctl", transport=fake_modelctl(down=True)))
    ev = events(c.post("/api/chat", json={"model": "gemma4-12b", "messages": []}))
    assert "modelctl" in ev[0]["error"] and "start.sh" in ev[0]["error"]


def test_index_is_thai_page():
    c = TestClient(create_app("http://ctl", transport=fake_modelctl()))
    r = c.get("/")
    assert r.status_code == 200 and "AI_BaanNui.exe" in r.text and 'lang="th"' in r.text


def test_foreign_origin_and_host_refused():
    c = TestClient(create_app("http://ctl", transport=fake_modelctl()))
    assert c.post("/api/chat", json={"model": "gemma4-12b"}, headers={"Origin": "https://evil.example"}).status_code == 403
    assert c.get("/api/models", headers={"Host": "evil.example"}).status_code == 400


def test_models_reports_machine_default(tmp_path):
    hw = tmp_path / "hardware.json"
    hw.write_text('{"default": "gemma4-12b"}')
    c = TestClient(create_app("http://ctl", transport=fake_modelctl(), hardware=hw))
    assert c.get("/api/models").json()["default"] == "gemma4-12b"
