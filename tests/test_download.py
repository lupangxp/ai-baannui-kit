import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from kit import download

DATA = bytes(range(256)) * 8      # 2048 bytes


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        rng = self.headers.get("Range")
        start = int(rng.split("=")[1].split("-")[0]) if rng else 0
        body = DATA[start:]
        self.send_response(206 if rng else 200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


@pytest.fixture
def url():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/f.gguf"
    srv.shutdown()


def test_download_full(url, tmp_path):
    dest = tmp_path / "a" / "f.gguf"
    download.download(url, dest, size=len(DATA))
    assert dest.read_bytes() == DATA and not dest.with_suffix(".gguf.part").exists()


def test_download_resumes_part_file(url, tmp_path):
    dest = tmp_path / "f.gguf"
    part = tmp_path / "f.gguf.part"
    part.write_bytes(DATA[:1000])
    download.download(url, dest, size=len(DATA))
    assert dest.read_bytes() == DATA


def test_download_never_leaves_final_name_when_short(url, tmp_path):
    dest = tmp_path / "f.gguf"
    with pytest.raises(download.DownloadError):
        download.download(url, dest, size=len(DATA) + 10)
    assert not dest.exists() and (tmp_path / "f.gguf.part").exists()


def test_download_skips_complete_file(url, tmp_path):
    dest = tmp_path / "f.gguf"
    dest.write_bytes(DATA)
    download.download("http://127.0.0.1:1/never", dest, size=len(DATA))
    assert dest.read_bytes() == DATA


def test_download_completes_full_part_without_request(tmp_path):
    dest = tmp_path / "f.gguf"
    (tmp_path / "f.gguf.part").write_bytes(DATA)
    download.download("http://127.0.0.1:1/never", dest, size=len(DATA))
    assert dest.read_bytes() == DATA


def test_disk_full_says_so(monkeypatch, url, tmp_path):
    import errno
    real_open = open

    class Full:
        def __init__(self, *a, **k): self.f = real_open(*a, **k)
        def __enter__(self): return self
        def __exit__(self, *a): self.f.close()
        def write(self, b): raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(download, "open", Full, raising=False)
    with pytest.raises(download.DownloadError, match="ดิสก์เต็ม"):
        download.download(url, tmp_path / "f.gguf", size=len(DATA))
