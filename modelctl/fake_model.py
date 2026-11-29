"""Stand-in for a model server, used by the tests: answers /health with 200 after a delay."""
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

port, delay = int(sys.argv[1]), float(sys.argv[2])
# Optional third arg: "idle" or "busy" makes GET /slots a llama slot list. Absent, /slots is not JSON.
slots = sys.argv[3] if len(sys.argv) > 3 else ""
started = time.time()


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.split("?", 1)[0] == "/slots" and slots in {"idle", "busy"}:
            flag = b"true" if slots == "busy" else b"false"
            body = b'[{"id": 0, "is_processing": ' + flag + b"}]"
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        ok = time.time() - started >= delay  # "loading the model" until the delay has passed
        self.send_response(200 if ok else 503)
        self.end_headers()
        self.wfile.write(b"ok" if ok else b"loading")

    def log_message(self, *a):
        pass


HTTPServer(("127.0.0.1", port), H).serve_forever()
