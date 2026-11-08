"""Loopback-only static host and queued spectator commands; never touches Playwright."""

import hashlib
import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from queue import Full, Queue
from threading import Lock, Thread
from urllib.parse import unquote, urlsplit

PACKAGE = Path(__file__).parent
REPOSITORY = PACKAGE.resolve().parents[1]
UPSTREAM = PACKAGE / "upstream"
if not UPSTREAM.exists():
    UPSTREAM = REPOSITORY / "third_party/2048-browser"


def verify_upstream():
    manifest = json.loads((UPSTREAM / "UPSTREAM-MANIFEST.json").read_text())
    for name, expected in manifest["sha256"].items():
        if hashlib.sha256((UPSTREAM / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Original 2048 asset changed: {name}")
    return manifest


class SpectatorServer:
    def __init__(self):
        self.manifest = verify_upstream()
        self.commands = Queue(maxsize=32)
        self.lock = Lock()
        self.state = {"mode": "loading", "moves": 0, "interval_ms": 300}
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def send(self, code, body, content_type="application/json; charset=utf-8"):
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header(
                    "Content-Security-Policy",
                    "default-src 'self'; "
                    "script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
                    "img-src 'self' data:; font-src 'self' data:; frame-ancestors 'self'",
                )
                self.end_headers()
                try:
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def allowed(self):
                return self.headers.get("Host") == owner.address

            def do_GET(self):
                if not self.allowed():
                    return self.send(403, b"{}")
                path = unquote(urlsplit(self.path).path)
                if path == "/api/state":
                    with owner.lock:
                        data = json.dumps(owner.state, allow_nan=False).encode()
                    return self.send(200, data)
                web = PACKAGE / "web"
                mapping = {
                    "/": web / "index.html",
                    "/spectator.css": web / "spectator.css",
                    "/spectator.js": web / "spectator.js",
                    "/state-adapter.js": web / "state-adapter.js",
                }
                if path == "/game/":
                    html = (
                        (UPSTREAM / "index.html")
                        .read_bytes()
                        .replace(
                            b'<script src="js/application.js">',
                            b'<script src="/state-adapter.js"></script>\n  '
                            b'<script src="js/application.js">',
                        )
                    )
                    return self.send(200, html, "text/html; charset=utf-8")
                if path.startswith("/game/") and path[6:] in owner.manifest["sha256"]:
                    mapping[path] = UPSTREAM / path[6:]
                if path not in mapping:
                    return self.send(404, b"{}")
                file = mapping[path]
                mime = mimetypes.guess_type(file.name)[0] or "application/octet-stream"
                return self.send(200, file.read_bytes(), mime)

            def do_POST(self):
                if (
                    not self.allowed()
                    or urlsplit(self.path).path != "/api/command"
                    or self.headers.get("Origin") != owner.url
                    or self.headers.get("Content-Type") != "application/json"
                ):
                    return self.send(403, b"{}")
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    if not 0 < length <= 1024:
                        raise ValueError("Invalid body length")
                    data = json.loads(self.rfile.read(length))
                    owner.enqueue(data)
                except (ValueError, TypeError, Full):
                    return self.send(400, b"{}")
                return self.send(202, b"{}")

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.http.daemon_threads = True
        self.address = f"127.0.0.1:{self.http.server_port}"
        self.url = f"http://{self.address}"
        self.thread = Thread(
            target=self.http.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True
        )

    def enqueue(self, data):
        if not isinstance(data, dict) or data.get("action") not in {
            "play",
            "pause",
            "step",
            "speed",
            "new",
            "continue",
            "stop",
        }:
            raise ValueError("Unknown spectator command")
        if data["action"] == "speed":
            value = data.get("value")
            if type(value) is not int or not 0 <= value <= 2000:
                raise ValueError("Interval must be an integer from 0 to 2000 ms")
        self.commands.put_nowait(data)

    def publish(self, data):
        with self.lock:
            self.state = data

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.http.shutdown()
        self.http.server_close()
        self.thread.join(timeout=3)
