"""Loopback-only, read-only cinema archive server."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from .story import validate_story

STATIC = Path(__file__).with_name("static")


def server(archive, port=18800):
    payload = Path(archive).read_bytes()
    data = json.loads(payload)
    validate_story(data)
    files = {
        "/": ("index.html", "text/html; charset=utf-8"),
        "/cinema.js": ("cinema.js", "text/javascript; charset=utf-8"),
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_GET(self):
            hosts = self.headers.get_all("Host")
            if hosts not in (
                [f"127.0.0.1:{self.server.server_port}"],
                [f"localhost:{self.server.server_port}"],
            ):
                self.send_error(403)
                return
            path = urlsplit(self.path).path
            if path == "/api/movie":
                content, mime = payload, "application/json"
            elif path in files:
                filename, mime = files[path]
                content = (STATIC / filename).read_bytes()
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
                "media-src 'self' blob:; connect-src 'self'",
            )
            self.end_headers()
            self.wfile.write(content)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)
