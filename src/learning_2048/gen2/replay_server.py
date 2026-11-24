"""Start the local 2048 EVOLUTION ARENA with a read-only recording archive."""

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from .replay import ReplayArchive

STATIC = Path(__file__).with_name("replay_static")


def server(archive, port):
    files = {
        "/": ("index.html", "text/html; charset=utf-8"),
        "/arena.css": ("arena.css", "text/css; charset=utf-8"),
        "/arena.js": ("arena.js", "text/javascript; charset=utf-8"),
        "/board.js": ("board.js", "text/javascript; charset=utf-8"),
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def send(self, status, content_type, data):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)

        def json(self, value, status=200):
            self.send(status, "application/json", json.dumps(value, allow_nan=False).encode())

        def do_GET(self):
            path = urlsplit(self.path).path
            try:
                if path in files:
                    filename, mime = files[path]
                    self.send(200, mime, (STATIC / filename).read_bytes())
                elif isinstance(archive, Exception):
                    self.json({"error": f"記録を開けません: {archive}"}, 422)
                elif path == "/api/catalog":
                    self.json({"schema_version": 1, "generations": archive.generations})
                elif path.startswith("/api/game/"):
                    game_id = path.removeprefix("/api/game/")
                    if game_id not in archive.games:
                        self.json({"error": "保存ゲームが見つかりません"}, 404)
                    else:
                        self.json(archive.replay(game_id))
                else:
                    self.json({"error": "ページが見つかりません"}, 404)
            except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
                self.json({"error": f"記録を再生できません: {exc}"}, 422)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("runs/phase71/pilot"))
    parser.add_argument("--port", type=int, default=18746)
    args = parser.parse_args()
    try:
        archive = ReplayArchive(args.archive)
    except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
        archive = exc
    with server(archive, args.port) as http:
        print(f"2048 EVOLUTION ARENA http://127.0.0.1:{http.server_port}", flush=True)
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
