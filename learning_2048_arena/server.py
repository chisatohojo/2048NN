"""Local-only HTTP transport and bounded-rate simulation, with explicit shutdown."""

import json
import mimetypes
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

WEB = Path(__file__).parent / "web"


class ArenaServer:
    def __init__(self, arena, *, port=0):
        self.arena = arena
        self.stop_event = threading.Event()
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def respond(self, status, body, content_type="application/json; charset=utf-8"):
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                self.wfile.write(body)

            def json(self, status, data):
                self.respond(
                    status, json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8")
                )

            def do_GET(self):
                try:
                    target = urlsplit(self.path)
                    if target.path == "/api/state":
                        with owner.arena.lock:
                            self.json(200, owner.arena.snapshot())
                    elif target.path == "/api/history":
                        with owner.arena.lock:
                            self.json(200, owner.arena.archives.list())
                    elif target.path == "/api/replay":
                        key = parse_qs(target.query).get("id", [""])[0]
                        with owner.arena.lock:
                            self.json(200, owner.arena.archives.get(key))
                    elif target.path in ("/", "/arena.css", "/arena.js"):
                        filename = "index.html" if target.path == "/" else target.path[1:]
                        path = WEB / filename
                        self.respond(
                            200,
                            path.read_bytes(),
                            (mimetypes.guess_type(filename)[0] or "text/plain") + "; charset=utf-8",
                        )
                    else:
                        self.json(404, {"error": "not found"})
                except ConnectionError:
                    return
                except (ValueError, OSError, KeyError) as exc:
                    self.json(400, {"error": str(exc)})

            def do_POST(self):
                try:
                    if self.path != "/api/command":
                        self.json(404, {"error": "not found"})
                        return
                    origin = self.headers.get("Origin")
                    if origin and origin != owner.url.rstrip("/"):
                        raise ValueError("Invalid origin")
                    length = int(self.headers.get("Content-Length", "0"))
                    if not 0 < length <= 2048:
                        raise ValueError("Invalid request length")
                    cmd = json.loads(self.rfile.read(length))
                    with owner.arena.lock:
                        owner.command(cmd)
                        state = owner.arena.snapshot()
                    self.json(200, state)
                except ConnectionError:
                    return
                except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                    self.json(400, {"error": str(exc)})
                except Exception as exc:
                    with owner.arena.lock:
                        owner.arena.running = False
                        owner.arena.message = f"操作を停止しました: {exc}"
                    self.json(500, {"error": str(exc)})

        self.http = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.http.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.http.server_port}/"
        self.server_thread = threading.Thread(target=self.http.serve_forever, daemon=True)
        self.sim_thread = threading.Thread(target=self.simulate, daemon=True)

    def command(self, data):
        action = data["action"]
        a = self.arena
        if action == "play":
            if a.waiting_round and not a.endless:
                raise ValueError(
                    "全盤面が終了しています。一斉スタートかエンドレスを選択してください"
                )
            a.running = True
            a.manual_pending = None
        elif action == "pause":
            a.running = False
        elif action == "step":
            if a.running:
                raise ValueError("1手進める前に一時停止してください")
            if a.waiting_round:
                raise ValueError("周回終了後は再生して次の周回を開始してください")
            if a.search_depth in (2, 3):
                if a.manual_pending:
                    raise ValueError("先読みの1手進行中です")
                a.manual_pending = {g.index for g in a.games if g.status == "playing"}
            else:
                a.step()
        elif action == "select":
            value = data["index"]
            if type(value) is not int or not 0 <= value < a.count:
                raise ValueError("盤面番号が不正です")
            a.selected = value
        elif action == "speed":
            value = data["value"]
            if type(value) is not int or value not in (1, 4, 12, 30):
                raise ValueError("速度が不正です")
            a.speed = value
        elif action == "record":
            value = data["value"]
            if type(value) is not bool:
                raise ValueError("記録設定が不正です")
            a.record = value
        elif action == "endless":
            value = data["value"]
            if type(value) is not bool:
                raise ValueError("エンドレス設定が不正です")
            a.endless = value
            if not value and a.waiting_round:
                a.running = False
        elif action == "highlights":
            value = data["value"]
            if type(value) is not bool:
                raise ValueError("ハイライト設定が不正です")
            a.highlights_enabled = value
            if not value:
                a.highlight_queue.clear()
                a.active_highlight = None
        elif action == "highlight_take":
            a.take_highlight()
        elif action == "highlight_finish":
            item_id = data["id"]
            if not isinstance(item_id, str):
                raise ValueError("不正なハイライトIDです")
            a.complete_highlight(item_id)
        elif action == "save_selected":
            if not a.archives.save(a.games[a.selected]):
                a.message = "履歴が上限に達したため保存できません。"
            else:
                a.message = "選択したゲームを保存しました。"
        elif action == "new":
            a.restart(
                data["mode"],
                data["family"],
                goal=data.get("goal"),
                max_steps=data.get("max_steps"),
                search_depth=data.get("search_depth"),
            )
        elif action == "stop":
            a.running = False
            self.stop_event.set()
        else:
            raise ValueError("不明な操作です")

    def simulate(self):
        due = time.monotonic()
        while not self.stop_event.wait(0.005):
            with self.arena.lock:
                if not self.arena.running:
                    if self.arena.manual_pending:
                        try:
                            self.arena.step(pending=self.arena.manual_pending)
                        except Exception as exc:
                            self.arena.manual_pending = None
                            self.arena.message = f"先読みを停止しました: {exc}"
                    due = time.monotonic()
                    continue
                if time.monotonic() < due:
                    continue
                try:
                    if self.arena.waiting_round:
                        self.arena.advance_cycle()
                    else:
                        self.arena.step()
                except Exception as exc:
                    self.arena.running = False
                    self.arena.message = f"シミュレーションを停止しました: {exc}"
                due = time.monotonic() + 1 / self.arena.speed

    def __enter__(self):
        self.server_thread.start()
        self.sim_thread.start()
        return self

    def __exit__(self, *exc):
        self.stop_event.set()
        self.http.shutdown()
        self.http.server_close()
        self.server_thread.join(timeout=5)
        self.sim_thread.join(timeout=5)
        if self.arena.search_pool is not None:
            self.arena.search_pool.close()
        if self.server_thread.is_alive() or self.sim_thread.is_alive():
            raise RuntimeError("観戦サーバーの終了を確認できません")
