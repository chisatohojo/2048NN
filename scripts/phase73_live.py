"""Run the independent localhost Evolution Arena service."""

import argparse
import hashlib
import json
import os
import re
import secrets
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import BoundedSemaphore
from urllib.parse import parse_qs, urlsplit

RUNS = Path("runs/phase73/live")
PHASE_BASE = 2**104
STATIC_FILES = {
    "/": ("live.html", "text/html; charset=utf-8"),
    "/live.css": ("live.css", "text/css; charset=utf-8"),
    "/live.js": ("live.js", "text/javascript; charset=utf-8"),
    "/replay": ("index.html", "text/html; charset=utf-8"),
    "/arena.css": ("arena.css", "text/css; charset=utf-8"),
    "/arena.js": ("arena.js", "text/javascript; charset=utf-8"),
    "/board.js": ("board.js", "text/javascript; charset=utf-8"),
}


def load_plan(path):
    plan = json.loads(path.read_bytes())
    batches = plan["generation_seeds"]
    seeds = [seed for batch in batches for seed in batch]
    if (
        plan["population_size"] != 32
        or not 1 <= len(batches) <= 20
        or any(len(batch) != 4 for batch in batches)
        or plan["step_cap"] != 12000
        or len(seeds) != len(set(seeds))
        or any(type(seed) is not int or not PHASE_BASE <= seed < 2**105 for seed in seeds)
        or not PHASE_BASE <= plan["evolution_seed"] < 2**105
        or plan["evolution_seed"] in seeds
    ):
        raise ValueError("Invalid registered 32-individual live plan")
    for name, expected in plan.get("source_sha256", {}).items():
        body = Path(name).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(body).hexdigest() != expected:
            raise ValueError(f"Registered source changed: {name}")
    return plan


class Limits:
    def __init__(self, root, registered_epoch):
        import psutil

        self.root = root
        self.epoch = registered_epoch
        self.process = psutil.Process()
        self.checked_size = 0

    def __call__(self):
        now = time.time()
        if now - self.epoch >= 6900 or self.process.memory_info().rss >= 1024**3:
            raise RuntimeError("Live CPU/RSS/time budget reached")
        if now - self.checked_size >= 5:
            self.checked_size = now
            size = sum(p.stat().st_size for p in self.root.rglob("*") if p.is_file())
            if size >= 1_900_000_000:
                raise RuntimeError("Live archive byte budget reached")


def make_server(root, plan, state, start, port):
    from learning_2048.gen2.live_archive import LiveArchive
    from learning_2048.gen2.replay import ReplayArchive
    from learning_2048.gen2.replay_server import STATIC

    token = secrets.token_urlsafe(32)
    current = LiveArchive(root, plan)
    prior = None

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def send(self, status, mime, body):
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Frame-Options", "SAMEORIGIN")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (ConnectionResetError, BrokenPipeError, ConnectionAbortedError):
                pass

        def json(self, body, status=200):
            self.send(status, "application/json", json.dumps(body, allow_nan=False).encode())

        def valid_host(self):
            return self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}"

        def do_GET(self):
            nonlocal prior
            if not self.valid_host():
                self.json({"error": "Invalid Host"}, 403)
                return
            try:
                parts = urlsplit(self.path)
                path, args = parts.path, parse_qs(parts.query)
                if path in STATIC_FILES:
                    name, mime = STATIC_FILES[path]
                    self.send(200, mime, (STATIC / name).read_bytes())
                elif path == "/api/live":
                    cursor = int(args.get("since", ["0"])[0])
                    response = state.snapshot(cursor)
                    self.json({**response, "control_token": token})
                elif path.startswith("/api/"):
                    completed = state.data["completed_generations"]
                    if args.get("source") == ["live"]:
                        if path == "/api/catalog":
                            self.json(current.catalog(completed))
                        elif path.startswith("/api/generation/"):
                            generation = int(path.rsplit("/", 1)[1])
                            self.json(
                                {
                                    "schema_version": 1,
                                    "generation": current.generation(generation, completed),
                                }
                            )
                        elif path.startswith("/api/game/"):
                            self.json(current.game(path.rsplit("/", 1)[1], completed))
                        else:
                            self.json({"error": "Unknown archive endpoint"}, 404)
                    elif path == "/api/catalog" or path.startswith("/api/game/"):
                        if prior is None:
                            prior = ReplayArchive(Path("runs/phase71/pilot"))
                        if path == "/api/catalog":
                            self.json({"schema_version": 1, "generations": prior.generations})
                        else:
                            self.json(prior.replay(path.rsplit("/", 1)[1]))
                    else:
                        self.json({"error": "Unknown endpoint"}, 404)
                else:
                    self.json({"error": "Unknown path"}, 404)
            except KeyError as error:
                self.json({"error": str(error)}, 404)
            except (ValueError, OSError, AttributeError, TypeError, IndexError) as error:
                self.json({"error": str(error)}, 422)

        def do_POST(self):
            try:
                length = int(self.headers["Content-Length"])
                if not 1 <= length <= 128 or self.headers.get("Transfer-Encoding"):
                    raise ValueError("Invalid request length")
                self.connection.settimeout(2)
                raw = self.rfile.read(length)
            except (ValueError, KeyError, TypeError, OSError) as exc:
                self.json({"error": str(exc)}, 400)
                return
            origin = f"http://127.0.0.1:{self.server.server_port}"
            supplied = self.headers.get("X-Evolution-Token", "").encode()
            if (
                self.path != "/api/control"
                or not self.valid_host()
                or self.headers.get("Origin") != origin
                or not secrets.compare_digest(supplied, token.encode())
                or self.headers.get("Content-Type") != "application/json"
            ):
                self.json({"error": "Request validation failed"}, 403)
                return
            try:
                body = json.loads(raw)
                if not isinstance(body, dict) or set(body) != {"action"}:
                    raise ValueError("Invalid control body")
                action = body["action"]
                if action == "start":
                    start()
                else:
                    state.request(action)
                self.json({"accepted": True}, 202)
            except (ValueError, KeyError, TypeError, OSError) as exc:
                self.json({"error": str(exc)}, 409)

    class LocalServer(ThreadingHTTPServer):
        slots = BoundedSemaphore(8)

        def process_request(self, request, address):
            if not self.slots.acquire(blocking=False):
                self.shutdown_request(request)
                return
            try:
                super().process_request(request, address)
            except Exception:
                self.slots.release()
                raise

        def process_request_thread(self, request, address):
            try:
                super().process_request_thread(request, address)
            finally:
                self.slots.release()

    return LocalServer(("127.0.0.1", port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--plan", type=Path, default=Path("configs/phase73-pilot.json"))
    parser.add_argument("--port", type=int, default=18747)
    parser.add_argument("--autostart", action="store_true")
    parser.add_argument("--exit-on-complete", action="store_true")
    parser.add_argument("--gap-ms", type=int, default=0)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", args.run_id) or not 0 <= args.gap_ms <= 1000:
        parser.error("Invalid run ID or pacing")
    for name in ("OMP", "OPENBLAS", "MKL", "NUMBA", "NUMEXPR"):
        os.environ[name + "_NUM_THREADS"] = "1"
    import psutil

    from learning_2048.gen2.live_archive import layout, pair
    from learning_2048.gen2.live_state import LiveState
    from scripts.phase71_trial import exclusive_run
    from scripts.phase73_train import Trainer
    from scripts.phase613r_store import encode, sha, write_exclusive

    process = psutil.Process()
    process.cpu_affinity(process.cpu_affinity()[:2])
    plan = load_plan(args.plan)
    root = RUNS / args.run_id
    if RUNS.resolve() != RUNS.absolute() or root.resolve() != root.absolute():
        raise ValueError("Archive path points outside dedicated directory")
    root.mkdir(parents=True, exist_ok=True)
    with exclusive_run(root / "run.lock"):
        registration = root / "registration.json"
        plan_hash = sha(encode(plan))
        if not registration.exists():
            write_exclusive(
                registration,
                encode({"plan_sha256": plan_hash, "epoch": time.time(), "gap_ms": args.gap_ms}),
            )
        fixed = json.loads(registration.read_bytes())
        if fixed["plan_sha256"] != plan_hash or fixed["gap_ms"] != args.gap_ms:
            raise ValueError("Run plan or pacing changed")
        guard = Limits(root, fixed["epoch"])
        state = LiveState(args.run_id, plan["population_size"])
        try:
            results = layout(root, "results")
            games = layout(root, "games")
            final = pair(root / "final", 0, 0)
            state.data.update(
                completed_generations=len(results),
                completed_games=len(games),
                finished=final is not None,
            )
            if results:
                g = results[-1][0]
                item = pair(root / "results", g, 0)["report"]
                state.data.update(
                    generation=g,
                    generation_best=item["best_score"],
                    historical_best=item["historical_best"],
                    max_tile=item["max_tile"],
                    checkpoint=f"results/result-{g}",
                )
        except (ValueError, OSError, KeyError, TypeError, AttributeError) as error:
            state.emit("error", update={"status": "ERROR", "error": str(error)}, message=str(error))

        def start():
            guard()
            state.start(lambda: Trainer(root, plan, state, guard, args.gap_ms).run())

        with make_server(root, plan, state, start, args.port) as http:
            print(f"LIVE http://127.0.0.1:{http.server_port} run={args.run_id}", flush=True)
            if args.autostart:
                start()
            if args.exit_on_complete:
                http.timeout = 0.1
                while state.worker is None or state.worker.is_alive():
                    http.handle_request()
                print(
                    json.dumps(
                        {
                            "finished": state.data["finished"],
                            "events": state.sequence,
                            "dropped_frames": state.evicted_frames,
                            "polls": state.polls,
                            "checkpoint_count": state.data.get("checkpoint_count", 0),
                            "checkpoint_seconds": state.data.get("checkpoint_seconds", 0),
                        }
                    ),
                    flush=True,
                )
            else:
                try:
                    http.serve_forever()
                except KeyboardInterrupt:
                    if state.worker and state.worker.is_alive():
                        state.request("stop")
                        state.worker.join()
            if state.data["status"] == "ERROR":
                raise SystemExit(state.data["error"])


if __name__ == "__main__":
    main()
