"""Local multi-game Evolution Arena. Earlier phases keep their own entry points."""

import argparse
import hashlib
import json
import os
import re
import time
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

RUNS = Path("runs/phase74/live")
SEED_MIN = 2**108


def load_plan(path):
    plan = json.loads(path.read_bytes())
    batches = plan["generation_seeds"]
    seeds = [seed for batch in batches for seed in batch]
    seeds.append(plan["evolution_seed"])
    if (
        plan["schema_version"] != 1
        or plan["population_size"] != 32
        or not 1 <= len(batches) <= 10000
        or any(len(batch) != 4 for batch in batches)
        or len(set(seeds)) != len(seeds)
        or any(type(seed) is not int or not SEED_MIN <= seed < 2**109 for seed in seeds)
        or plan["step_cap"] != 12000
    ):
        raise ValueError("Invalid 32-individual sweep plan")
    for name, expected in plan.get("source_sha256", {}).items():
        body = Path(name).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(body).hexdigest() != expected:
            raise ValueError(f"Registered source changed: {name}")
    return plan


def make_server(root, plan, state, start, port):
    from learning_2048.gen2.replay_server import STATIC
    from learning_2048.gen2.sweep_archive import SweepArchive
    from scripts.phase73_live import make_server as local_server

    archive = SweepArchive(root, plan)
    http = local_server(root, plan, state, start, port)

    class Handler(http.RequestHandlerClass):
        def do_GET(self):
            if not self.valid_host():
                self.json({"error": "Invalid Host"}, 403)
                return
            parts = urlsplit(self.path)
            args = parse_qs(parts.query)
            if parts.path in ("/", "/sweep.js", "/sweep.css"):
                file = {"/": "sweep.html", "/sweep.js": "sweep.js", "/sweep.css": "sweep.css"}[
                    parts.path
                ]
                mime = {"html": "text/html", "js": "text/javascript", "css": "text/css"}[
                    file.split(".")[-1]
                ]
                self.send(200, mime + "; charset=utf-8", (STATIC / file).read_bytes())
                return
            if args.get("source") != ["live"] or not parts.path.startswith("/api/"):
                super().do_GET()
                return
            completed = state.data["completed_generations"]
            try:
                if parts.path == "/api/catalog":
                    offset = max(0, int(args.get("offset", ["0"])[0]))
                    limit = min(200, max(1, int(args["limit"][0]))) if "limit" in args else None
                    self.json(archive.catalog(completed, offset, limit))
                elif parts.path == "/api/latest":
                    self.json(archive.catalog(completed, max(0, completed - 1), 1))
                elif parts.path.startswith("/api/generation/"):
                    g = int(parts.path.rsplit("/", 1)[1])
                    self.json({"schema_version": 1, "generation": archive.generation(g, completed)})
                elif parts.path.startswith("/api/game/"):
                    self.json(archive.game(parts.path.rsplit("/", 1)[1], completed))
                else:
                    self.json({"error": "Unknown archive endpoint"}, 404)
            except KeyError as error:
                self.json({"error": str(error)}, 404)
            except (ValueError, OSError, AttributeError, TypeError, IndexError) as error:
                self.json({"error": str(error)}, 422)

    http.RequestHandlerClass = Handler
    return http


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--plan", type=Path, default=Path("configs/phase74-ui.json"))
    parser.add_argument("--width", type=int, choices=(1, 4, 8), default=8)
    parser.add_argument("--speed", type=int, choices=(0, 2, 5, 10, 20), default=0)
    parser.add_argument("--port", type=int, default=18748)
    parser.add_argument("--autostart", action="store_true")
    parser.add_argument("--exit-on-complete", action="store_true")
    parser.add_argument("--reference", action="store_true", help="Unmodified sequential play")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", args.run_id):
        parser.error("Invalid run ID")
    if args.reference and (args.width != 1 or args.speed):
        parser.error("The reference runs one game without pacing")
    for name in ("OMP", "OPENBLAS", "MKL", "NUMBA", "NUMEXPR"):
        os.environ[name + "_NUM_THREADS"] = "1"
    import psutil

    from learning_2048.gen2.live_archive import layout, pair
    from learning_2048.gen2.sweep_live import SweepLive
    from scripts.phase71_trial import exclusive_run
    from scripts.phase73_live import Limits
    from scripts.phase74_train import SweepTrainer
    from scripts.phase613r_store import encode, sha, write_exclusive

    process = psutil.Process()
    process.cpu_affinity(process.cpu_affinity()[:2])
    root = RUNS / args.run_id
    if RUNS.resolve() != RUNS.absolute() or root.resolve() != root.absolute():
        raise ValueError("Archive path redirects outside the new run root")
    plan = load_plan(args.plan)
    root.mkdir(parents=True, exist_ok=True)
    with exclusive_run(root / "run.lock"):
        registration = root / "registration.json"
        identity = {
            "schema_version": 1,
            "plan_sha256": sha(encode(plan)),
            "width": args.width,
            "reference": args.reference,
        }
        if not registration.exists():
            write_exclusive(registration, encode({**identity, "epoch": time.time()}))
        saved = json.loads(registration.read_bytes())
        if any(saved[key] != value for key, value in identity.items()):
            raise ValueError("Run identity changed")
        limits = Limits(root, saved["epoch"])
        last_check = 0.0

        def guard():
            nonlocal last_check
            now = time.monotonic()
            if now - last_check >= 0.25:
                limits()
                last_check = now

        state = SweepLive(args.run_id, plan["population_size"], args.width, args.speed)
        try:
            complete = layout(root, "results")
            final = pair(root / "final", 0, 0)
            state.data.update(completed_generations=len(complete), finished=final is not None)
            if complete:
                g = complete[-1][0]
                result = pair(root / "results", g, 0)["report"]
                state.data.update(
                    generation=g,
                    completed_games=(g + 1) * 128,
                    historical_best=result["historical_best"],
                    generation_best=result["best_score"],
                    max_tile=result["max_tile"],
                )
        except (ValueError, OSError, KeyError, AttributeError, TypeError) as error:
            state.emit("error", update={"status": "ERROR", "error": str(error)}, message=str(error))

        def start():
            guard()
            state.start(
                lambda: SweepTrainer(
                    root, plan, state, guard, args.width, reference=args.reference
                ).run()
            )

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
                            "status": state.data["status"],
                            "metrics": state.snapshot(0)["metrics"],
                            "write_metrics": state.data.get("write_metrics"),
                        }
                    ),
                    flush=True,
                )
            else:
                try:
                    http.serve_forever()
                except KeyboardInterrupt:
                    if state.worker and state.worker.is_alive():
                        if state.data["status"] in ("RUNNING", "PAUSED"):
                            state.request("stop")
                        state.worker.join()
            if state.data["status"] == "ERROR":
                raise SystemExit(state.data["error"])


if __name__ == "__main__":
    main()
