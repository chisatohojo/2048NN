"""Serve the completed study and both replay sources on the local Evolution Arena."""

import argparse
import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from learning_2048.gen2.live_archive import pair
from learning_2048.gen2.replay import decode_game, require
from learning_2048.gen2.replay_server import STATIC
from learning_2048.gen2.sweep_archive import SweepArchive
from learning_2048.gen2.sweep_live import SweepLive
from scripts.phase74_live import make_server
from scripts.phase75_run import ARTIFACTS, RUN_ID, champions, check_evaluation, load_plan

STATIC_ROUTES = {
    "/": ("study.html", "text/html"),
    "/independent": ("study.html", "text/html"),
    "/records": ("study.html", "text/html"),
    "/study.js": ("study.js", "text/javascript"),
    "/study.css": ("study.css", "text/css"),
}


class IndependentArchive:
    def __init__(self, root, plan, selection):
        self.root, self.plan = root, plan
        self.people = {info["generation"]: info for info in selection["champions"]}

    def catalog(self):
        return {
            "schema_version": 1,
            "seed_role": "independent",
            "champions": list(self.people.values()),
            "seeds": list(map(str, self.plan["independent_seeds"])),
        }

    def game(self, generation, slot):
        seeds = self.plan["independent_seeds"]
        if generation not in self.people or not 0 <= slot < len(seeds):
            raise KeyError("Independent game is outside the registered schedule")
        info = self.people[generation]
        row = pair(self.root / "independent" / f"{generation:05d}", generation, slot)
        check_evaluation(row, info, slot, seeds[slot])
        game = row["game"]
        return {
            **info,
            "schema_version": 1,
            "seed_role": "independent",
            "id": row["id"],
            "seed": str(game["seed"]),
            "end_reason": game["end_reason"],
            "frames": decode_game(game, self.plan["step_cap"]),
        }


def study_server(root, plan, port):
    training = pair(root / "final", 0, 0)
    whole = pair(root / "study-final", 0, 0)
    require(
        training is not None
        and whole is not None
        and training["plan"] == plan
        and whole["run_id"] == root.name
        and training["games"] == whole["training_games"] == 12800
        and whole["independent_games"] == 1000,
        "Study is incomplete or does not match the registration",
    )
    complete = training["generations"]
    require(complete == 100, "Training is incomplete")
    selection, _ = champions(root, plan)
    independent = IndependentArchive(root, plan, selection)
    selection_archive = SweepArchive(root, plan)
    state = SweepLive(root.name, plan["population_size"], 1)
    state.data.update(
        finished=True, completed_games=training["games"], completed_generations=complete
    )
    archive_records = json.loads((ARTIFACTS / "growth.json").read_bytes())
    require(
        archive_records["training_sha256"] == whole["training_sha256"],
        "Study summary and archive do not match",
    )
    records = archive_records["score_and_tile_records"]
    del archive_records
    records_by_id = {r["id"]: r for group in records.values() for r in group}
    http = make_server(root, plan, state, None, port)

    class Handler(http.RequestHandlerClass):
        def do_GET(self):
            if not self.valid_host():
                self.json({"error": "Invalid Host"}, 403)
                return
            parts = urlsplit(self.path)
            route = parts.path
            args = parse_qs(parts.query)
            try:
                if route in STATIC_ROUTES:
                    filename, mime = STATIC_ROUTES[route]
                    self.send(200, mime + "; charset=utf-8", (STATIC / filename).read_bytes())
                elif route == "/replay":
                    if args.get("source") != ["live"]:
                        self.send_response(302)
                        self.send_header("Location", "/replay?source=live")
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    nav = (
                        '<nav class="study-links"><a href="/">Phase 7.5 概要</a>'
                        '<a href="/records">歴代記録</a><a href="/independent">'
                        "独立評価</a></nav>"
                    ).encode()
                    body = (
                        (STATIC / "index.html").read_bytes().replace(b"<main>", b"<main>" + nav, 1)
                    )
                    self.send(200, "text/html; charset=utf-8", body)
                elif route == "/arena.css":
                    extra = (
                        b".board{grid-template-rows:repeat(4,minmax(0,1fr))}"
                        b"#charts .bars{overflow-x:auto;align-items:stretch}"
                        b"#charts .bars button{flex:0 0 26px}"
                        b".study-links{display:flex;gap:18px;flex-wrap:wrap;margin:0 0 16px}"
                        b".study-links a{color:var(--accent)}"
                    )
                    self.send(
                        200, "text/css; charset=utf-8", (STATIC / "arena.css").read_bytes() + extra
                    )
                elif route == "/api/independent/catalog":
                    self.json(independent.catalog())
                elif route == "/api/independent/game":
                    self.json(independent.game(int(args["generation"][0]), int(args["slot"][0])))
                elif route == "/api/study/records":
                    self.json({"schema_version": 1, "seed_role": "selection", **records})
                elif route == "/api/study/record":
                    ident = args["id"][0]
                    saved = records_by_id[ident]
                    replay = selection_archive.game(ident, complete)
                    self.json({**saved, **replay, "seed_role": "selection"})
                elif route.startswith("/api/") and args.get("source") != ["live"]:
                    self.json({"error": "Unknown study endpoint"}, 404)
                else:
                    super().do_GET()
            except KeyError as error:
                self.json({"error": str(error)}, 404)
            except (ValueError, OSError, TypeError, IndexError) as error:
                self.json({"error": str(error)}, 422)

        def do_POST(self):
            self.json({"error": "Read-only archive"}, 405)

    http.RequestHandlerClass = Handler
    return http


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True, choices=(RUN_ID,))
    parser.add_argument("--port", type=int, default=18755)
    args = parser.parse_args()
    root = Path("runs/phase75/live") / args.run_id
    with study_server(root, load_plan(), args.port) as http:
        print(f"http://127.0.0.1:{http.server_port}/", flush=True)
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
