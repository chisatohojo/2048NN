"""Read-only Evolution Arena for the matched founder-cap study."""

import argparse
import json
from urllib.parse import parse_qs, urlsplit

from learning_2048.gen2.live_archive import pair
from learning_2048.gen2.replay import decode_game, require
from learning_2048.gen2.replay_server import STATIC
from learning_2048.gen2.sweep_archive import SweepArchive
from learning_2048.gen2.sweep_live import SweepLive
from scripts.phase74_live import make_server
from scripts.phase76_run import load_plan as load_control
from scripts.phase77_run import (
    ARTIFACTS,
    ROOT,
    RUN_IDS,
    RUNS,
    check_evaluation,
    intervention_plan,
    load_plan,
)
from scripts.phase613r_store import encode, sha

LABELS = {"initial": "共通・第0世代", "control": "A 従来・第99世代", "capped": "B 制限・第99世代"}


class IndependentArchive:
    def __init__(self, root, plan, selection):
        self.root, self.plan = root, plan
        self.people = [{**info, "label": LABELS[info["role"]]} for info in selection["champions"]]

    def catalog(self):
        return {
            "schema_version": 1,
            "champions": self.people,
            "seeds": list(map(str, self.plan["independent_seeds"])),
        }

    def game(self, role, slot):
        seeds = self.plan["independent_seeds"]
        if role not in LABELS or not 0 <= slot < len(seeds):
            raise KeyError("Unknown independent game")
        index = list(LABELS).index(role)
        info = self.people[index]
        row = pair(self.root / "independent" / role, index, slot)
        check_evaluation(row, info, slot, seeds[slot])
        game = row["game"]
        return {
            **info,
            "schema_version": 1,
            "id": row["id"],
            "seed_role": "independent",
            "seed": str(game["seed"]),
            "end_reason": game["end_reason"],
            "frames": decode_game(game, self.plan["step_cap"]),
        }


def study_script():
    body = (STATIC / "study.js").read_text(encoding="utf-8")
    replacements = (
        (
            "p.generation, `第${p.generation}世代 · ${p.individual_id}`",
            "p.role, `${p.label} · ${p.individual_id}`",
        ),
        (
            "`第${game.generation}世代 · ${game.individual_id}`",
            "`${game.label ?? `第${game.generation}世代`} · ${game.individual_id}`",
        ),
        (
            "  right.value = candidates[candidates.length - 1][0];",
            '  left.value = "control";\n  right.value = "capped";',
        ),
    )
    for old, new in replacements:
        require(old in body, "Shared replay template changed")
        body = body.replace(old, new, 1)
    return body.encode()


def study_server(run_id, plan, control, port):
    local = intervention_plan(plan, control, run_id)
    root = RUNS / run_id
    archive = pair(root / "study-final", 0, 0)
    final = pair(ROOT / "study-final", 0, 0)
    population = pair(root / "final", 0, 0)
    selection = pair(root / "champions", 0, 0)
    out = ARTIFACTS / run_id
    growth = json.loads((out / "growth.json").read_bytes())
    require(
        archive is not None
        and final is not None
        and archive == final["lineages"][run_id]
        and population["plan"] == local
        and population["generations"] == 100
        and archive["independent_games"] == 600
        and archive["champions_sha256"] == sha(encode(selection))
        and archive["training_sha256"] == growth["training_sha256"],
        "Study is incomplete or its archive differs from registration",
    )
    records = growth["score_and_tile_records"]
    records_by_id = {r["id"]: r for group in records.values() for r in group}
    trajectories = json.loads((out / "trajectories.json").read_bytes())
    independent = IndependentArchive(root, local, selection)
    replay = SweepArchive(root, local)
    state = SweepLive(run_id, 32, 1)
    state.data.update(finished=True, completed_games=12800, completed_generations=100)
    http = make_server(root, local, state, None, port)
    label = f"Phase 7.7 · 系統 {run_id[-1].upper()}"
    nav = (
        f'<nav class="study-links"><a href="/">{label}</a>'
        '<a href="/records">歴代記録</a><a href="/independent">独立A/B評価</a></nav>'
    ).encode()

    class Handler(http.RequestHandlerClass):
        def do_GET(self):
            if not self.valid_host():
                self.json({"error": "Invalid Host"}, 403)
                return
            parts = urlsplit(self.path)
            args = parse_qs(parts.query)
            route = parts.path
            try:
                if route in ("/", "/records", "/independent"):
                    body = (STATIC / "study.html").read_text(encoding="utf-8")
                    body = body.replace("PHASE 7.5", label).replace("Phase 7.5", label)
                    body = body.replace(
                        "5世代の代表個体、共通200 seed、1,000ゲーム",
                        "共通初期・A最終・B最終の代表3体、200 seed、600ゲーム",
                    )
                    self.send(200, "text/html; charset=utf-8", body.encode())
                elif route == "/replay":
                    if args.get("source") != ["live"]:
                        self.send_response(302)
                        self.send_header("Location", "/replay?source=live")
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    body = (
                        (STATIC / "index.html").read_bytes().replace(b"<main>", b"<main>" + nav, 1)
                    )
                    body = body.replace(
                        b"</head>", b'<script src="/phase77-founders.js" defer></script></head>', 1
                    )
                    self.send(200, "text/html; charset=utf-8", body)
                elif route == "/arena.css":
                    extra = (
                        b".board{grid-template-rows:repeat(4,minmax(0,1fr))}"
                        b"#charts .bars{overflow-x:auto;align-items:stretch}"
                        b"#charts .bars button{flex:0 0 26px}"
                        b".study-links{display:flex;gap:18px;flex-wrap:wrap;margin:0 0 16px}"
                        b".study-links a{color:var(--accent)}"
                        b".founder-panel{margin-top:16px;padding:16px;background:var(--panel);"
                        b"border:1px solid var(--line);border-radius:10px}"
                        b".founder-table{border-collapse:collapse;width:100%;max-width:720px}"
                        b".founder-table td,.founder-table th{text-align:left;padding:6px 10px;"
                        b"border-bottom:1px solid var(--line)}.founder-row{margin-top:8px}"
                    )
                    self.send(
                        200, "text/css; charset=utf-8", (STATIC / "arena.css").read_bytes() + extra
                    )
                elif route in ("/study.css", "/phase77-founders.js"):
                    kind = "text/css" if route.endswith(".css") else "text/javascript"
                    self.send(200, kind + "; charset=utf-8", (STATIC / route[1:]).read_bytes())
                elif route == "/study.js":
                    self.send(200, "text/javascript; charset=utf-8", study_script())
                elif route == "/api/independent/catalog":
                    self.json(independent.catalog())
                elif route == "/api/independent/game":
                    self.json(independent.game(args["generation"][0], int(args["slot"][0])))
                elif route == "/api/founders":
                    self.json({"schema_version": 1, "generations": trajectories})
                elif route == "/comparison-chart":
                    self.send(200, "image/png", (ARTIFACTS / "trajectories.png").read_bytes())
                elif route == "/api/study/records":
                    self.json({"schema_version": 1, "seed_role": "selection", **records})
                elif route == "/api/study/record":
                    key = args["id"][0]
                    self.json(
                        {**records_by_id[key], **replay.game(key, 100), "seed_role": "selection"}
                    )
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
    parser.add_argument("--run-id", required=True, choices=RUN_IDS)
    parser.add_argument("--port", type=int, default=18759)
    args = parser.parse_args()
    with study_server(args.run_id, load_plan(), load_control(), args.port) as http:
        print(f"http://127.0.0.1:{http.server_port}/", flush=True)
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
