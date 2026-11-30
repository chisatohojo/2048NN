"""Serve the frozen prefix and new suffix through one read-only Evolution Arena."""

import argparse
import json
from urllib.parse import parse_qs, urlsplit

from learning_2048.gen2.live_archive import pair
from learning_2048.gen2.replay import require
from learning_2048.gen2.replay_server import STATIC
from learning_2048.gen2.sweep_archive import SweepArchive
from learning_2048.gen2.sweep_live import SweepLive
from scripts.phase74_live import make_server
from scripts.phase75_view import IndependentArchive
from scripts.phase78_guard import ARTIFACTS
from scripts.phase78_run import PARENT, RUN, RUN_ID, load_plan, parent_checkpoint
from scripts.phase78_train import FIRST
from scripts.phase613r_store import encode, sha


class CombinedArchive:
    def __init__(self, parent, root, old_plan, plan, last):
        self.old = SweepArchive(parent, old_plan)
        self.new = SweepArchive(
            root,
            {**plan, "generation_seeds": old_plan["generation_seeds"] + plan["generation_seeds"]},
        )
        self.last = last
        self.summaries = None

    def select(self, generation):
        if not 0 <= generation <= self.last:
            raise KeyError("Unknown generation")
        return self.old if generation < FIRST else self.new

    def catalog(self, offset, limit):
        stop = min(self.last + 1, offset + limit)
        if self.summaries is None and offset == 0 and stop == self.last + 1:
            self.summaries = [self.select(g).index(g)["summary"] for g in range(self.last + 1)]
        entries = (
            [self.select(g).index(g)["summary"] for g in range(offset, stop)]
            if self.summaries is None
            else self.summaries[offset:stop]
        )
        return {
            "schema_version": 1,
            "partial": True,
            "total": self.last + 1,
            "generations": entries,
        }

    def generation(self, number):
        return self.select(number).generation(number, self.last + 1)

    def game(self, ident):
        number = int(ident.split("-game", 1)[0][1:])
        return self.select(number).game(ident, self.last + 1)


def replay_js():
    body = (STATIC / "study.js").read_text(encoding="utf-8")
    target = "    seek(0);\n  } catch (problem)"
    require(target in body, "Shared replay JavaScript changed")
    return body.replace(
        target, "    seek(games[0].start_at ?? 0);\n  } catch (problem)", 1
    ).encode()


def study_server(plan, port):
    old = parent_checkpoint(plan)[0]["plan"]
    final = pair(RUN / "study-final", 0, 0)
    selection = pair(RUN / "champions", 0, 0)
    growth = json.loads((ARTIFACTS / "growth.json").read_bytes())
    require(
        final is not None
        and final["last_generation"] == growth["last_verified_generation"] == 499
        and final["training_games"] == 51200
        and final["independent_games"] == 1200
        and final["champions_sha256"] == sha(encode(selection))
        and final["training_sha256"] == growth["training_sha256"],
        "Study archive is incomplete or differs from the registered run",
    )
    combined = CombinedArchive(PARENT, RUN, old, plan, 499)
    independent = IndependentArchive(RUN, plan, selection)
    return archived_server(RUN, plan, combined, independent, growth, ARTIFACTS, "7.8", port)


def archived_server(run, plan, combined, independent, growth, artifacts, phase, port):
    count = combined.last + 1
    games = sum(row["games"] for row in growth["generations"])
    records = growth["score_and_tile_records"]
    highs = growth["high_tile_games"]
    known_highs = {r["id"] for r in records["tile"]}
    tiles = sorted(
        [
            *records["tile"],
            *[{**r, "tile_reached": r["max_tile"]} for r in highs if r["id"] not in known_highs],
        ],
        key=lambda r: (r["generation"], r["id"], r["step"]),
    )
    records = {"score": records["score"], "tile": tiles}
    by_id = {r["id"]: r for group in records.values() for r in group}
    starts = {r["id"]: max(0, r["step"] - 1) for r in highs}
    ancestry = {}
    roots = {}
    for row in growth["ancestry"]:
        ident = row["id"]
        parent_id = row["parent_id"]
        roots[ident] = roots[parent_id] if parent_id else f"founder:{ident}"
        ancestry.setdefault(row["generation"], {})[ident] = roots[ident]
    compact = [
        {
            "generation": item["generation"],
            "founders": item["diversity"]["founder_descendants"],
            "max_founder_share": item["diversity"]["max_founder_share"],
            "disagreement": item["diversity"]["fixed_board_action_disagreement"],
            **(
                {"archive_label": combined.select(item["generation"]).root.name}
                if phase != "7.8"
                else {}
            ),
        }
        for item in growth["generations"]
    ]
    del growth
    live = SweepLive(run.name, 32, 1)
    live.data.update(finished=True, completed_games=games, completed_generations=count)
    server = make_server(run, plan, live, None, port)
    independent_link = '<a href="/independent">独立評価</a>' if independent else ""
    nav = (
        f'<nav class="study-links"><a href="/">Phase {phase} 概要</a>'
        f'<a href="/records">歴代記録・1024以上</a>{independent_link}'
        f'<a href="/growth-chart">{count}世代の成長曲線</a></nav>'
    ).encode()

    class Handler(server.RequestHandlerClass):
        def do_GET(self):
            if not self.valid_host():
                self.json({"error": "Invalid Host"}, 403)
                return
            parts = urlsplit(self.path)
            args = parse_qs(parts.query)
            route = parts.path
            try:
                if route in ("/", "/records", "/independent"):
                    if route == "/independent" and independent is None:
                        raise KeyError("Independent evaluation is incomplete")
                    body = (STATIC / "study.html").read_text(encoding="utf-8")
                    body = body.replace("PHASE 7.5", f"PHASE {phase}").replace(
                        "Phase 7.5", f"Phase {phase}"
                    )
                    body = body.replace("100世代", f"{count}世代").replace("12,800", f"{games:,}")
                    if independent is not None:
                        models = len(independent.people)
                        body = body.replace("5世代の代表個体", f"{models}世代の代表個体").replace(
                            "1,000", f"{models * len(plan['independent_seeds']):,}"
                        )
                    else:
                        body = body.replace('<a href="/independent">独立評価</a>', "")
                        body = body.replace(
                            'href="/independent"><h3>独立評価</h3>',
                            'hidden href="/independent"><h3>独立評価</h3>',
                        ).replace(
                            "独立評価は5世代の代表個体、共通200 seed、1,000ゲーム。",
                            "独立評価は未完了です。",
                        )
                    body = body.replace("歴代記録</h3>", "歴代記録と1024以上</h3>")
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
                        b"</head>",
                        (
                            f'<script src="/phase78-lineage.js" data-generations="{count}" '
                            "defer></script></head>"
                        ).encode(),
                        1,
                    )
                    self.send(200, "text/html; charset=utf-8", body)
                elif route == "/arena.css":
                    extra = (
                        b".board{grid-template-rows:repeat(4,minmax(0,1fr))}"
                        b"#charts .bars{overflow-x:auto;align-items:stretch}"
                        b"#charts .bars button{flex:0 0 26px}"
                        b".study-links{display:flex;gap:18px;flex-wrap:wrap;margin:0 0 16px}"
                        b".study-links a,.lineage-panel a{color:var(--accent)}"
                        b".lineage-panel{padding:14px;margin-top:14px;background:var(--panel);"
                        b"border:1px solid var(--line);border-radius:10px}"
                    )
                    self.send(
                        200, "text/css; charset=utf-8", (STATIC / "arena.css").read_bytes() + extra
                    )
                elif route in ("/study.css", "/phase78-lineage.js"):
                    kind = "text/css" if route.endswith(".css") else "text/javascript"
                    self.send(200, kind + "; charset=utf-8", (STATIC / route[1:]).read_bytes())
                elif route == "/study.js":
                    self.send(200, "text/javascript; charset=utf-8", replay_js())
                elif route == "/growth-chart":
                    self.send(200, "image/png", (artifacts / "growth.png").read_bytes())
                elif route in ("/api/catalog", "/api/latest"):
                    if route.endswith("latest"):
                        self.json(combined.catalog(combined.last, 1))
                    else:
                        offset = max(0, int(args.get("offset", ["0"])[0]))
                        limit = max(1, min(count, int(args.get("limit", [str(count)])[0])))
                        self.json(combined.catalog(offset, limit))
                elif route.startswith("/api/generation/"):
                    number = int(route.rsplit("/", 1)[1])
                    self.json({"schema_version": 1, "generation": combined.generation(number)})
                elif route.startswith("/api/game/"):
                    self.json(combined.game(route.rsplit("/", 1)[1]))
                elif route.startswith("/api/lineage/"):
                    number = int(route.rsplit("/", 1)[1])
                    combined.select(number)
                    self.json({"schema_version": 1, **compact[number], "people": ancestry[number]})
                elif route == "/api/independent/catalog":
                    if independent is None:
                        raise KeyError("Independent evaluation is incomplete")
                    self.json(independent.catalog())
                elif route == "/api/independent/game":
                    if independent is None:
                        raise KeyError("Independent evaluation is incomplete")
                    self.json(independent.game(int(args["generation"][0]), int(args["slot"][0])))
                elif route == "/api/study/records":
                    self.json({"schema_version": 1, "seed_role": "selection", **records})
                elif route == "/api/study/record":
                    key = args["id"][0]
                    self.json(
                        {
                            **by_id[key],
                            **combined.game(key),
                            "seed_role": "selection",
                            "start_at": starts.get(key, 0),
                        }
                    )
                elif route.startswith("/api/"):
                    self.json({"error": "Unknown study endpoint"}, 404)
                else:
                    super().do_GET()
            except KeyError as problem:
                self.json({"error": str(problem)}, 404)
            except (ValueError, OSError, TypeError, IndexError) as problem:
                self.json({"error": str(problem)}, 422)

        def do_POST(self):
            self.json({"error": "Read-only archive"}, 405)

    server.RequestHandlerClass = Handler
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True, choices=(RUN_ID,))
    parser.add_argument("--port", type=int, default=18762)
    args = parser.parse_args()
    with study_server(load_plan(), args.port) as http:
        print(f"http://127.0.0.1:{http.server_port}/", flush=True)
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
