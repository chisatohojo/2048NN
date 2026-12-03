"""Read-only Evolution Arena for the conditional Phase 7.15 archive."""

import argparse
import json
from urllib.parse import parse_qs, urlsplit

from learning_2048.gen2.live_archive import pair
from learning_2048.gen2.replay import decode_game
from learning_2048.gen2.replay_server import STATIC, server
from scripts.phase710_config import require
from scripts.phase713_view import STYLE
from scripts.phase713_view import html as shared_html
from scripts.phase713_view import javascript as shared_js
from scripts.phase715_config import ARTIFACTS, RUN, registered


def label(condition):
    stage, depth, suffix = condition.split("-")
    number = int(depth[-1])
    if stage == "frozen":
        role = "A" if number == 1 else "B"
        return f"系統{suffix.upper()} · 凍結{role} · 元学習 行動{number}手／TD1手"
    role = "C" if number == 1 else "D"
    return f"系統{suffix.upper()} · {role} · 継続 行動2手／TD{number}手"


def html():
    code = shared_html().decode()
    return (
        code.replace("Phase 7.13", "Phase 7.15")
        .replace("PHASE 7.13", "PHASE 7.15")
        .replace("経験収集の探索深さと学習", "TD目標の深さと継続学習")
        .replace(
            "学習はA（1手）・B（2手）の3対応組、6,000ゲーム。",
            "継続はC（TD1手）・D（TD2手）で3,000ゲーム。",
        )
        .replace("全6モデルを2手", "C/Dと凍結A/Bの全12モデルを2手")
        .replace("A/B記録", "C/D記録")
        .replace("学習推移", "TD目標の高速化")
    ).encode()


def javascript():
    return (
        shared_js()
        .decode()
        .replace("phase713-depth", "phase715-td")
        .replace("[2, 3, 4, 5, 0, 1]", "[2, 3, 4, 5, 6, 7]")
        .replace("games[i < 6 ? 0 : 6].seed", "games[0].seed")
        .replace("(game, i) => game.seed_role", "game => game.seed_role")
        .replace("(control, i) =>", "control =>")
        .replace(
            "(i < 6 ? seed.value : (Number(seed.value) + 1) % catalog.seeds.length)", "seed.value"
        )
        .replace(
            "最初の6面は選択seed、8面時の最後の2面は次のseedを使います。",
            "全表示面が同じ共通seedです。",
        )
        .replace("length: 1000", "length: 500")
        .replace(
            "Aは探索深さ1、Bは探索深さ2。両条件の学習にはepsilon-greedyを使用。",
            "行動選択はC/Dとも2手。目標はCが1手TD、Dが2手TD。",
        )
    ).encode()


def archive_server(plan, port):
    require(pair(RUN / "final", 0, 0) is not None, "Phase 7.15 incomplete")
    results = json.loads((ARTIFACTS / "results.json").read_bytes())
    outcomes, fits = results["evaluation"], results["training"]
    conditions = [condition for pair_ in results["groups"] for condition in pair_]
    records = {}
    for name in conditions:
        fit = fits.get(name)
        if fit is not None:
            records[f"{name}-best"] = ("training", label(name), fit["best"], False)
        records[f"{name}-independent-best"] = (
            "independent",
            label(name) + " · 評価Neural-2",
            outcomes[name]["best"],
            False,
        )
        for pointer in outcomes[name]["high_tiles"]:
            records[f"{name}-eval-high-{pointer['slot']}"] = (
                "independent",
                label(name) + " · 評価Neural-2",
                pointer,
                True,
            )
        for pointer in fit["high_tiles"] if fit is not None else ():
            if pointer["max_tile"] >= 2048:
                records[f"{name}-train-high-{pointer['game']}"] = (
                    "training",
                    label(name),
                    pointer,
                    True,
                )
    content, logic = html(), javascript()
    http = server(None, port)

    def independent(name, slot):
        if name not in outcomes or not 0 <= slot < len(plan["evaluation_seeds"]):
            raise KeyError("Invalid evaluation record")
        return pair(RUN / "evaluation" / name, slot, 0)

    def training(name, slot):
        if name not in fits or not 0 <= slot < len(fits[name]["training_index"]):
            raise KeyError("Invalid training record")
        checkpoint, offset = fits[name]["training_index"][slot]
        saved = pair(RUN / name / "checkpoints", checkpoint, 0)
        return saved["games"][offset]["game"]

    def frames(game, game_id, role, title, *, focus=False):
        record = {
            "schema_version": 1,
            "id": game_id,
            "seed_role": role,
            "seed": str(game["seed"]),
            "label": title,
            "end_reason": game["end_reason"],
            "frames": decode_game(game, plan["step_cap"]),
        }
        if focus:
            reached = next(row for row in game["milestones"] if row["tile"] == game["max_tile"])
            record["start_at"] = reached["step"] - 1
        return record

    class Handler(http.RequestHandlerClass):
        def do_GET(self):
            host = self.headers.get_all("Host")
            local = http.server_port
            if host not in ([f"127.0.0.1:{local}"], [f"localhost:{local}"]):
                self.json({"error": "Invalid Host"}, 403)
                return
            parts = urlsplit(self.path)
            args = parse_qs(parts.query)
            try:
                match parts.path:
                    case "/" | "/independent" | "/records" | "/training":
                        self.send(200, "text/html; charset=utf-8", content)
                    case "/study.js":
                        self.send(200, "text/javascript; charset=utf-8", logic)
                    case "/study.css":
                        self.send(
                            200, "text/css", (STATIC / "study.css").read_bytes() + STYLE.encode()
                        )
                    case "/arena.css":
                        rows = b".board{grid-template-rows:repeat(4,minmax(0,1fr))}"
                        self.send(200, "text/css", (STATIC / "arena.css").read_bytes() + rows)
                    case "/growth-chart":
                        self.send(200, "image/png", (ARTIFACTS / "speed.png").read_bytes())
                    case "/api/independent/catalog":
                        self.json(
                            {
                                "schema_version": 1,
                                "champions": [
                                    {"generation": name, "label": label(name)}
                                    for name in conditions
                                ],
                                "seeds": list(map(str, plan["evaluation_seeds"])),
                            }
                        )
                    case "/api/independent/game":
                        name = args["generation"][0]
                        slot = int(args["slot"][0])
                        row = independent(name, slot)
                        title = f"{label(name)} · 評価Neural-2 · #{slot + 1}"
                        self.json(frames(row["game"], row["id"], "independent", title))
                    case "/api/training/game":
                        slot = int(args["slot"][0])
                        name = f"phase715-td{args['depth'][0]}-{args['pair'][0]}"
                        game = training(name, slot)
                        title = f"{label(name)} · 学習 #{slot + 1}"
                        self.json(frames(game, f"{name}-train-{slot}", "training", title))
                    case "/api/study/records":
                        self.json(
                            {
                                "schema_version": 1,
                                "score": [
                                    {
                                        "id": key,
                                        "label": (
                                            f"{title} · {pointer['max_tile']:,} · "
                                            f"{pointer['score']:,}点"
                                        ),
                                    }
                                    for key, (_, title, pointer, _) in records.items()
                                ],
                                "tile": [],
                            }
                        )
                    case "/api/study/record":
                        key = args["id"][0]
                        role, title, pointer, focus = records[key]
                        name = pointer["condition"]
                        if role == "independent":
                            game = independent(name, pointer["slot"])["game"]
                        else:
                            game = training(name, pointer["game"] - 1)
                        self.json(frames(game, key, "record", title, focus=focus))
                    case _:
                        super().do_GET()
            except (ValueError, KeyError, OSError, TypeError, IndexError) as error:
                self.json({"error": str(error)}, 422)

        def do_POST(self):
            self.json({"error": "Read-only archive"}, 405)

    http.RequestHandlerClass = Handler
    return http


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18768)
    args = parser.parse_args()
    with archive_server(registered()[0], args.port) as http:
        print(f"http://127.0.0.1:{http.server_port}/", flush=True)
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
