"""Read-only EVOLUTION ARENA for the Phase 7.16 architecture comparison."""

import argparse
from urllib.parse import parse_qs, urlsplit

from learning_2048.gen2.live_archive import pair
from learning_2048.gen2.replay import decode_game
from learning_2048.gen2.replay_server import STATIC, server
from scripts.phase710_config import require
from scripts.phase713_view import STYLE
from scripts.phase715_view import html as prior_html
from scripts.phase715_view import javascript as prior_js
from scripts.phase716_config import ROOT, STUDY, evaluation_seeds, read, registered


def label(condition):
    parts = condition.split("-")
    architecture = {"mlp": "A MLP", "local": "B 局所特徴"}[parts[1]]
    detail = f"評価 Neural-{parts[3][-1]}" if len(parts) == 4 else "学習 Neural-1"
    return f"組{parts[2]} · {architecture} · {detail}"


def html():
    return (
        prior_html()
        .decode()
        .replace("Phase 7.15", "Phase 7.16")
        .replace("PHASE 7.15", "PHASE 7.16")
        .replace("TD目標の深さと継続学習", "MLPと局所盤面特徴の学習")
        .replace(
            "継続はC（TD1手）・D（TD2手）で3,000ゲーム。",
            "A MLP・B 局所特徴の3組で6,000ゲームを学習。",
        )
        .replace(
            "C/Dと凍結A/Bの全12モデルを2手に揃え、共通200 seedで比較。",
            "6モデルを1手・2手探索で共通200 seed評価。",
        )
        .replace("C/D記録", "A/B記録")
        .replace("固定2手の保存ゲーム", "Neural-1・Neural-2の保存ゲーム")
        .replace("歴代記録", "高タイル・最高得点")
        .replace("TD目標の高速化", "学習曲線")
    ).encode()


def javascript():
    return (
        prior_js()
        .decode()
        .replace("phase715-td1-a", "phase716-mlp-1-neural2")
        .replace("phase715-td2-a", "phase716-local-1-neural2")
        .replace("[2, 3, 4, 5, 6, 7]", "[0, 2, 5, 7, 9, 11]")
        .replace("全モデルを固定Neural-2で評価。", "構造A/Bと探索深さ1/2を各盤面に表示します。")
        .replace('["a","b","c"]', '["1","2","3"]')
        .replace("length: 500", "length: 1000")
        .replace(
            "行動選択はC/Dとも2手。目標はCが1手TD、Dが2手TD。",
            "A/BともNeural-1＋εで経験収集し、1手TDで学習しました。",
        )
        .replace("[1, 2].map(depth =>", '["mlp", "local"].map(architecture =>')
        .replace(
            '"/api/training/game?depth=" + depth',
            '"/api/training/game?architecture=" + architecture',
        )
    ).encode()


def archive_server(plan, port):
    require(pair(STUDY / "final", 0, 0) is not None, "Phase 7.16 incomplete")
    results = read(ROOT / "results.json")
    outcomes, fits = results["evaluation"], results["training"]
    records = {}
    for collection in (fits, outcomes):
        for name, outcome in collection.items():
            records[f"{name}-best"] = (outcome["best"], False)
            for pointer in outcome["high_tiles"]:
                records[f"{name}-high-{pointer['slot']}"] = (pointer, True)
    highest = sorted(
        records, key=lambda key: (-records[key][0]["max_tile"], -records[key][0]["score"], key)
    )
    seeds = evaluation_seeds(plan)
    content, logic = html(), javascript()
    http = server(None, port)

    def independent(name, slot):
        if name not in outcomes or not 0 <= slot < len(seeds):
            raise KeyError("Invalid evaluation record")
        return pair(STUDY / "evaluation" / name, slot, 0)["game"]

    def training(name, slot):
        if name not in fits or not 0 <= slot < len(fits[name]["training_index"]):
            raise KeyError("Invalid training record")
        checkpoint, offset = fits[name]["training_index"][slot]
        return pair(STUDY / name / "checkpoints", checkpoint, 0)["games"][offset]["game"]

    def frames(game, game_id, role, name, slot, reached=0):
        return {
            "schema_version": 1,
            "id": game_id,
            "seed_role": role,
            "seed": str(game["seed"]),
            "label": f"{label(name)} · #{slot + 1}",
            "end_reason": game["end_reason"],
            "start_at": max(0, reached - 1),
            "frames": decode_game(game, plan["step_cap"]),
        }

    class Handler(http.RequestHandlerClass):
        def do_GET(self):
            host = self.headers.get_all("Host")
            local = http.server_port
            if host not in ([f"127.0.0.1:{local}"], [f"localhost:{local}"]):
                self.json({"error": "Invalid Host"}, 403)
                return
            address = urlsplit(self.path)
            args = parse_qs(address.query)
            try:
                match address.path:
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
                        self.send(200, "image/png", (ROOT / "growth.png").read_bytes())
                    case "/api/independent/catalog":
                        self.json(
                            {
                                "schema_version": 1,
                                "champions": [
                                    {"generation": name, "label": label(name)} for name in outcomes
                                ],
                                "seeds": list(map(str, seeds)),
                            }
                        )
                    case "/api/independent/game":
                        name, slot = args["generation"][0], int(args["slot"][0])
                        self.json(
                            frames(
                                independent(name, slot),
                                f"{name}-{slot:04d}",
                                "independent",
                                name,
                                slot,
                            )
                        )
                    case "/api/training/game":
                        name = f"phase716-{args['architecture'][0]}-{args['pair'][0]}"
                        slot = int(args["slot"][0])
                        self.json(
                            frames(
                                training(name, slot), f"{name}-train-{slot}", "training", name, slot
                            )
                        )
                    case "/api/study/records":
                        self.json(
                            {
                                "schema_version": 1,
                                "score": [
                                    {
                                        "id": key,
                                        "label": f"{label(p['condition'])} · "
                                        f"{p['max_tile']:,} · {p['score']:,}点",
                                    }
                                    for key in highest
                                    for p in (records[key][0],)
                                ],
                                "tile": [],
                            }
                        )
                    case "/api/study/record":
                        key = args["id"][0]
                        pointer, focus = records[key]
                        role, name, slot = (pointer[k] for k in ("role", "condition", "slot"))
                        game = (independent if role == "independent" else training)(name, slot)
                        self.json(
                            frames(
                                game,
                                key,
                                "record",
                                name,
                                slot,
                                pointer["step_reached"] if focus else 0,
                            )
                        )
                    case _:
                        super().do_GET()
            except (KeyError, ValueError, OSError, TypeError, IndexError) as error:
                self.json({"error": str(error)}, 422)

        def do_POST(self):
            self.json({"error": "Read-only archive"}, 405)

    http.RequestHandlerClass = Handler
    return http


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18769)
    args = parser.parse_args()
    with archive_server(registered()[0], args.port) as http:
        print(f"http://127.0.0.1:{http.server_port}/", flush=True)
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
