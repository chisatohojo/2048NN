"""Open genuine Phase 7.10 game tapes in a local read-only Evolution Arena."""

import argparse
import json
from urllib.parse import parse_qs, urlsplit

from learning_2048.gen2.live_archive import pair
from learning_2048.gen2.replay import decode_game
from learning_2048.gen2.replay_server import STATIC, server
from scripts.phase710_config import ARTIFACTS, RUN, load_plan, require


def label(condition):
    if condition == "ga-899":
        return "GA 第899世代代表"
    if condition.startswith("legacy-"):
        return f"第一世代 固定2手 · モデル{condition[-1]}"
    _, number, age, depth = condition.split("-")
    return f"系統{number} · {'未学習' if age == 'initial' else '学習済み'} · Neural-{depth}"


def html(results):
    body = (STATIC / "study.html").read_text(encoding="utf-8")
    training = results["verified_training_games"]
    evaluation = results["verified_evaluation_games"]
    updates = sum(item["td"]["count"] for item in results["training"])
    replacement = {
        "PHASE 7.5": "PHASE 7.10",
        "Phase 7.5": "Phase 7.10",
        "REPLAY · 100世代": "REPLAY · AFTERSTATE TD",
        "100世代の進化記録": "Afterstate TDの学習記録",
        (
            "学習は32個体、100世代、12,800ゲーム。"
            "独立評価は5世代の代表個体、共通200 seed、1,000ゲーム。"
        ): f"学習 {training:,}ゲーム、勾配更新 {updates:,}回、独立評価 {evaluation:,}ゲーム。",
        'href="/replay?source=live">学習ゲーム': 'href="/growth-chart">学習曲線',
        (
            'href="/replay?source=live"><h3>学習ゲーム</h3><p>世代別の得点、個体と親子関係、'
            "1・4・8面リプレイ。選抜用seedは世代ごとに異なります。"
        ): (
            'href="/growth-chart"><h3>学習曲線</h3><p>学習ゲーム数に対する得点、価値の誤差と更新を確認します。'
        ),
        "最高得点と最大タイルを更新したゲームを再生します。": (
            "学習途中の代表、学習中の最高得点、独立評価での最高得点を再生します。"
        ),
        "任意の代表2個体": "任意の2条件",
    }
    for old, updated in replacement.items():
        body = body.replace(old, updated)
    return body.encode()


def javascript():
    code = (STATIC / "study.js").read_text(encoding="utf-8")
    for old, new in (
        ("`第${game.generation}世代 · ${game.individual_id}`", "game.label"),
        ("`第${p.generation}世代 · ${p.individual_id}`", "p.label"),
        ("右の個体", "右の条件"),
        ("左の個体", "左の条件"),
        ("candidates[candidates.length - 1][0]", '"neural-1-final-2"'),
        ("`得点 ${locale(r.score)} · 第${r.generation}世代 · ${r.individual_id}`", "r.label"),
        ("更新した記録", "保存済みゲーム"),
        ("学習ゲームの歴代記録", "学習途中と最高記録"),
        (
            "世代ごとに異なる選抜用seedで記録したゲームです。",
            "学習リプレイは探索操作を含みます。独立評価は共通seedでの記録です。",
        ),
        ('choice.value}`], "selection"', 'choice.value}`], "record"'),
    ):
        require(old in code, "Shared replay viewer changed")
        code = code.replace(old, new, 1)
    return code.encode()


def archive_server(plan, port):
    results = json.loads((ARTIFACTS / "results.json").read_bytes())
    require(results["complete"] and pair(RUN / "final", 0, 0) is not None, "Study is incomplete")
    outcomes = results["evaluation"]
    conditions = [
        f"{spec['id']}-{variant}"
        for spec in plan["lineages"]
        for variant in ("initial-1", "final-1", "final-2")
    ] + ["ga-899", *(f"legacy-{i}" for i in range(5))]
    pointers = {}
    for run in results["training"]:
        for key, kind in (("middle_game", "学習途中"), ("highest_game", "学習中最高")):
            pointer = run[key]
            model = run["condition"].split("-")[-1]
            suffix = f"系統{model} · 第{pointer['game']}ゲーム · 累計{pointer['steps']:,}手"
            pointers[f"{run['condition']}-{key}"] = (f"{kind} · {suffix}", pointer)
    best = results["highest_independent"]
    pointers["highest-independent"] = (f"独立評価最高 · {label(best['condition'])}", best)
    content = html(results)
    logic = javascript()
    http = server(None, port)

    def decoded(game, name, role, title, digest=None):
        row = {
            "schema_version": 1,
            "id": name,
            "seed_role": role,
            "seed": str(game["seed"]),
            "label": title,
            "end_reason": game["end_reason"],
            "frames": decode_game(game, plan["step_cap"]),
        }
        if digest:
            row["sha256"] = digest
        return row

    def independent_game(name, slot):
        if name not in outcomes or not 0 <= slot < outcomes[name]["games"]:
            raise KeyError("Unknown game")
        return pair(RUN / "evaluation" / name, slot, 0)

    class Handler(http.RequestHandlerClass):
        def do_GET(self):
            host = self.headers.get_all("Host")
            local = http.server_port
            if host not in ([f"127.0.0.1:{local}"], [f"localhost:{local}"]):
                self.json({"error": "Invalid Host"}, 403)
                return
            parts = urlsplit(self.path)
            args = parse_qs(parts.query)
            route = parts.path
            try:
                if route in ("/", "/independent", "/records"):
                    self.send(200, "text/html; charset=utf-8", content)
                elif route == "/study.js":
                    self.send(200, "text/javascript; charset=utf-8", logic)
                elif route == "/study.css":
                    self.send(200, "text/css; charset=utf-8", (STATIC / "study.css").read_bytes())
                elif route == "/arena.css":
                    rows = b".board{grid-template-rows:repeat(4,minmax(0,1fr))}"
                    self.send(
                        200, "text/css; charset=utf-8", (STATIC / "arena.css").read_bytes() + rows
                    )
                elif route == "/growth-chart":
                    self.send(200, "image/png", (ARTIFACTS / "growth.png").read_bytes())
                elif route == "/api/independent/catalog":
                    self.json(
                        {
                            "schema_version": 1,
                            "champions": [
                                {"generation": name, "label": label(name)} for name in conditions
                            ],
                            "seeds": list(map(str, plan["evaluation_seeds"])),
                        }
                    )
                elif route == "/api/independent/game":
                    name = args["generation"][0]
                    result = independent_game(name, int(args["slot"][0]))
                    self.json(
                        decoded(
                            result["game"],
                            result["id"],
                            "independent",
                            label(name),
                            result["model_sha256"],
                        )
                    )
                elif route == "/api/study/records":
                    self.json(
                        {
                            "schema_version": 1,
                            "score": [
                                {"id": key, "label": f"{title} · {pointer['score']:,}点"}
                                for key, (title, pointer) in pointers.items()
                            ],
                            "tile": [],
                        }
                    )
                elif route == "/api/study/record":
                    key = args["id"][0]
                    title, pointer = pointers[key]
                    name = pointer["condition"]
                    if "slot" in pointer:
                        game = independent_game(name, pointer["slot"])["game"]
                    else:
                        snapshot = pair(RUN / name / "checkpoints", pointer["checkpoint"], 0)
                        game = snapshot["games"][pointer["offset"]]["game"]
                    self.json(decoded(game, key, "record", title))
                else:
                    super().do_GET()
            except (ValueError, KeyError, OSError, TypeError, IndexError) as error:
                self.json({"error": str(error)}, 422)

        def do_POST(self):
            self.json({"error": "Read-only archive"}, 405)

    http.RequestHandlerClass = Handler
    return http


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18764)
    args = parser.parse_args()
    with archive_server(load_plan(), args.port) as http:
        print(f"http://127.0.0.1:{http.server_port}/", flush=True)
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
