"""Local read-only Evolution Arena adapter for Phase 7.13."""

import argparse
import json
from urllib.parse import parse_qs, urlsplit

from learning_2048.gen2.live_archive import pair
from learning_2048.gen2.replay import decode_game
from learning_2048.gen2.replay_server import STATIC, server
from scripts import phase711_view
from scripts.phase710_config import require
from scripts.phase713_run import ARTIFACTS, RUN, registered


def label(condition):
    _, depth, suffix = condition.split("-")
    number = int(depth[-1])
    return f"系統{suffix.upper()} · {'A' if number == 1 else 'B'} 学習Neural-{number}"


def html():
    template = (STATIC / "study.html").read_text(encoding="utf-8")
    fixes = (
        ("Phase 7.5", "Phase 7.13"),
        ("PHASE 7.5", "PHASE 7.13"),
        ("REPLAY · 100世代", "REPLAY · AFTERSTATE TD"),
        ("100世代の進化記録", "経験収集の探索深さと学習"),
        (
            "学習は32個体、100世代、12,800ゲーム。"
            "独立評価は5世代の代表個体、共通200 seed、1,000ゲーム。",
            "学習はA（1手）・B（2手）の3対応組、6,000ゲーム。"
            "独立評価は全6モデルを2手に揃え、共通200 seedで比較。",
        ),
        ('href="/replay?source=live"', 'href="/training"'),
        (
            "世代別の得点、個体と親子関係、1・4・8面リプレイ。選抜用seedは世代ごとに異なります。",
            "同じ系統・ゲーム番号のA/B記録を再生します。学習時の探索操作を含みます。",
        ),
        (
            "選抜に使用していない同じseedで、任意の代表2個体の保存済みゲームを比較します。",
            "固定2手の保存ゲームを1・2・4・8面で比較します。",
        ),
        (
            "最高得点と最大タイルを更新したゲームを再生します。",
            "学習と独立評価の高タイル到達・最高得点を再生します。",
        ),
        (
            '<a href="/training">学習ゲーム</a>',
            '<a href="/training">学習ゲーム</a><a href="/growth-chart">学習推移</a>',
        ),
    )
    for old, new in fixes:
        require(old in template, "Shared HTML changed")
        template = template.replace(old, new)
    return template.encode()


def javascript():
    logic = phase711_view.javascript().decode()
    changes = (
        ("phase711-neural-a-5000-2", "phase713-depth2-a"),
        ("phase711-neural-a-1000-2", "phase713-depth1-a"),
        ("[0, 2, 4, 5, 6, 7][i - 2]", "[2, 3, 4, 5, 0, 1][i - 2]"),
        ("games.some(game =>", "games.some((game, i) =>"),
        ("game.seed !== games[0].seed", "game.seed !== games[i < 6 ? 0 : 6].seed"),
        ("return mount(active.map(control =>\n", "return mount(active.map((control, i) =>\n"),
        (
            '+ "&slot=" + seed.value',
            '+ "&slot=" + (i < 6 ? seed.value : (Number(seed.value) + 1) % catalog.seeds.length)',
        ),
        (
            "左右は同じ初期seedの保存ゲームです。操作数をそろえて再生し、終了した盤面は最終状態を保持します。",
            "全モデルを固定Neural-2で評価。最初の6面は選択seed、8面時の最後の2面は次のseedを使います。",
        ),
        (
            '(location.pathname === "/independent" ? independent() : records()).catch(fail);',
            '(location.pathname === "/independent" ? independent() : '
            'location.pathname === "/training" ? training() : records()).catch(fail);',
        ),
    )
    for old, new in changes:
        require(old in logic, "Shared replay script changed")
        logic = logic.replace(old, new)
    return (
        logic
        + """
async function training() {
  const choices = select("系統", "study-training-pair",
    ["a","b","c"].map(n => [n, n.toUpperCase()]));
  const games = select("学習ゲーム", "study-training-game",
    Array.from({length: 1000}, (_, i) => [i, String(i + 1)]));
  element("study-heading").textContent = "同じ学習seedの記録";
  element("study-note").textContent =
    "Aは探索深さ1、Bは探索深さ2。両条件の学習にはepsilon-greedyを使用。";
  const update = () => mount([1, 2].map(depth =>
    "/api/training/game?depth=" + depth + "&pair=" + choices.value
      + "&slot=" + games.value), "training");
  choices.onchange = update;
  games.onchange = update;
  await update();
}
"""
    ).encode()


STYLE = """
.study-replay .boards[data-mode="2"]{grid-template-columns:repeat(2,minmax(0,440px))}
.study-replay .boards:is([data-mode="4"],[data-mode="8"]){
  grid-template-columns:repeat(4,minmax(0,300px))}
.study-replay .boards:is([data-mode="4"],[data-mode="8"]) .board{
  width:min(100%,188px);margin:auto}
.study-replay .boards:is([data-mode="4"],[data-mode="8"]) .card{padding:9px}
.study-replay .boards:is([data-mode='4'],[data-mode='8']) .hash{display:none}
.controls [hidden]{display:none!important}
@media(max-width:800px){
  .study-replay .boards:is([data-mode="4"],[data-mode="8"]){
    grid-template-columns:repeat(2,minmax(0,1fr))}}
"""


def archive_server(plan, port):
    require(pair(RUN / "final", 0, 0) is not None, "Phase 7.13 incomplete")
    results = json.loads((ARTIFACTS / "results.json").read_bytes())
    outcomes, fits = results["evaluation"], results["training"]
    conditions = [condition for pair_ in results["groups"] for condition in pair_]
    records = {}
    for name in conditions:
        fit = fits[name]
        for title, pointer in fit["representative"].items():
            records[f"{name}-{title}"] = ("training", label(name), pointer, title == "tile")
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
        for pointer in fit["high_tiles"]:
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
                        self.send(200, "image/png", (ARTIFACTS / "growth.png").read_bytes())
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
                        name = f"phase713-depth{args['depth'][0]}-{args['pair'][0]}"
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
    parser.add_argument("--port", type=int, default=18766)
    args = parser.parse_args()
    with archive_server(registered()[0], args.port) as http:
        print(f"http://127.0.0.1:{http.server_port}/", flush=True)
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
