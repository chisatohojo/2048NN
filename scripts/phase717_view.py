"""Serve the read-only Phase 7.17 Evolution Arena on localhost."""

import argparse
from urllib.parse import parse_qs, urlsplit

from learning_2048.gen2.live_archive import pair
from learning_2048.gen2.replay import decode_game
from learning_2048.gen2.replay_server import STATIC, server
from scripts.phase710_config import require
from scripts.phase713_view import STYLE
from scripts.phase716_view import html as prior_html
from scripts.phase716_view import javascript as prior_js
from scripts.phase717_config import ROOT, STUDY, evaluation_seeds, read, registered


def label(name):
    _, architecture, number = name.split("-")
    return f"組{number} · " + {"mlp": "A MLP", "local": "B 局所特徴"}[architecture]


def html(result):
    games = result["verified"]["training_games"]
    return (
        prior_html()
        .decode()
        .replace("Phase 7.16", "Phase 7.17")
        .replace("PHASE 7.16", "PHASE 7.17")
        .replace("MLPと局所盤面特徴の学習", "局所盤面特徴の等CPU時間比較")
        .replace(
            "A MLP・B 局所特徴の3組で6,000ゲームを学習。", f"A/Bの6対応組で{games:,}ゲームを学習。"
        )
        .replace(
            "6モデルを1手・2手探索で共通200 seed評価。", "12モデルをNeural-2で共通200 seed評価。"
        )
        .replace("Neural-1・Neural-2の保存ゲーム", "Neural-2の保存ゲーム")
        .replace(
            'href="/growth-chart">学習曲線</a>',
            'href="/growth-chart">CPU別学習曲線</a><a href="/growth-games">ゲーム数別学習曲線</a>',
        )
    ).encode()


def javascript():
    script, sep, _ = prior_js().decode().partition("\nasync function training() {")
    require(sep, "Shared training script changed")
    script = (
        script.replace("phase716-mlp-1-neural2", "phase717-mlp-01")
        .replace("phase716-local-1-neural2", "phase717-local-01")
        .replace("[0, 2, 5, 7, 9, 11]", "[2, 3, 4, 5, 6, 7]")
        .replace(
            "構造A/Bと探索深さ1/2を各盤面に表示します。", "全条件を固定Neural-2で評価しています。"
        )
    )
    return (
        script
        + """
async function training() {
  const data = await read('/api/training/catalog');
  const choice = select('対応組', 'study-training-pair', data.pairs.map(p => [p.id, p.id]));
  const mode = select('表示', 'study-training-mode', [
    ['both','A/B 共通ゲーム'], ['mlp','A MLP'], ['local','B 局所特徴']
  ]);
  const games = select('学習ゲーム', 'study-training-game', []);
  element('study-heading').textContent = '学習ゲームとCPU時間';
  const selected = () => data.pairs.find(p => p.id === choice.value);
  const update = () => {
    const rows = mode.value === 'both' ? selected().models :
      selected().models.filter(model => model.architecture === mode.value);
    return mount(rows.map(model => '/api/training/game?name=' +
      encodeURIComponent(model.name) + '&slot=' + games.value), 'training');
  };
  const choose = () => {
    const pair = selected();
    const rows = mode.value === 'both' ? pair.models :
      pair.models.filter(model => model.architecture === mode.value);
    element('study-note').textContent = pair.models.map(model =>
      model.label + ' ' + locale(model.games) + 'ゲーム／' + model.cpu_seconds.toFixed(3) + ' CPU秒'
    ).join('　');
    const available = Math.min(...rows.map(model => model.games));
    games.replaceChildren(...Array.from({length: available}, (_, i) => new Option('#' + (i+1), i)));
    return update();
  };
  choice.onchange = mode.onchange = choose;
  games.onchange = update;
  await choose();
}
"""
    ).encode()


def archive_server(plan, port):
    require(pair(STUDY / "final", 0, 0) is not None, "Phase 7.17 incomplete")
    data = read(ROOT / "results.json")
    outcomes, fits = data["evaluation"], data["training"]
    condition_names = [name for rows in data["pairs"] for name in rows]
    seeds = evaluation_seeds(plan)
    records = {}
    for collection in (fits, outcomes):
        for name, result in collection.items():
            best = result["best"]
            role = best["role"]
            records[f"{name}-{role}-best"] = (best, False)
            for high in result["high_tiles"]:
                records[f"{name}-{role}-high-{high['slot']}"] = (high, True)
    ranked = sorted(
        records, key=lambda key: (-records[key][0]["max_tile"], -records[key][0]["score"], key)
    )
    content, logic = html(data), javascript()
    http = server(None, port)

    def independent(name, slot):
        if name not in outcomes or not 0 <= slot < len(seeds):
            raise KeyError("Invalid evaluation record")
        return pair(STUDY / "evaluation" / name, slot, 0)["game"]

    def training(name, slot):
        if name not in fits or not 0 <= slot < fits[name]["games"]:
            raise KeyError("Invalid training record")
        checkpoint, offset = fits[name]["training_index"][slot]
        row = pair(STUDY / name / "checkpoints", checkpoint, 0)["games"][offset]
        return row["game"], row["cpu_ns"] / 1e9

    def frames(game, identity, role, title, step=0):
        return {
            "schema_version": 1,
            "id": identity,
            "seed_role": role,
            "seed": str(game["seed"]),
            "label": title,
            "end_reason": game["end_reason"],
            "start_at": max(0, step - 1),
            "frames": decode_game(game, plan["step_cap"]),
        }

    class Handler(http.RequestHandlerClass):
        def do_GET(self):
            host = self.headers.get_all("Host")
            port_ = http.server_port
            if host not in ([f"127.0.0.1:{port_}"], [f"localhost:{port_}"]):
                self.json({"error": "Invalid Host"}, 403)
                return
            address = urlsplit(self.path)
            args = parse_qs(address.query)
            try:
                match address.path:
                    case "/" | "/independent" | "/training" | "/records":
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
                    case "/growth-chart" | "/growth-games":
                        filename = (
                            "growth-cpu.png"
                            if address.path == "/growth-chart"
                            else "growth-games.png"
                        )
                        self.send(200, "image/png", (ROOT / filename).read_bytes())
                    case "/api/independent/catalog":
                        self.json(
                            {
                                "schema_version": 1,
                                "seeds": list(map(str, seeds)),
                                "champions": [
                                    {"generation": name, "label": label(name) + " · 評価 Neural-2"}
                                    for name in condition_names
                                ],
                            }
                        )
                    case "/api/independent/game":
                        name, slot = args["generation"][0], int(args["slot"][0])
                        game = independent(name, slot)
                        self.json(
                            frames(
                                game,
                                f"{name}-{slot:04d}",
                                "independent",
                                f"{label(name)} · Neural-2 · #{slot + 1}",
                            )
                        )
                    case "/api/training/catalog":
                        self.json(
                            {
                                "schema_version": 1,
                                "pairs": [
                                    {
                                        "id": f"{i:02d}",
                                        "models": [
                                            {
                                                "name": name,
                                                "label": label(name),
                                                **{
                                                    k: fits[name][k]
                                                    for k in (
                                                        "architecture",
                                                        "cpu_seconds",
                                                        "games",
                                                    )
                                                },
                                            }
                                            for name in names
                                        ],
                                    }
                                    for i, names in enumerate(data["pairs"], 1)
                                ],
                            }
                        )
                    case "/api/training/game":
                        name, slot = args["name"][0], int(args["slot"][0])
                        game, cpu = training(name, slot)
                        title = f"{label(name)} · #{slot + 1} · {cpu:.2f} CPU秒"
                        self.json(frames(game, f"{name}-train-{slot}", "training", title))
                    case "/api/study/records":
                        self.json(
                            {
                                "schema_version": 1,
                                "tile": [],
                                "score": [
                                    {
                                        "id": key,
                                        "label": (
                                            f"{label(p['condition'])} · "
                                            f"{'学習' if p['role'] == 'training' else '独立評価'}"
                                            f" · {p['max_tile']:,} · {p['score']:,}点"
                                        ),
                                    }
                                    for key in ranked
                                    for p in (records[key][0],)
                                ],
                            }
                        )
                    case "/api/study/record":
                        key = args["id"][0]
                        p, focus = records[key]
                        name, slot = p["condition"], p["slot"]
                        game = (
                            training(name, slot)[0]
                            if p["role"] == "training"
                            else independent(name, slot)
                        )
                        role = "学習" if p["role"] == "training" else "独立評価"
                        title = f"{label(name)} · {role} · #{slot + 1}"
                        self.json(
                            frames(game, key, "record", title, p["step_reached"] if focus else 0)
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
    parser.add_argument("--port", type=int, default=18770)
    args = parser.parse_args()
    with archive_server(registered()[0], args.port) as http:
        print(f"http://127.0.0.1:{http.server_port}/", flush=True)
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
