"""Read-only technical replay preview; never labels calibration as formal evaluation."""

import argparse
from urllib.parse import parse_qs, urlsplit

from learning_2048.gen2.live_archive import pair
from learning_2048.gen2.replay import decode_game
from learning_2048.gen2.replay_server import STATIC, server
from scripts.phase713_view import STYLE
from scripts.phase720_config import read
from scripts.phase720_view import html, javascript
from scripts.phase723_guard import ROOT, RUN

LABELS = {
    "A": "局所NN / Replay・固定target",
    "B": "局所NN / オンラインTD",
    "C": "N-Tuple / Replay・固定target",
    "D": "N-Tuple / オンラインTD",
}
SLOTS = [*range(26), *range(27, 32)]


def archive_server(port):
    assert not read(ROOT / "budget-gate.json")["passed"]
    content = (
        html().decode().replace("7.20", "7.23").replace("TRAINING ONLY", "TECHNICAL ONLY · HOLD")
    )
    content = content.replace("学習ゲーム", "技術試験リプレイ").replace("歴代記録", "技術記録")
    content = content.replace(
        '<a href="/growth-games">ゲーム数別曲線</a>', '<a href="/curve.png">技術試験曲線</a>'
    ).replace('<a href="/growth-cpu">CPU時間別曲線</a>', "")
    logic = javascript().decode().split("\nasync function training() {")[0]
    logic = logic.replace("学習 #${game.generation}", "技術 #${game.generation}")
    logic = logic.replace("${game.individual_id}", "${game.label}")
    logic += """
async function technical(){
 const data=await read('/api/catalog');
 const model=select('条件','study-model',data.cells.map(c=>[c,data.labels[c]]));
 const seed=select('技術seed番号','study-seed',data.slots.map((s,i)=>[i,'#'+(i+1)]));
 const count=select('表示面数','study-count',[[1,'1面'],[4,'4面'],[8,'8面']]);
 element('study-heading').textContent='技術試験記録 · 正式実験HOLD';
 element('study-note').textContent='技術用の1初期化のみ。500ゲーム学習・独立性能評価は未実施。8面は4条件×2つのseed（行ごとに共通seed）。';
 const update=async()=>{
  const start=data.cells.indexOf(model.value),n=Number(count.value),slot=Number(seed.value);
  const requests=Array.from({length:n},(_,i)=>'/api/game?cell='+
    data.cells[(start+i)%4]+'&slot='+data.slots[(slot+Math.floor(i/4))%data.slots.length]);
  await mount(requests,'technical');boardContainer.dataset.mode=String(n);
 };
 model.onchange=seed.onchange=count.onchange=update;
 await update();
}
element('study-replay').hidden=false;element('study-play').onclick=play;
for(const [id,f] of Object.entries({first:()=>0,back:()=>step-1,next:()=>step+1,last:endStep}))
 element('study-'+id).onclick=()=>{pause();seek(f());};
element('study-seek').oninput=e=>{pause();seek(Number(e.target.value));};
technical().catch(fail);
"""
    http = server(None, port)

    class Handler(http.RequestHandlerClass):
        def do_GET(self):
            if self.headers.get("Host") not in (
                f"127.0.0.1:{http.server_port}",
                f"localhost:{http.server_port}",
            ):
                self.json({"error": "Invalid Host"}, 403)
                return
            url = urlsplit(self.path)
            args = parse_qs(url.query)
            if url.path in ("/", "/training", "/records"):
                self.send(200, "text/html; charset=utf-8", content.encode())
            elif url.path == "/study.js":
                self.send(200, "text/javascript; charset=utf-8", logic.encode())
            elif url.path == "/study.css":
                css = STYLE + ".study-replay .card-head h3{font-size:13px;overflow-wrap:anywhere}"
                self.send(200, "text/css", (STATIC / "study.css").read_bytes() + css.encode())
            elif url.path == "/arena.css":
                self.send(
                    200,
                    "text/css",
                    (STATIC / "arena.css").read_bytes()
                    + b".board{grid-template-rows:repeat(4,minmax(0,1fr))}",
                )
            elif url.path == "/curve.png":
                self.send(200, "image/png", (ROOT / "technical-curve.png").read_bytes())
            elif url.path == "/api/catalog":
                self.json(
                    {"schema_version": 1, "cells": list(LABELS), "labels": LABELS, "slots": SLOTS}
                )
            elif url.path == "/api/game":
                c = args["cell"][0]
                slot = int(args["slot"][0])
                if c not in LABELS or slot not in SLOTS:
                    self.json({"error": "Unknown technical game"}, 404)
                    return
                game = pair(RUN / "technical" / f"{c}-0" / "games", slot, 0)["game"]
                self.json(
                    {
                        "schema_version": 1,
                        "id": f"{c}-{slot}",
                        "seed_role": "technical",
                        "seed": str(game["seed"]),
                        "generation": slot + 1,
                        "individual_id": c,
                        "label": c + " · " + LABELS[c],
                        "end_reason": game["end_reason"],
                        "frames": decode_game(game, 12000),
                    }
                )
            else:
                super().do_GET()

    http.RequestHandlerClass = Handler
    return http


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=18783)
    with archive_server(parser.parse_args().port) as http:
        print(f"http://127.0.0.1:{http.server_port}", flush=True)
        http.serve_forever()
