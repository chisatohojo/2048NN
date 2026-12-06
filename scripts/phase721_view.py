"""Read-only independent evaluation replay using existing arena components."""

import argparse
from urllib.parse import parse_qs, urlsplit

from learning_2048.gen2.live_archive import pair
from learning_2048.gen2.replay import decode_game
from learning_2048.gen2.replay_server import STATIC, server
from scripts.phase713_view import STYLE
from scripts.phase720_config import read
from scripts.phase720_view import html as template
from scripts.phase720_view import javascript as shared_js
from scripts.phase721_guard import ROOT
from scripts.phase721_study import EVALUATION


def archive_server(port):
    results = read(ROOT / "results.json")["conditions"]
    high = read(ROOT / "high-tiles.json")["records"]
    content = (
        template()
        .decode()
        .replace("7.20", "7.21")
        .replace("TRAINING ONLY", "INDEPENDENT EVALUATION")
    )
    content = (
        content.replace("/growth-games", "/performance")
        .replace('<a href="/growth-cpu">CPU時間別曲線</a>', "")
        .replace("ゲーム数別曲線", "学習時点別性能")
        .replace("学習ゲーム", "独立評価")
        .replace("歴代記録", "高タイル到達")
    )
    logic = (
        shared_js()
        .decode()
        .split("\nasync function training() {")[0]
        .replace("学習 #${game.generation}", "評価 #${game.generation}")
        .replace("${game.individual_id}", "${game.label}")
        .replace(
            "article.append(head, board, metrics);",
            "article.append(head, board, metrics, node('p', game.architecture, 'lineage'));",
        )
        + """
async function independent() {
 const data=await read('/api/catalog');
 const model=select('評価条件','study-model',data.models.map(n=>[n,n]));
 const seed=select('共通seed番号','study-seed',Array.from({length:200},(_,i)=>[i,'#'+(i+1)]));
 const count=select('表示','study-count',[[1,'1面'],[4,'4面'],[8,'8面']]);
 const options=data.high.map((r,i)=>[i,r.model_id+' '+r.tile+' #'+(r.slot+1)]);
 const record=select('高タイル到達','study-high',[['','選択してください'],...options]);
 element('study-heading').textContent='固定2手・独立共通seed比較';
 element('study-note').textContent='local: 17局所特徴、3学習時点。legacy: 第一世代高速2手。';
 const update=async()=>{
  const start=data.models.indexOf(model.value), n=Number(count.value);
  const requests=Array.from({length:n},(_,i)=>'/api/game?name='+
    data.models[(start+i)%data.models.length]+'&slot='+seed.value);
  await mount(requests,'independent');
  boardContainer.dataset.mode=String(n);
 };
 model.onchange=seed.onchange=count.onchange=update;
 record.onchange=async()=>{if(record.value==='')return;const r=data.high[Number(record.value)];
  model.value=r.model_id;seed.value=r.slot;count.value=1;
  await update();seek(Math.max(0,r.step-1));};
 await update();
}
element('study-replay').hidden=false;
element('study-play').onclick=play;
for(const [id,p] of Object.entries({first:()=>0,back:()=>step-1,next:()=>step+1,last:endStep}))
 element('study-'+id).onclick=()=>{pause();seek(p());};
element('study-seek').oninput=e=>{pause();seek(Number(e.target.value));};
independent().catch(fail);
"""
    )
    http = server(None, port)

    class Handler(http.RequestHandlerClass):
        def do_GET(self):
            if self.headers.get("Host") not in (
                f"127.0.0.1:{http.server_port}",
                f"localhost:{http.server_port}",
            ):
                self.json({"error": "Invalid Host"}, 403)
                return
            address = urlsplit(self.path)
            args = parse_qs(address.query)
            if address.path in ("/", "/training", "/records"):
                self.send(200, "text/html; charset=utf-8", content.encode())
            elif address.path == "/study.js":
                self.send(200, "text/javascript; charset=utf-8", logic.encode())
            elif address.path == "/study.css":
                compact = ".study-replay .boards:is([data-mode='4'],[data-mode='8']) .tile"
                fonts = (
                    compact
                    + "{font-size:21px}"
                    + compact
                    + "[data-digits='3']{font-size:17px}"
                    + compact
                    + "[data-digits='4']{font-size:13px}"
                )
                self.send(
                    200, "text/css", (STATIC / "study.css").read_bytes() + (STYLE + fonts).encode()
                )
            elif address.path == "/arena.css":
                self.send(
                    200,
                    "text/css",
                    (STATIC / "arena.css").read_bytes()
                    + b".board{grid-template-rows:repeat(4,minmax(0,1fr))}",
                )
            elif address.path == "/performance":
                self.send(200, "image/png", (ROOT / "performance.png").read_bytes())
            elif address.path == "/api/catalog":
                self.json({"schema_version": 1, "models": list(results), "high": high})
            elif address.path == "/api/game":
                name = args["name"][0]
                slot = int(args["slot"][0])
                if name not in results or not 0 <= slot < 200:
                    self.json({"error": "Unknown record"}, 404)
                    return
                game = pair(EVALUATION / name, slot, 0)["game"]
                local = not name.startswith("legacy")
                label = (
                    f"局所 {name.split('-')[2].upper()} · {int(name.rsplit('-', 1)[1]):,}ゲーム"
                    if local
                    else f"第一世代 {int(name.rsplit('-', 1)[1]) + 1}"
                )
                self.json(
                    {
                        "schema_version": 1,
                        "id": f"{name}-{slot}",
                        "seed_role": "independent",
                        "seed": str(game["seed"]),
                        "generation": slot + 1,
                        "individual_id": name,
                        "label": label,
                        "architecture": "17局所 · 12→16共有 · 272→64→1 · 18,705パラメータ"
                        if local
                        else "第一世代評価器 · 高速2手Expectimax",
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
    parser.add_argument("--port", type=int, default=18781)
    with archive_server(parser.parse_args().port) as http:
        print(f"http://127.0.0.1:{http.server_port}", flush=True)
        http.serve_forever()
