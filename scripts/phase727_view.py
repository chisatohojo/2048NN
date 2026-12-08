"""Existing Evolution Arena components for same-block, same-seed factorial replay."""

import argparse
import re
from urllib.parse import parse_qs, urlsplit

from learning_2048.gen2.live_archive import pair
from learning_2048.gen2.replay import decode_game
from learning_2048.gen2.replay_server import STATIC, server
from scripts.phase713_view import STYLE
from scripts.phase720_config import read
from scripts.phase724_view import html as training_html
from scripts.phase727_guard import ROOT
from scripts.phase727_study import EVALUATION, conditions


def html():
    text = training_html().decode().replace("7.24", "7.27").replace("TRAINING ONLY", "INDEPENDENT")
    text = re.sub(
        r"<nav\b[^>]*>.*?</nav>",
        '<nav><a href="/">Independent evaluation</a> '
        '<a href="/performance-games">Performance by block</a></nav>',
        text,
        flags=re.S,
    )
    return text.encode()


def javascript():
    prefix = (
        (STATIC / "study.js")
        .read_text(encoding="utf-8")
        .partition("\nasync function independent() {")[0]
    )
    prefix = re.sub(
        r'  head.append\(node\("h3".*?\n',
        '  head.append(node("h3", game.label), status);\n',
        prefix,
    )
    prefix = prefix.replace(
        "article.append(head, board, metrics);",
        'article.append(head, node("p", game.detail, "card-meta"), board, metrics);',
    )
    prefix = prefix.replace("games.some(game =>", "games.some((game, index) =>")
    prefix = prefix.replace(
        "game.seed !== games[0].seed", "game.seed !== games[Math.floor(index / 4) * 4].seed"
    )
    return (
        prefix
        + """
async function factorial() {
  const data=await read('/api/catalog');
  const b=select('Lineage','study-block',[0,1,2].map(x=>[x,x]));
  const seed=select('Common seed','study-seed',data.seeds.map((s,i)=>[i,'#'+(i+1)]));
  const stage=select('Training games','study-stage',[500,1000,2000,3000].map(x=>[x,x]));
  const mode=select('Comparison','study-layout',[
    ['growth','Learning stages'],['legacy','Fixed legacy reference']]);
  const control=select('Legacy model','study-control',[0,1,2,3,4].map(x=>[x,x]));
  const count=select('Boards','study-count',[[1,1],[4,4],[8,8]]);
  const high=select('High tile: seek before arrival','study-high',[
    ['', 'Select archived arrival'],...data.high.map((r,i)=>[i,
      r.model_id+' #'+(r.slot+1)+' tile'+r.tile+' step'+r.step])]);
  const did=(lineage,n)=>data.models.find(m=>m.kind==='D'&&
    m.lineage===lineage&&m.training_games===n).id;
  const update=async()=>{
    const n=Number(count.value), line=Number(b.value), slot=Number(seed.value);
    const games=Number(stage.value), legacy=Number(control.value);
    let ids;
    if(mode.value==='growth') {
      ids=n===1?[did(line,games)]:[500,1000,2000,3000].map(g=>did(line,g));
      if(n===8) ids.push(...[500,1000,2000,3000].map(g=>did((line+1)%3,g)));
    } else {
      ids=n===1?['legacy-'+legacy]:[did(line,games),...Array.from({length:3},(_,i)=>'legacy-'+((legacy+i)%5))];
      if(n===8) ids=[0,1,2].map(k=>did(k,games)).concat([0,1,2,3,4].map(k=>'legacy-'+k));
    }
    element('study-note').textContent='Independent; fixed2-step; epsilon0; seed '+data.seeds[slot];
    await mount(ids.map(id=>'/api/game?name='+encodeURIComponent(id)+'&slot='+slot),'independent');
    boardContainer.dataset.mode=String(n);
  };
  element('study-heading').textContent='Frozen learning stages and fixed first-generation models';
  b.onchange=seed.onchange=stage.onchange=mode.onchange=control.onchange=count.onchange=update;
  high.onchange=async()=>{
    if(high.value==='') return;
    const r=data.high[Number(high.value)], m=data.models.find(m=>m.id===r.model_id);
    seed.value=String(r.slot); count.value='4';
    if(m.kind==='D') {
      mode.value='growth';b.value=String(m.lineage);stage.value=String(m.training_games);
    }
    else {mode.value='legacy';control.value=r.model_id.split('-')[1];}
    await update();pause();seek(r.step-1);
  };
  await update();
}
element('study-replay').hidden=false;
element('study-play').onclick=play;
const jumps={first:()=>0,back:()=>step-1,next:()=>step+1,last:endStep};
for(const [id,position] of Object.entries(jumps)) {
  element('study-'+id).onclick=()=>{pause();seek(position());};
}
element('study-seek').oninput=e=>{pause();seek(Number(e.target.value));};
element('study-speed').onchange=()=>{if(timer!==null){pause();play();}};
factorial().catch(fail);
"""
    ).encode()


def archive_server(port):
    h = read("artifacts/phase726/phase727-handoff.json")
    high = read(ROOT / "high-tiles.json")["records"]
    models = {m["id"]: m for m in conditions(h)}
    http = server(None, port)

    class Handler(http.RequestHandlerClass):
        def do_GET(self):
            if self.headers.get_all("Host") not in (
                [f"127.0.0.1:{self.server.server_port}"],
                [f"localhost:{self.server.server_port}"],
            ):
                self.json({"error": "Invalid Host"}, 403)
                return
            address = urlsplit(self.path)
            args = parse_qs(address.query)
            try:
                match address.path:
                    case "/" | "/independent":
                        self.send(200, "text/html; charset=utf-8", html())
                    case "/study.js":
                        self.send(200, "text/javascript; charset=utf-8", javascript())
                    case "/study.css":
                        self.send(
                            200, "text/css", (STATIC / "study.css").read_bytes() + STYLE.encode()
                        )
                    case "/arena.css":
                        self.send(
                            200,
                            "text/css",
                            (STATIC / "arena.css").read_bytes()
                            + b".board{grid-template-rows:repeat(4,minmax(0,1fr))}",
                        )
                    case "/performance-games" | "/performance-cpu":
                        self.send(
                            200, "image/png", (ROOT / (address.path[1:] + ".png")).read_bytes()
                        )
                    case "/api/catalog":
                        self.json(
                            {
                                "schema_version": 1,
                                "seeds": [str(s) for s in h["evaluation_seeds"]],
                                "high": high,
                                "models": list(models.values()),
                            }
                        )
                    case "/api/game":
                        name, slot = args["name"][0], int(args["slot"][0])
                        assert name in models and 0 <= slot < 200
                        row = pair(EVALUATION / name, slot, 0)
                        g = row["game"]
                        m = models[name]
                        label = (
                            f"D{m['lineage']} / {m['training_games']}" if m["kind"] == "D" else name
                        )
                        detail = (
                            "N-Tuple / online TD"
                            if m["kind"] == "D"
                            else "First generation / fixed reference"
                        )
                        self.json(
                            {
                                "schema_version": 1,
                                "id": f"{name}-{slot}",
                                "label": label,
                                "detail": detail,
                                "seed_role": "independent",
                                "seed": str(g["seed"]),
                                "generation": slot + 1,
                                "individual_id": name,
                                "end_reason": g["end_reason"],
                                "frames": decode_game(g, 12000),
                            }
                        )
                    case _:
                        super().do_GET()
            except (KeyError, ValueError, IndexError, AssertionError, OSError, RuntimeError) as exc:
                self.json({"error": str(exc)}, 422)

    http.RequestHandlerClass = Handler
    return http


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18787)
    args = parser.parse_args()
    with archive_server(args.port) as http:
        print(f"EVOLUTION ARENA http://127.0.0.1:{http.server_port}", flush=True)
        http.serve_forever()
