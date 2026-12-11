"""Existing Evolution Arena components for same-block, same-seed factorial replay."""

import argparse

# ruff: noqa: E501 -- fixed browser selectors.
import re
from urllib.parse import parse_qs, urlsplit

from learning_2048.gen2.live_archive import pair
from learning_2048.gen2.replay import decode_game
from learning_2048.gen2.replay_server import STATIC, server
from scripts.phase713_view import STYLE
from scripts.phase720_config import read
from scripts.phase724_view import html as training_html
from scripts.phase735_evaluate import EVALUATION, conditions
from scripts.phase735_guard import ROOT


def html():
    text = training_html().decode().replace("7.24", "7.35").replace("TRAINING ONLY", "INDEPENDENT")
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
  const role=select('Stage','study-role',[0,1,2,0].map(n=>[n,n]));
  const count=select('Boards','study-count',[[1,1],[4,4],[8,8]]);
  const high=select('High tile: seek before arrival','study-high',[
    ['', 'Select archived arrival'],...data.high.map((r,i)=>[i,
      r.model_id+' #'+(r.slot+1)+' tile'+r.tile+' step'+r.step])]);
  const did=(lineage,n)=>data.models.find(m=>m.lineage===lineage&&m.stage_code===Number(n)).id;
  const update=async()=>{
    const n=Number(count.value),line=Number(b.value),slot=Number(seed.value);
    let ids=n===1?[did(line,role.value)]:[0,1,2,0].map(n=>did(line,n));
    if(n===8) ids=[0,1,2,0].map(n=>did(line,n)).concat([0,1,2,0].map(n=>did((line+1)%3,n)));
    element('study-note').textContent='Independent; fixed2-step; epsilon0; seed '+data.seeds[slot];
    await mount(ids.map(id=>'/api/game?name='+encodeURIComponent(id)+'&slot='+slot),'independent');
    boardContainer.dataset.mode=String(n);
  };
  element('study-heading').textContent='Parent / 1-step max TD A / 5-step real-reward TD B / Parent: same lineage and common seed; stage codes 0=P,1=A,2=B';
  b.onchange=seed.onchange=role.onchange=count.onchange=update;
  high.onchange=async()=>{
    if(high.value==='') return;
    const r=data.high[Number(high.value)], m=data.models.find(m=>m.id===r.model_id);
    seed.value=String(r.slot); count.value='4';
    b.value=String(m.lineage);role.value=String(m.stage_code);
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
    h = read("artifacts/phase735/evaluation-plan.json")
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
                    case "/performance-games":
                        self.send(200, "image/png", (ROOT / "performance.png").read_bytes())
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
                            f"{m['arm']}{m['lineage']} / {m['stage_code']}"
                            if m["kind"] == "D"
                            else name
                        )
                        detail = (
                            "N-Tuple / fixed2-step independent evaluation; learning target "
                            + m["arm"]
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
    parser.add_argument("--port", type=int, default=18795)
    args = parser.parse_args()
    with archive_server(args.port) as http:
        print(f"EVOLUTION ARENA http://127.0.0.1:{http.server_port}", flush=True)
        http.serve_forever()
