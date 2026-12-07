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
from scripts.phase725_guard import ROOT
from scripts.phase725_study import EVALUATION


def html():
    text = training_html().decode().replace("7.24", "7.25").replace("TRAINING ONLY", "INDEPENDENT")
    text = re.sub(
        r"<nav\b[^>]*>.*?</nav>",
        '<nav><a href="/">Independent evaluation</a> '
        '<a href="/performance">Performance by block</a></nav>',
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
  const data = await read('/api/catalog');
  const block = select('Independent block', 'study-block', [0,1,2].map(b=>[b,b]));
  const seed = select('Common evaluation seed', 'study-seed', data.seeds.map((s,i)=>[i,'#'+(i+1)]));
  const cell = select('Single condition', 'study-cell', [...'ABCD'].map(c=>[c,c]));
  const count = select('Boards', 'study-count', [[1,1],[4,4],[8,8]]);
  const high = select('High tile: seek just before arrival', 'study-high', [
    ['', 'Select archived arrival'], ...data.high.map((r,i)=>[i,
      r.model_id+' #'+(r.slot+1)+' tile'+r.tile+' step'+r.step])]);
  element('study-heading').textContent = 'Frozen500-game models: independent evaluation';
  const update = async () => {
    const n=Number(count.value), b=Number(block.value), slot=Number(seed.value);
    const names = n===1 ? [cell.value] : [...'ABCD'];
    let requests=names.map(c=>'/api/game?name='+c+'-'+b+'&slot='+slot);
    if(n===8) requests.push(...names.map(c=>'/api/game?name='+c+'-'+b+'&slot='+((slot+1)%200)));
    element('study-note').textContent='Block '+b+
      '; 500 training games; epsilon0; fixed2-step; seed '+data.seeds[slot];
    if(n===8) element('study-note').textContent+='; second row seed '+data.seeds[(slot+1)%200];
    await mount(requests,'independent');
    boardContainer.dataset.mode=String(n);
  };
  block.onchange=seed.onchange=cell.onchange=count.onchange=update;
  high.onchange=async()=>{
    if(high.value==='') return;
    const r=data.high[Number(high.value)];
    block.value=String(r.block); seed.value=String(r.slot); cell.value=r.model_id[0];
    count.value='4'; await update(); pause(); seek(r.step-1);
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
    h = read("artifacts/phase724/phase725-handoff.json")
    high = read(ROOT / "high-tiles.json")["records"]
    models = {m["id"]: m for m in h["models"]}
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
                    case "/performance":
                        self.send(200, "image/png", (ROOT / "performance.png").read_bytes())
                    case "/api/catalog":
                        self.json(
                            {
                                "schema_version": 1,
                                "seeds": [str(s) for s in h["evaluation_seeds"]],
                                "high": high,
                            }
                        )
                    case "/api/game":
                        name, slot = args["name"][0], int(args["slot"][0])
                        assert name in models and 0 <= slot < 200
                        row = pair(EVALUATION / name, slot, 0)
                        g = row["game"]
                        detail = (
                            ("Local NN" if name[0] in "AB" else "N-Tuple")
                            + " / "
                            + ("Replay" if name[0] in "AC" else "Online TD")
                        )
                        self.json(
                            {
                                "schema_version": 1,
                                "id": f"{name}-{slot}",
                                "label": name + " / block" + name[-1] + " / #" + str(slot + 1),
                                "detail": detail + " / trained500",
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
    parser.add_argument("--port", type=int, default=18785)
    args = parser.parse_args()
    with archive_server(args.port) as http:
        print(f"EVOLUTION ARENA http://127.0.0.1:{http.server_port}", flush=True)
        http.serve_forever()
