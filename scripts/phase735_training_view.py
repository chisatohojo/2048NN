"""Small training-only adapter over the existing Evolution Arena replay components."""
# ruff: noqa: E501 -- fixed browser labels.

import argparse
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from learning_2048.gen2.live_archive import pair
from learning_2048.gen2.replay_server import STATIC, server
from scripts.phase713_view import STYLE
from scripts.phase720_config import read
from scripts.phase733_archive import decode_archived as decode_game
from scripts.phase735_guard import ROOT


def html():
    template = (STATIC / "study.html").read_text(encoding="utf-8")
    start = template.index('  <section id="overview"')
    end = template.index('  <section id="study-replay"')
    template = template[:start] + template[end:]
    return (
        template.replace("Phase 7.5", "Phase 7.35")
        .replace("PHASE 7.5", "PHASE 7.35")
        .replace("REPLAY · 100世代", "REPLAY · TRAINING ONLY")
        .replace('href="/replay?source=live"', 'href="/training"')
        .replace('<a href="/independent">独立評価</a>', "")
        .replace(
            "</nav>",
            '<a href="/growth-games">ゲーム数別曲線</a></nav>',
        )
    ).encode()


def javascript():
    prefix = (
        (STATIC / "study.js")
        .read_text(encoding="utf-8")
        .partition("\nasync function independent() {")[0]
    )
    prefix = prefix.replace("第${game.generation}世代", "学習 #${game.generation}")
    prefix = prefix.replace(
        "let cards =",
        'terminalLabels.transition_budget = "Transition budget; partial episode";\nlet cards =',
    )
    prefix = prefix.replace(
        "return {article, game, tiles, status, metrics};",
        'head.querySelector("h3").textContent = game.label; return {article, game, tiles, status, metrics};',
    )
    prefix = prefix.replace("games.some(game =>", "games.some((game,index) =>").replace(
        "game.seed !== games[0].seed", "game.seed !== games[Math.floor(index/4)*4].seed"
    )
    return (
        prefix
        + """
async function training() {
  const data = await read('/api/training/catalog');
  const lineage = select('系統', 'study-lineage', data.lineages.map(p => [p.name, p.label]));
  const mode = select('記録', 'study-mode', [
    ['all','全学習ゲーム'], ['early','初期'], ['middle','中期'], ['late','後期'],
    ['best','最高得点'], ['high','高タイル到達']
  ]);
  const count = select('表示面数', 'study-count', [[1,'1面'], [4,'4面'], [8,'8面']]);
  const game = select('保存済みゲーム', 'study-game', []);
  if (location.pathname === '/records') mode.value = 'best';
  element('study-heading').textContent = 'Normal-start training: A one-step max TD / B five-step real-reward TD';
  element('study-note').textContent =
    'Training epsilon0.1 / matched300000 real transitions. Paired panels share episode ordinal and seed; scores are not independent performance.';
  const selected = () => data.lineages.find(p => p.name === lineage.value);
  const update = async () => {
    const row = selected();
    const first = Number(game.value);
    const n = Number(count.value);
    const b=Number(row.name.slice(-1));
    const names = n===1 ? [row.name] : [0,0,0,0,...(n===8?[1,1,1,1]:[])].map((delta,i)=>'phase735-'+(i%2===0?'A':'B')+'-'+((b+delta)%3));
    const slots = names.map(name=>{const k=name.slice(-1);const a=data.lineages.find(x=>x.name==='phase735-A-'+k);const c=data.lineages.find(x=>x.name==='phase735-B-'+k);return n===1 ? first%row.games : first%Math.min(a.games,c.games);});
    const requests = slots.map((slot,index) => '/api/training/game?name=' +
      encodeURIComponent(names[index]) + '&slot=' + slot);
    await mount(requests, 'archive');
    boardContainer.dataset.mode = String(n);
  };
  const choose = async () => {
    const row = selected();
    let slots = Array.from({length:row.games}, (_,i) => i);
    if (mode.value === 'early') slots = slots.slice(0,100);
    if (mode.value === 'middle') slots = slots.slice(Math.max(0,Math.floor(row.games/2)-50),Math.floor(row.games/2)+50);
    if (mode.value === 'late') slots = slots.slice(Math.max(0,row.games-100));
    if (mode.value === 'best') slots = [row.best];
    if (mode.value === 'high') slots = row.high.length ? row.high : [row.best];
    game.replaceChildren(...slots.map(i => new Option('#'+(i+1),i)));
    await update();
  };
  lineage.onchange = mode.onchange = choose;
  count.onchange = game.onchange = update;
  const jump=document.createElement('button'); jump.textContent='Seek before next high-tile arrival'; jump.id='high-jump'; element('study-choice').append(jump); jump.onclick=()=>{pause();const frames=cards[0]?.game?.frames||[]; const initial=frames[0]?.max_tile||2;const index=frames.findIndex(f=>f.max_tile>=Math.max(2048,initial*2));seek(Math.max(0,index-1));};
  await choose();
}
element('study-replay').hidden = false;
element('study-play').onclick = play;
const jumps = {first:()=>0, back:()=>step-1, next:()=>step+1, last:endStep};
for (const [id,position] of Object.entries(jumps)) {
  element('study-'+id).onclick = () => {pause();seek(position());};
}
element('study-seek').oninput = e => {pause();seek(Number(e.target.value));};
element('study-speed').onchange = () => {if (timer !== null) {pause();play();}};
training().catch(fail);
"""
    ).encode()


def archive_server(plan, port):
    data = read(ROOT / "training-results.json")
    fits = {
        row["name"]: {
            **data["training"].get(row["name"], {"best": 0, "high": [], "games": row["games"]}),
            **row,
        }
        for row in read(ROOT / "catalog.json")["entries"]
    }
    http = server(None, port)
    content, logic = html(), javascript()

    class Handler(http.RequestHandlerClass):
        def do_GET(self):
            local = http.server_port
            if self.headers.get_all("Host") not in ([f"127.0.0.1:{local}"], [f"localhost:{local}"]):
                self.json({"error": "Invalid Host"}, 403)
                return
            address = urlsplit(self.path)
            args = parse_qs(address.query)
            try:
                match address.path:
                    case "/" | "/training" | "/records":
                        self.send(200, "text/html; charset=utf-8", content)
                    case "/study.js":
                        self.send(200, "text/javascript; charset=utf-8", logic)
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
                    case "/growth-games":
                        self.send(200, "image/png", (ROOT / "training-curves.png").read_bytes())
                    case "/api/training/catalog":
                        self.json(
                            {
                                "schema_version": 1,
                                "lineages": [
                                    {
                                        "name": name,
                                        "label": row["label"],
                                        "games": row["games"],
                                        "best": row["best"],
                                        "high": row["high"],
                                    }
                                    for name, row in fits.items()
                                ],
                            }
                        )
                    case "/api/training/game":
                        name, slot = args["name"][0], int(args["slot"][0])
                        if name not in fits or not 0 <= slot < fits[name]["games"]:
                            raise KeyError("Invalid archived training game")
                        source = pair(Path(fits[name]["path"]), slot, 0)
                        game = source["game"]
                        self.json(
                            {
                                "schema_version": 1,
                                "id": f"{name}-train-{slot}",
                                "seed_role": "archive",
                                "record_role": source.get("role", "acquisition"),
                                "seed": str(game["seed"]),
                                "label": f"{name} #{slot + 1}; {source.get('role', 'acquisition')}; partial={game['end_reason'] == 'transition_budget'}",
                                "generation": slot + 1,
                                "individual_id": "L" + name[-1],
                                "end_reason": game["end_reason"],
                                "frames": decode_game(game, plan["step_cap"]),
                            }
                        )
                    case _:
                        super().do_GET()
            except (KeyError, ValueError, IndexError, OSError, RuntimeError) as exc:
                self.json({"error": str(exc)}, 422)

    http.RequestHandlerClass = Handler
    return http


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18796)
    args = parser.parse_args()
    plan = read("artifacts/phase723/plan.json")
    with archive_server(plan, args.port) as http:
        print(f"EVOLUTION ARENA: http://127.0.0.1:{http.server_port}", flush=True)
        http.serve_forever()


if __name__ == "__main__":
    main()
