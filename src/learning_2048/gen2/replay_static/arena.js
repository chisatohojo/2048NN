"use strict";

const $ = id => document.getElementById(id);
const number = (value, digits = 0) => value == null ? "未記録" :
  value.toLocaleString("ja-JP", {maximumFractionDigits: digits});
const lineage = {initial:"初期個体",elite:"エリート",mutation:"突然変異",immigrant:"新規初期化"};
const endLabel = {natural_game_over:"自然終了",step_cap:"手数上限"};
const node = (tag, text, cls) => {
  const el = document.createElement(tag);
  if (text != null) el.textContent = text;
  if (cls) el.className = cls;
  return el;
};
const option = (value, text) => new Option(text, value);
const liveArchive = new URLSearchParams(location.search).get("source") === "live";
let partialCatalog = false;
let selectionRevision = 0;

// Replace this source with a subscribed frame provider when a live service exists.
const replaySource = {
  async get(path) {
    const response = await fetch(path + (liveArchive ? "?source=live" : ""));
    const data = await response.json();
    if (!response.ok) throw new Error(data.error);
    if (data.schema_version !== 1) throw new Error("未対応のリプレイ形式");
    return data;
  },
  catalog() { return this.get("/api/catalog"); },
  game(id) { return this.get("/api/game/" + encodeURIComponent(id)); }
};

let generations, cards = [], step = 0, limit = 0, timer = null, revision = 0;
let zoom = null, inspected = null;
const current = () => generations[Number($("generation").value)];
const seedIndex = () => Number($("seed").value);

function pause() {
  clearInterval(timer);
  timer = null;
  $("play").textContent = "再生";
}
function seek(target) {
  step = Math.max(0, Math.min(limit, Number(target)));
  for (const card of cards) {
    const final = card.data.frames.length - 1;
    const at = Math.min(step, final);
    const frame = card.data.frames[at];
    card.el.dataset.step = at;
    card.el.classList.toggle("finished", at === final);
    card.state.textContent = at === final ? endLabel[card.data.end_reason] : timer ? "再生中" : "待機";
    card.meta.textContent = `得点 ${number(frame.score)}　最大 ${frame.max_tile}　${at} / ${final} 手`;
    renderArenaTiles(card.tiles, frame.board);
  }
  $("seek").max = limit;
  $("seek").value = step;
  $("position").textContent = `${step} / ${limit} 手`;
  $("screen-status").textContent = "REPLAY · " +
    (!cards.length ? "読み込み中" : step === limit ? "終了" : timer ? "再生中" : "一時停止");
}
function manual(at) {
  pause();
  seek(at);
}
function play() {
  if (timer) { manual(step); return; }
  if (!limit) return;
  if (step === limit) seek(0);
  timer = setInterval(() => {
    if (step + 1 >= limit) manual(limit);
    else seek(step + 1);
  }, 240 / Number($("speed").value));
  $("play").textContent = "一時停止";
  seek(step);
}
function fail(error) {
  pause();
  $("error").hidden = false;
  $("error").textContent = error.message;
  $("screen-status").textContent = "REPLAY · エラー";
}
function summary(gen) {
  const r = gen.report;
  const entries = [["世代", gen.generation],["総個体", gen.individuals.length],
    ["平均得点", r.mean_score],["最高得点", r.best_score],["歴代最高", r.historical_best],
    ["最大タイル", r.max_tile]];
  $("summary").replaceChildren(...entries.map(([name,value]) => {
    const el = node("div", null, "metric");
    el.append(node("span",name), node("strong",number(value, name === "平均得点" ? 2 : 0)));
    return el;
  }));
}
function inspect(info) {
  inspected = info;
  const stats = info.stats;
  const entries = [["世代", info.generation],["系統",lineage[info.operation] ?? "未記録"],
    ["親",info.parent_id ?? "なし"],["評価ゲーム",stats.game_count],["適応度",number(stats.fitness,4)],
    ["平均得点",number(stats.mean_score,2)],["最高得点",number(stats.best_score)],
    ["最大タイル",number(stats.max_tile)]];
  const list = node("dl");
  entries.forEach(([name,value]) => list.append(node("dt",name),node("dd",value)));
  $("individual-info").replaceChildren(node("h2",info.id),list,node("p","SHA-256","kicker"),
    node("p",info.sha256,"hash"));
  $("game-list").replaceChildren(...info.games.map((game,i) => {
    const button = node("button", `#${i+1} · ${number(game.score)} 点 · ${game.step_count} 手`);
    button.title = game.seed;
    if (cards.some(card => card.data.id === game.id)) button.className = "active";
    button.onclick = async () => {
      $("compare").value = "";
      if (info.generation !== current().generation) await selectGeneration(info.generation, false);
      $("individual").value = info.id;
      $("ranking").value = "fixed";
      $("seed").value = i;
      refresh();
    };
    return button;
  }));
}
function recordGame(gen) {
  const id = gen.report.representative_game_id;
  const info = gen.individuals.find(p => p.games.some(game => game.id === id));
  return {info, game: info.games.find(game => game.id === id)};
}
async function selection() {
  const gen = current(), compare = $("compare").value, index = seedIndex();
  if (compare !== "") {
    const selected = generations[Number(compare)];
    const comparison = selected.individuals ? selected :
      (await replaySource.get("/api/generation/" + compare)).generation;
    return [recordGame(gen), recordGame(comparison)];
  }
  const mode = $("ranking").value;
  if (mode === "record") return [recordGame(gen)];
  let people = [...gen.individuals];
  if (mode === "fixed") people = people.filter(p => p.id === $("individual").value);
  else people.sort((a,b) => {
    const rank = mode === "id" ? 0 : mode === "seed" ? b.games[index].score-a.games[index].score :
      b.stats[mode]-a.stats[mode];
    return rank || a.id.localeCompare(b.id);
  });
  return people.slice(0, Number($("count").value)).map(info => ({info, game:info.games[index]}));
}
function createCard(info, data) {
  const el = node("article", null, "card");
  el.dataset.game = data.id;
  el.dataset.individual = info.id;
  const head = node("div", null, "card-head");
  const state = node("span", null, "state");
  head.append(node("h3",info.id),state);
  const button = node("button",null,"board-button");
  button.setAttribute("aria-label",info.id+" を拡大");
  const board = node("div",null,"board");
  const tiles = Array.from({length:16}, () => node("span",null,"tile"));
  board.append(...tiles);
  button.append(board);
  const meta = node("div",null,"card-meta");
  const parent = info.parent_id ? " · 親 " + info.parent_id : "";
  el.append(head,button,meta,node("p",`第${info.generation}世代 · ${lineage[info.operation]}${parent}`,"lineage"));
  const card = {el,tiles,state,meta,data,info};
  button.onclick = () => {
    inspect(info);
    if (zoom || cards.length <= 1) return;
    zoom = {cards, step, mode:$("boards").dataset.mode};
    mount([card], "1", step);
    $("unzoom").hidden = false;
  };
  return card;
}
function mount(next, mode, at) {
  pause();
  cards = next;
  limit = Math.max(0,...cards.map(card => card.data.frames.length - 1));
  $("boards").dataset.mode = mode;
  $("boards").replaceChildren(...cards.map(card => card.el));
  seek(at);
}
async function refresh() {
  if (!generations) return;
  const token = ++revision;
  zoom = null;
  $("unzoom").hidden = true;
  $("error").hidden = true;
  mount([], "8", 0);
  try {
    const picked = await selection();
    if (token !== revision) return;
    const compare = $("compare").value !== "";
    const recorded = $("ranking").value === "record";
    $("seed-note").textContent = compare ?
      "各世代の最高得点ゲームを観賞用に並べます。評価seedが異なるため、統計的な性能比較には使えません。" :
      recorded ? "世代最高得点ゲーム · seed " + picked[0].game.seed :
      "この世代の共通seed · " + current().seeds[seedIndex()] + " ／ 世代が変わるとseedも変わります。";
    const loaded = await Promise.all(picked.map(async ({info,game}) =>
      createCard(info,await replaySource.game(game.id))));
    if (token !== revision) return;
    mount(loaded,compare ? "compare" : String(loaded.length),0);
    const selected = current().individuals.find(p => p.id === $("individual").value);
    inspect(compare || recorded ? loaded[0].info : selected ?? loaded[0].info);
    graphs();
  } catch (error) { if (token === revision) fail(error); }
}
async function selectGeneration(number, load = true) {
  const token = ++selectionRevision;
  $("generation").value = number;
  if (partialCatalog) {
    pause();
    ++revision;
    const target = generations[number];
    if (!target.individuals) {
      try {
        const incoming = await replaySource.get("/api/generation/" + number);
        if (selectionRevision !== token) return;
        for (const item of generations) delete item.individuals;
        target.individuals = incoming.generation.individuals;
      } catch (error) { if (selectionRevision === token) fail(error); return; }
    }
  }
  const gen = current();
  $("individual").replaceChildren(...gen.individuals.map(p => option(p.id,p.id)));
  $("seed").replaceChildren(...gen.seeds.map((seed,i) => option(i,`#${i+1} · ${seed}`)));
  if ($("compare").value === String(number)) $("compare").value = "";
  summary(gen);
  if (load) refresh();
}
function barChart(title, values, labels, onClick, active) {
  const box = node("article",null,"chart");
  const bars = node("div",null,"bars");
  const max = Math.max(1,...values.filter(value => value != null));
  values.forEach((value,i) => {
    const text = labels[i];
    const button = node("button",null,i === active ? "active" : "");
    button.title = `${text} · ${number(value,4)}`;
    button.setAttribute("aria-label", title+" "+button.title);
    const bar = node("span",null,"bar");
    bar.style.height = value == null ? "0px" : `${Math.max(3,80*value/max)}px`;
    button.append(bar,node("span",text));
    button.onclick = () => onClick(i);
    bars.append(button);
  });
  box.append(node("h3",title),bars);
  return box;
}
function graphs() {
  const fields = [["平均得点","mean_score"],["最高得点","best_score"],
    ["平均適応度","mean_fitness"],["最大タイル","max_tile"]];
  $("charts").replaceChildren(...fields.map(([title,key]) =>
    barChart(title,generations.map(gen => gen.report[key]),generations.map(g => String(g.generation)),
      selectGeneration,current().generation)));
  const people = current().individuals;
  const plot = node("article", null, "chart");
  const scores = people.flatMap(p => p.games.map(game => game.score));
  const maxScore = Math.max(1, ...scores);
  const columns = node("div", null, "bars score-columns");
  for (const person of people) {
    const column = node("button", null, person.id === inspected?.id ? "active" : "");
    column.title = person.id + " · " + person.games.map(game => number(game.score)).join(" / ");
    column.setAttribute("aria-label", column.title);
    const dots = node("span",null,"dots");
    person.games.forEach((game,i) => {
      const dot = node("span",null,"dot");
      dot.style.bottom = 88 * game.score / maxScore + "px";
      dot.style.left = (14 + 24*i) + "%";
      dot.classList.toggle("seed-active",i === seedIndex());
      dots.append(dot);
    });
    column.append(dots,node("span",person.id.split("-i")[1]));
    column.onclick = () => {
      $("individual").value = person.id;
      $("compare").value = "";
      $("ranking").value = "fixed";
      refresh();
    };
    columns.append(column);
  }
  plot.append(node("h3","個体別得点分布 · 全評価ゲーム"),
    node("p","1点 = 1ゲーム · 緑 = 選択seed · 上端 " + number(maxScore) + " 点","seed-note"),columns);
  $("distribution").replaceChildren(plot);
}
$("unzoom").onclick = () => {
  const previous = zoom;
  zoom = null;
  $("unzoom").hidden = true;
  mount(previous.cards,previous.mode,previous.step);
};
$("play").onclick = play;
$("restart").onclick = () => { manual(0); play(); };
$("first").onclick = () => manual(0);
$("last").onclick = () => manual(limit);
$("back").onclick = () => manual(step-1);
$("forward").onclick = () => manual(step+1);
$("seek").oninput = e => manual(e.target.value);
$("speed").onchange = () => { if (timer) { pause(); play(); } };
$("generation").onchange = e => selectGeneration(Number(e.target.value));
for (const id of ["compare","ranking","seed","count"]) $(id).onchange = refresh;
$("individual").onchange = () => { $("ranking").value = "fixed"; $("compare").value = ""; refresh(); };

replaySource.catalog().then(data => {
  generations = data.generations;
  partialCatalog = Boolean(data.partial);
  if (!generations.length) {
    $("screen-status").textContent = "REPLAY · 確定世代なし";
    return;
  }
  const items = generations.map(g => option(g.generation,`第 ${g.generation} 世代`));
  $("generation").append(...items);
  $("compare").append(...items.map(item => item.cloneNode(true)));
  selectGeneration(0);
}).catch(fail);
