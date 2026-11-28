"use strict";

const element = id => document.getElementById(id);
const error = element("study-error");
const boardContainer = element("study-boards");
const locale = value => value.toLocaleString("ja-JP");
const terminalLabels = {natural_game_over: "自然終了", step_cap: "操作上限"};
let cards = [], step = 0, timer = null, revision = 0;

async function read(path) {
  const response = await fetch(path);
  const result = await response.json();
  if (!response.ok || result.schema_version !== 1) {
    throw new Error(result.error ?? "未対応のリプレイ形式です。");
  }
  return result;
}

function node(tag, value, className) {
  const el = document.createElement(tag);
  if (value !== undefined) el.textContent = value;
  if (className) el.className = className;
  return el;
}

function select(label, id, options) {
  const wrapper = node("label", label);
  const control = node("select");
  control.id = id;
  for (const [value, label] of options) control.add(new Option(label, value));
  wrapper.append(control);
  element("study-choice").append(wrapper);
  return control;
}

function card(game) {
  const article = node("article", undefined, "card");
  article.dataset.gameId = game.id;
  const head = node("div", undefined, "card-head");
  const status = node("span", undefined, "state");
  head.append(node("h3", `第${game.generation}世代 · ${game.individual_id}`), status);
  const board = node("div", undefined, "board");
  board.setAttribute("aria-label", "2048盤面");
  const tiles = game.frames[0].board.map(() => node("div", undefined, "tile"));
  board.append(...tiles);
  const metrics = node("p", undefined, "card-meta");
  article.append(head, board, metrics);
  if (game.sha256) article.append(node("p", `SHA-256 ${game.sha256}`, "hash"));
  return {article, game, tiles, status, metrics};
}

function endStep() {
  return Math.max(0, ...cards.map(item => item.game.frames.length - 1));
}

function pause() {
  clearInterval(timer);
  timer = null;
  element("study-play").textContent = "再生";
}

function seek(position) {
  const limit = endStep();
  step = Math.max(0, Math.min(position, limit));
  for (const item of cards) {
    const count = Math.min(step, item.game.frames.length - 1);
    const frame = item.game.frames[count];
    const done = count === item.game.frames.length - 1;
    renderArenaTiles(item.tiles, frame.board);
    item.article.classList.toggle("finished", done);
    item.status.textContent = done ? terminalLabels[item.game.end_reason] : "リプレイ";
    item.metrics.textContent =
      `得点 ${locale(frame.score)}  ·  最大 ${locale(frame.max_tile)}  ·  ${count} 手`;
  }
  element("study-seek").max = limit;
  element("study-seek").value = step;
  element("study-position").textContent = `${step} / ${limit} 手`;
  if (step === limit) pause();
}

function play() {
  if (timer !== null) { pause(); return; }
  if (!cards.length) return;
  if (step === endStep()) seek(0);
  element("study-play").textContent = "一時停止";
  timer = setInterval(() => seek(step + 1), 180 / Number(element("study-speed").value));
}

function fail(problem) {
  error.textContent = problem.message;
  error.hidden = false;
}

async function mount(requests, role) {
  const token = ++revision;
  pause();
  error.hidden = true;
  element("study-replay").setAttribute("aria-busy", "true");
  try {
    const games = await Promise.all(requests.map(read));
    if (token !== revision) return;
    if (games.some(game => game.seed_role !== role || (role === "independent" &&
      game.seed !== games[0].seed))) throw new Error("リプレイのseedまたは用途が一致しません。");
    cards = games.map(card);
    boardContainer.dataset.mode = cards.length === 1 ? "1" : "compare";
    boardContainer.replaceChildren(...cards.map(item => item.article));
    seek(0);
  } catch (problem) {
    if (token !== revision) return;
    cards = [];
    boardContainer.replaceChildren();
    seek(0);
    fail(problem);
  } finally {
    if (token === revision) element("study-replay").setAttribute("aria-busy", "false");
  }
}

async function independent() {
  const catalog = await read("/api/independent/catalog");
  const candidates = catalog.champions.map(p => [p.generation, `第${p.generation}世代 · ${p.individual_id}`]);
  const left = select("左の個体", "study-left", candidates);
  const right = select("右の個体", "study-right", candidates);
  right.value = candidates[candidates.length - 1][0];
  const seed = select("共通seed", "study-seed", catalog.seeds.map((s, i) => [i, `#${i + 1} · ${s}`]));
  element("study-heading").textContent = "独立共通seedの比較";
  element("study-note").textContent =
    "左右は同じ初期seedの保存ゲームです。操作数をそろえて再生し、終了した盤面は最終状態を保持します。";
  const update = () => mount([left, right].map(side =>
    `/api/independent/game?generation=${side.value}&slot=${seed.value}`), "independent");
  for (const control of [left, right, seed]) control.onchange = update;
  await update();
}

async function records() {
  const data = await read("/api/study/records");
  const scores = [...data.score].reverse().map(r =>
    [r.id, `得点 ${locale(r.score)} · 第${r.generation}世代 · ${r.individual_id}`]);
  const tiles = [...data.tile].reverse().map(r =>
    [r.id, `タイル ${locale(r.tile_reached)} · 第${r.generation}世代 · ${r.individual_id} · ${r.step}手目`]);
  const choice = select("更新した記録", "study-record", [...scores, ...tiles]);
  element("study-heading").textContent = "学習ゲームの歴代記録";
  element("study-note").textContent = "世代ごとに異なる選抜用seedで記録したゲームです。";
  const update = () => mount([`/api/study/record?id=${choice.value}`], "selection");
  choice.onchange = update;
  await update();
}

if (location.pathname === "/") {
  element("overview").hidden = false;
} else {
  element("study-replay").hidden = false;
  element("study-play").onclick = play;
  const jumps = {first: () => 0, back: () => step - 1, next: () => step + 1, last: endStep};
  for (const [id, position] of Object.entries(jumps)) {
    element(`study-${id}`).onclick = () => { pause(); seek(position()); };
  }
  element("study-seek").oninput = e => { pause(); seek(Number(e.target.value)); };
  element("study-speed").onchange = () => { if (timer !== null) { pause(); play(); } };
  (location.pathname === "/independent" ? independent() : records()).catch(fail);
}
