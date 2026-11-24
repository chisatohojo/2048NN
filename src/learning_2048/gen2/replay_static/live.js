"use strict";

const $ = id => document.getElementById(id);
const labels = {initial:"初期個体",elite:"エリート",mutation:"突然変異",immigrant:"新規初期化"};
const node = (tag,text,cls) => {
  const el = document.createElement(tag);
  if (text != null) el.textContent = text;
  if (cls) el.className = cls;
  return el;
};
const number = (x,digits=0) => x == null ? "—" :
  x.toLocaleString("ja-JP",{maximumFractionDigits:digits});
let cursor = 0, token = "", latest = null, zoom = null, liveMode = true;
let pending = false, timer = null, rendered = new Map(), currentIds = "", transitionId = "";
let modeRevision = 0, localError = false, failures = 0, recoveries = 0, frames = 0;

function setError(message) {
  $("live-error").hidden = !message;
  $("live-error").textContent = message ?? "";
}
function updateHeader(packet) {
  const s = packet.state;
  $("run-name").textContent = packet.run_id;
  const limit = s.population_size;
  const values = [["世代",s.generation],["個体",limit],["評価済み",`${s.evaluated}/${limit}`],
    ["世代最高",number(s.generation_best)],["歴代最高",number(s.historical_best)],
    ["最大タイル",number(s.max_tile)],["学習時間",`${number(s.elapsed,1)}s`]];
  $("summary").replaceChildren(...values.map(([label,value])=>{
    const item=node("div",null,"metric");
    item.append(node("span",label),node("strong",value));
    return item;
  }));
  $("service-state").textContent = `${liveMode ? "LIVE" : "REPLAY"} · ${s.status}`;
  $("active-status").textContent = s.active ? `評価中 ${s.active.individual_id}` :
    s.status === "RUNNING" ? "ゲーム間・保存処理中" :
      s.finished ? "計画の全世代が確定しました" : "学習は待機中です";
  $("checkpoint-status").textContent = s.checkpoint + ` · 完了 ${s.completed_games} ゲーム`;
  $("start").disabled = s.status !== "STOPPED" || s.finished;
  $("pause").disabled = s.status !== "RUNNING" || packet.requested != null;
  $("resume").disabled = s.status !== "PAUSED";
  $("stop").disabled = !["RUNNING","PAUSED"].includes(s.status) || packet.requested === "STOPPED";
}
function lineup(s) {
  const mode=$("live-rank").value;
  const people=[...s.individuals];
  const first=mode === "active" ? s.active?.individual_id :
    mode === "record" ? s.record_individual : null;
  if (mode === "fixed") {
    return people.filter(p=>p.id===$("live-individual").value);
  }
  people.sort((a,b)=>{
    if (first) return Number(b.id===first)-Number(a.id===first) || a.id.localeCompare(b.id);
    if (mode==="top") return (b.stats?.fitness ?? -Infinity)-(a.stats?.fitness ?? -Infinity) ||
      a.id.localeCompare(b.id);
    return a.id.localeCompare(b.id);
  });
  const selected=zoom ? people.find(p=>p.id===zoom) : null;
  if (selected) return [selected];
  zoom=null;
  return people.slice(0, Number($("live-count").value));
}
function makeCard(p) {
  const el=node("article",null,"card"), head=node("div",null,"card-head");
  const status=node("span",null,"state"), meta=node("div",null,"card-meta");
  head.append(node("h3",p.id),status);
  const button=node("button",null,"board-button"), board=node("div",null,"board");
  button.setAttribute("aria-label",p.id+" を拡大");
  const tiles=Array.from({length:16},()=>node("span",null,"tile"));
  board.append(...tiles); button.append(board);
  button.onclick=()=>{zoom=p.id; draw(latest);};
  el.dataset.individual=p.id;
  el.append(head,button,meta,node("p",labels[p.operation]+(p.parent_id ? " · 親 "+p.parent_id : ""),"lineage"));
  return {el,status,meta,tiles};
}
function updateTransition(t, completed) {
  const key=t ? t.generation+":"+completed+":"+t.children.length : "";
  if (!t || key===transitionId) return;
  transitionId=key;
  const top=node("ul"), children=node("ul");
  for (const p of t.top) top.append(node("li",p.individual_id+` · 適応度 ${number(p.fitness,4)}`));
  for (const p of t.children) {
    children.append(node("li",p.id+" · "+labels[p.operation]+(p.parent_id ? " ← "+p.parent_id : "")));
  }
  $("transition").replaceChildren(
    node("h2",`第 ${t.generation} 世代の確定`),
    node("p",`平均 ${number(t.mean_score,2)}　最高 ${number(t.best_score)}`),
    node("h3","適応度上位"),top,
    node("h3",t.next_generation == null ? "全世代完了" : `第 ${t.next_generation} 世代の生成`),
    children
  );
}
function draw(packet) {
  if (!packet) return;
  updateHeader(packet);
  if (!liveMode) return;
  const s=packet.state;
  const ids=s.individuals.map(p=>p.id).join(",");
  if (ids!==currentIds) {
    currentIds=ids;
    $("live-individual").replaceChildren(...s.individuals.map(p=>new Option(p.id,p.id)));
    rendered=new Map();
  }
  const selected=lineup(s);
  const count=$("live-count").value;
  $("live-boards").dataset.mode=zoom || $("live-rank").value==="fixed" ? "1" : count;
  $("live-unzoom").hidden=!zoom;
  const elems=[];
  for (const p of selected) {
    if (!rendered.has(p.id)) rendered.set(p.id,makeCard(p));
    const card=rendered.get(p.id);
    const active=s.active?.individual_id===p.id;
    const frame=active ? s.active.frame : p.frame;
    card.el.classList.toggle("live-active",active);
    card.el.classList.toggle("waiting",!frame && !active);
    card.el.classList.toggle("finished",Boolean(p.stats) && !active);
    card.el.dataset.step=frame?.step ?? "";
    card.el.dataset.game=active ? s.active.game_id : frame?.game_id ?? "";
    card.status.textContent=active ? "評価中" : p.stats ? "評価完了" : frame ? "次ゲーム待機" : "待機中";
    card.meta.textContent=frame ? `得点 ${number(frame.score)}　最大 ${frame.max_tile}　${frame.step} 手` :
      "盤面待機";
    renderArenaTiles(card.tiles,frame?.board);
    elems.push(card.el);
  }
  const container=$("live-boards");
  if (elems.length!==container.children.length || elems.some((el,i)=>el!==container.children[i])) {
    container.replaceChildren(...elems);
  }
  updateTransition(s.transition,s.completed_generations);
  $("feed-status").textContent=`最新スナップショット #${packet.sequence}　表示専用間引き ${packet.metrics.evicted_frames} 件　再同期 ${recoveries} 回`;
  frames++;
}
function schedule(revision) {
  clearTimeout(timer);
  if (liveMode && revision===modeRevision) timer=setTimeout(poll,1000/Number($("refresh-rate").value));
}
async function poll() {
  if (!liveMode || pending) return;
  pending=true;
  const revision=modeRevision;
  try {
    const response=await fetch("/api/live?since="+cursor,{signal:AbortSignal.timeout(1800)});
    if (!response.ok) throw Error("接続できません");
    const packet=await response.json();
    if (!liveMode || revision!==modeRevision) return;
    if (packet.schema_version!==1 || !packet.state || !Number.isSafeInteger(packet.sequence)) {
      throw Error("未対応のライブ形式");
    }
    if (packet.resync || failures) recoveries++;
    if (packet.resync || packet.sequence>=cursor) {
      cursor=packet.sequence; token=packet.control_token; latest=packet;
      if (!localError || packet.state.error) setError(packet.state.error);
      draw(packet);
    }
    failures=0;
  } catch (error) {
    if (revision!==modeRevision) return;
    failures++;
    $("service-state").textContent="LIVE · 再接続中";
    setError(error.message);
  } finally {
    pending=false;
    schedule(modeRevision);
  }
}
async function control(action) {
  try {
    const response=await fetch("/api/control",{
      method:"POST",headers:{"Content-Type":"application/json","X-Evolution-Token":token},
      body:JSON.stringify({action})
    });
    const result=await response.json();
    if (!response.ok) throw Error(result.error);
    localError=false;
    setError(null);
    poll();
  } catch (error) { localError=true; setError(error.message); }
}
function switchMode(live) {
  modeRevision++;
  liveMode=live;
  $("live-mode").classList.toggle("primary",live);
  $("replay-mode").classList.toggle("primary",!live);
  $("live-panel").hidden=!live;
  $("replay-frame").hidden=live;
  $("replay-source").hidden=live;
  if (live) {
    $("replay-frame").removeAttribute("src");
    poll();
  } else {
    clearTimeout(timer);
    if (latest) updateHeader(latest);
    $("replay-frame").src="/replay?source="+$("replay-source").value;
  }
}
for (const action of ["start","pause","resume","stop"]) $(action).onclick=()=>control(action);
for (const id of ["live-count","live-rank","live-individual"]) $(id).onchange=()=>{
  if (id==="live-individual") $("live-rank").value="fixed";
  zoom=null; draw(latest);
};
$("live-unzoom").onclick=()=>{zoom=null; draw(latest);};
$("refresh-rate").onchange=()=>schedule(modeRevision);
$("live-mode").onclick=()=>switchMode(true);
$("replay-mode").onclick=()=>switchMode(false);
$("replay-source").onchange=()=>switchMode(false);
window.liveViewMetrics=()=>({frames,recoveries,cursor});
poll();
