"use strict";

const $ = id => document.getElementById(id);
const labels={initial:"初期個体",elite:"エリート",mutation:"突然変異",immigrant:"新規初期化"};
const node=(tag,text,cls)=>{
  const el=document.createElement(tag);
  if (text!=null) el.textContent=text;
  if (cls) el.className=cls;
  return el;
};
const fmt=(n,digits=0)=>Number(n).toLocaleString("ja-JP",{maximumFractionDigits:digits});
let token="",cursor=0,stream="",latest=null,boards={},zoom=null,liveMode=true,timer=null;
let pending=false,revision=0,failures=0,redraws=0,recoveries=0,received=0,lastRoster="",lastTransition="";
let cards=new Map(),lastError="";

function notice(message){
  $("live-error").hidden=!message;
  $("live-error").textContent=message || "";
}
function header(s,request){
  const entries=[["世代",s.generation],["個体",s.population_size],["同時進行",s.width],
    ["評価済み",s.evaluated+"/"+s.population_size],["世代最高",fmt(s.generation_best)],
    ["歴代最高",fmt(s.historical_best)],["最大タイル",s.max_tile],["経過",fmt(s.elapsed,1)+"s"]];
  $("summary").replaceChildren(...entries.map(([label,value])=>{
    const element=node("div",null,"metric");
    element.append(node("span",label),node("strong",value));
    return element;
  }));
  $("service-state").textContent=(liveMode?"LIVE":"REPLAY")+" · "+s.status;
  $("run-name").textContent=latest.run_id;
  $("active-status").textContent=s.speed ?
    `${s.active_games.length} / ${s.width} ゲーム · 観戦モード（意図的待機、各ゲーム最大 ${s.speed} 手/秒）` :
    `${s.active_games.length} / ${s.width} ゲーム · 高速学習`;
  $("checkpoint-status").textContent=`${s.checkpoint} · 確定 ${s.completed_games} ゲーム`;
  $("speed").value=String(s.speed);
  $("start").disabled=s.status!=="STOPPED"||s.finished;
  $("pause").disabled=s.status!=="RUNNING"||request!=null;
  $("resume").disabled=s.status!=="PAUSED";
  $("stop").disabled=!["RUNNING","PAUSED"].includes(s.status)||request==="STOPPED";
}
function makeCard(person){
  const el=node("article",null,"card"), head=node("div",null,"card-head");
  const status=node("span",null,"state"), meta=node("div",null,"card-meta");
  const marker=node("p",null,"sweep-game");
  head.append(node("h3",person.id),status);
  const button=node("button",null,"board-button"),board=node("div",null,"board");
  const tiles=Array.from({length:16},()=>node("span",null,"tile"));
  board.append(...tiles);button.append(board);
  button.setAttribute("aria-label",person.id+" を拡大");
  button.onclick=()=>{zoom=person.id;draw();};
  el.dataset.individual=person.id;
  el.append(head,button,meta,marker,node("p",
    labels[person.operation]+(person.parent_id?" · 親 "+person.parent_id:""),"lineage"));
  return {el,status,meta,marker,tiles};
}
function lineup(s,active){
  const people=[...s.individuals];
  const mode=$("live-rank").value, selected=zoom||(mode==="fixed"?$("live-individual").value:null);
  if (selected && people.find(p=>p.id===selected)) return people.filter(p=>p.id===selected);
  if (zoom) zoom=null;
  people.sort((a,b)=>{
    if (mode==="active") return Number(active.has(b.id))-Number(active.has(a.id))||a.id.localeCompare(b.id);
    if (mode==="top") return (b.stats?.fitness??-Infinity)-(a.stats?.fitness??-Infinity)||a.id.localeCompare(b.id);
    if (mode==="record") return Number(b.id===s.record_individual)-Number(a.id===s.record_individual)||a.id.localeCompare(b.id);
    return a.id.localeCompare(b.id);
  });
  return people.slice(0,Number($("live-count").value));
}
function transition(t){
  if (!t) return;
  const key=t.generation+":"+t.children.length;
  if (key===lastTransition) return;
  lastTransition=key;
  const top=node("ul"),children=node("ul");
  t.top.forEach(p=>top.append(node("li",p.individual_id+" · 適応度 "+fmt(p.fitness,4))));
  t.children.forEach(p=>children.append(node("li",p.id+" · "+labels[p.operation]+(p.parent_id?" ← "+p.parent_id:""))));
  $("transition").replaceChildren(node("h2",`第 ${t.generation} 世代の確定`),
    node("p",`平均 ${fmt(t.mean_score,2)}　最高 ${fmt(t.best_score)}`),
    node("h3","適応度上位"),top,
    node("h3",t.next_generation==null?"全世代終了":`次世代 ${t.next_generation}`),children);
}
function draw(){
  if (!latest) return;
  const s=latest.state;
  header(s,latest.requested);
  if (!liveMode) return;
  const roster=s.individuals.map(p=>p.id).join(",");
  if (roster!==lastRoster) {
    lastRoster=roster;cards=new Map();
    $("live-individual").replaceChildren(...s.individuals.map(p=>new Option(p.id,p.id)));
  }
  const active=new Set(s.active_games.map(p=>p.id));
  const shown=lineup(s,active), area=$("live-boards");
  $("live-unzoom").hidden=!zoom;
  area.dataset.mode=zoom||$("live-rank").value==="fixed"?"1":$("live-count").value;
  const elements=shown.map(person=>{
    if (!cards.has(person.id)) cards.set(person.id,makeCard(person));
    const card=cards.get(person.id), frame=boards[person.id];
    const moving=active.has(person.id)&&s.status==="RUNNING";
    card.el.classList.toggle("live-active",moving);
    card.el.classList.toggle("finished",Boolean(person.stats)&&!moving);
    card.el.classList.toggle("waiting",!frame&&!moving);
    card.el.dataset.game=frame?.game_id??"";
    card.el.dataset.step=frame?.step??"";
    card.status.textContent=moving?"進行中":active.has(person.id)?
      (s.status==="ERROR"?"未確定・停止":"途中保存"):person.stats?"評価完了":frame?"次ゲーム待機":"待機中";
    card.meta.textContent=frame?`得点 ${fmt(frame.score)}　最大 ${frame.max_tile}　${frame.step} 手`:"盤面待機";
    card.marker.textContent=frame?.game_id??"";
    renderArenaTiles(card.tiles,frame?.board);
    return card.el;
  });
  if (elements.length!==area.children.length||elements.some((el,i)=>area.children[i]!==el)){
    area.replaceChildren(...elements);
  }
  transition(s.transition);
  const m=latest.metrics;
  $("feed-status").textContent=`最新状態 #${cursor} · 表示イベント退出 ${fmt(m.evicted_frames)} · 再同期 ${fmt(recoveries)} 回`;
  redraws++;
}
function schedule(){
  clearTimeout(timer);
  if (liveMode) timer=setTimeout(poll,1000/Number($("refresh-rate").value));
}
async function poll(){
  if (pending||!liveMode) return;
  pending=true;
  const requestRevision=revision;
  try{
    const response=await fetch("/api/live?since="+cursor,{signal:AbortSignal.timeout(1600)});
    if (!response.ok) throw Error("接続できません");
    const body=await response.text();
    const p=JSON.parse(body);
    if (!liveMode||requestRevision!==revision) return;
    received+=new TextEncoder().encode(body).length;
    if (p.schema_version!==1||!Number.isSafeInteger(p.sequence)||!p.boards) throw Error("未対応の形式");
    if (stream&&p.stream!==stream&&!p.full){
      cursor=0;stream="";failures++;
      return;
    }
    if (p.resync||failures) recoveries++;
    failures=0;
    if (p.full||p.sequence>=cursor){
      stream=p.stream;cursor=p.sequence;token=p.control_token;
      if (p.full) boards={};
      Object.assign(boards,p.boards);
      if (p.state) {latest=p;draw();}
      if (!lastError||p.state?.error) notice(p.state?.error);
    }
  }catch(error){
    if (requestRevision!==revision) return;
    failures++;
    $("service-state").textContent="LIVE · 再接続中";notice(error.message);
  }finally{
    pending=false;schedule();
  }
}
async function control(action){
  try{
    const response=await fetch("/api/control",{method:"POST",
      headers:{"Content-Type":"application/json","X-Evolution-Token":token},
      body:JSON.stringify({action})});
    const output=await response.json();
    if (!response.ok) throw Error(output.error);
    lastError="";notice("");poll();
  }catch(error){lastError=error.message;notice(lastError);}
}
function switchMode(live){
  revision++;liveMode=live;
  $("live-mode").classList.toggle("primary",live);
  $("replay-mode").classList.toggle("primary",!live);
  $("live-panel").hidden=!live;
  $("replay-frame").hidden=live;
  $("replay-source").hidden=live;
  if (live){$("replay-frame").removeAttribute("src");cursor=0;poll();}
  else{
    clearTimeout(timer);
    if (latest) header(latest.state,latest.requested);
    $("replay-frame").src="/replay?source="+$("replay-source").value;
  }
}
for (const action of ["start","pause","resume","stop"]) $(action).onclick=()=>control(action);
for (const id of ["live-count","live-rank","live-individual"]) $(id).onchange=()=>{
  if (id==="live-individual") $("live-rank").value="fixed";
  zoom=null;draw();
};
$("speed").onchange=e=>control("speed:"+e.target.value);
$("live-unzoom").onclick=()=>{zoom=null;draw();};
$("refresh-rate").onchange=schedule;
$("live-mode").onclick=()=>switchMode(true);
$("replay-mode").onclick=()=>switchMode(false);
$("replay-source").onchange=()=>switchMode(false);
window.sweepViewMetrics=()=>({redraws,recoveries,received,cursor});
poll();
