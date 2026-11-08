"use strict";
const byId = id => document.getElementById(id);
const labels = {paused:"一時停止",playing:"自動プレイ中",won:"2048達成！",over:"ゲームオーバー",
  error:"安全停止",manual:"手動継続",stopped:"終了",loading:"接続中"};
let busy = false;
async function command(action, value) {
  if (busy) return;
  busy = true;
  try {
    const response = await fetch("/api/command", {method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify({action,value})});
    if (!response.ok) throw new Error("操作を受け付けられませんでした");
  } catch(error) { byId("message").hidden=false; byId("message").textContent=error.message; }
  finally {busy=false;}
}
document.querySelectorAll("[data-command]").forEach(button =>
  button.addEventListener("click", () => command(button.dataset.command)));
byId("speed").addEventListener("change", event => command("speed", Number(event.target.value)));
async function poll() {
  try {
    const response = await fetch("/api/state", {cache:"no-store"});
    const state = await response.json();
    byId("status").textContent = labels[state.mode] || state.mode;
    byId("score").textContent = (state.score || 0).toLocaleString();
    byId("tile").textContent = state.max_tile || 0;
    byId("moves").textContent = state.moves || 0;
    byId("direction").textContent = state.direction || "—";
    const locked = ["won","over","error","manual","stopped","loading"].includes(state.mode);
    byId("play").disabled = locked || state.mode === "playing";
    byId("step").disabled = locked || state.mode === "playing";
    byId("pause").disabled = state.mode !== "playing";
    byId("continue").hidden = state.mode !== "won";
    byId("message").hidden = !state.message;
    byId("message").textContent = state.message || "";
    if (document.activeElement !== byId("speed")) byId("speed").value = String(state.interval_ms);
  } catch (_) { byId("status").textContent="接続終了"; }
  setTimeout(poll, 200);
}
poll();
