"use strict";

(() => {
  const generation = document.getElementById("generation");
  const individual = document.getElementById("individual");
  const grid = document.getElementById("boards");
  const section = document.createElement("section");
  section.id = "continuation-lineage";
  section.className = "lineage-panel";
  const heading = document.createElement("h2");
  const stats = document.createElement("p");
  stats.className = "seed-note";
  const ancestry = document.createElement("p");
  const chart = document.createElement("a");
  chart.href = "/growth-chart";
  chart.textContent = `${document.currentScript.dataset.generations ?? "500"}世代の成長曲線`;
  section.append(heading, stats, ancestry, chart);
  document.querySelector("main").append(section);
  let record;
  let ticket = 0;

  const paint = () => {
    if (!record || record.generation !== Number(generation.value)) return;
    const g = record.generation;
    const archive = record.archive_label ?? (g < 100 ? "親run" : "継続run");
    heading.textContent = `第${g}世代の創始系譜 · ${archive}`;
    const share = (100 * record.max_founder_share).toFixed(2);
    const variance = (100 * record.disagreement).toFixed(2);
    stats.textContent = `最大系譜占有率 ${share}% · 固定17盤面の行動不一致率 ${variance}%`;
    const founder = record.people[individual.value];
    ancestry.textContent = founder ? `${individual.value} · ${founder}` : "";
    for (const card of grid.querySelectorAll("[data-individual]")) {
      const tag = record.people[card.dataset.individual];
      if (tag) card.title = tag;
    }
  };
  const load = async () => {
    const serial = ++ticket;
    try {
      const response = await fetch(`/api/lineage/${Number(generation.value)}`);
      const data = await response.json();
      if (serial !== ticket) return;
      if (!response.ok || data.schema_version !== 1) throw new Error("系譜記録を取得できません。");
      record = data;
      paint();
    } catch (error) {
      if (serial === ticket) heading.textContent = error.message;
    }
  };
  generation.addEventListener("change", load);
  individual.addEventListener("change", paint);
  new MutationObserver(paint).observe(grid, {childList: true});
  load();
})();
