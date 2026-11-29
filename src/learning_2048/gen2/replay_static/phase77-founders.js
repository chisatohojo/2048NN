"use strict";

(async () => {
  const generations = document.getElementById("generation");
  const individual = document.getElementById("individual");
  const grid = document.getElementById("boards");
  const panel = document.createElement("section");
  panel.className = "founder-panel";
  panel.id = "founder-comparison";
  document.querySelector("main").append(panel);
  const heading = document.createElement("h2");
  const detail = document.createElement("p");
  detail.className = "seed-note";
  const table = document.createElement("table");
  table.className = "founder-table";
  const sizes = document.createElement("p");
  sizes.className = "founder-row";
  const graph = document.createElement("a");
  graph.href = "/comparison-chart";
  graph.textContent = "全世代のA/B推移";
  graph.style.color = "var(--accent)";
  panel.append(heading, detail, table, sizes, graph);

  const pct = value => (100 * value).toFixed(2) + "%";
  const number = value => value.toLocaleString("ja-JP", {maximumFractionDigits: 2});
  const tableRow = (names, head = false) => {
    const row = document.createElement("tr");
    for (const name of names) {
      const cell = document.createElement(head ? "th" : "td");
      cell.textContent = name;
      row.append(cell);
    }
    return row;
  };
  try {
    const response = await fetch("/api/founders");
    const data = await response.json();
    if (!response.ok || data.schema_version !== 1) throw new Error("系譜記録を取得できません。");
    const update = () => {
      const row = data.generations[Number(generations.value)];
      if (!row) return;
      const a = row.control, b = row.capped;
      const founder = b.founder_by_individual[individual.value];
      heading.textContent = `第${row.generation}世代の創始系譜とA/B比較`;
      detail.textContent = founder ? `選択個体 ${individual.value} · ${founder}` : "";
      table.replaceChildren(
        tableRow(["指標", "A 従来", "B 系譜制限"], true),
        tableRow(["選抜平均得点", number(a.mean_score), number(b.mean_score)]),
        tableRow(["行動不一致率（固定17盤面）", pct(a.action_disagreement), pct(b.action_disagreement)]),
        tableRow(["最大系譜占有率", pct(a.max_founder_share), pct(b.max_founder_share)]),
        tableRow(["在籍する創始系譜", a.founder_count, b.founder_count])
      );
      const counts = Object.entries(b.founder_sizes).sort((x, y) => y[1] - x[1]);
      sizes.textContent = "Bの系譜構成 · " + counts.map(([id, count]) =>
        `${id} ${count}体`).join(" / ");
      for (const card of grid.querySelectorAll("[data-individual]")) {
        const tag = b.founder_by_individual[card.dataset.individual];
        if (tag) card.title = tag;
      }
    };
    generations.addEventListener("change", update);
    individual.addEventListener("change", update);
    new MutationObserver(update).observe(grid, {childList: true});
    update();
  } catch (error) {
    heading.textContent = error.message;
  }
})();
