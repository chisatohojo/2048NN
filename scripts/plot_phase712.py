"""Plot Phase 7.12 visit and frozen-value diagnostic results."""

import gzip
import json

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from scripts.phase70_support import write_json
from scripts.phase712_replay import OUT
from scripts.phase712_values import keyed

TILES = ("≤128", "256", "512", "1024", "≥2048")
COLORS = ("#a85c26", "#6487a3", "#19694f")
POLICIES = ("Training ε-greedy", "Evaluation Neural-1", "Evaluation Neural-2")


def combined(lines, policy, stage):
    results = []
    for line in lines:
        cohort = line["training"]["5000"] if policy == 0 else line["evaluation"][f"5000-{policy}"]
        results.append(cohort["visits"][stage])
    return results


def visit_chart(data):
    lines = list(data["lines"].values())
    fig = Figure(figsize=(13, 9), dpi=135, layout="constrained")
    FigureCanvasAgg(fig)
    fig.suptitle("Phase 7.12 | Where the policies visit", fontweight="bold")
    axes = fig.subplots(2, 2).ravel()
    offsets = (-0.24, 0, 0.24)
    for i, (label, color) in enumerate(zip(POLICIES, COLORS, strict=True)):
        visits = combined(lines, i, "after")
        counts = np.sum([visit["boards"] for visit in visits], axis=0)
        counts = counts / counts.sum() * 100
        nonzero = counts > 0
        axes[0].bar(
            (np.arange(5) + offsets[i])[nonzero],
            counts[nonzero],
            width=0.23,
            label=label,
            color=color,
        )
        for j, count in enumerate(counts):
            if count == 0:
                axes[0].text(j + offsets[i], 0.0006, "0", color=color, ha="center", fontsize=8)
    axes[0].set_xticks(range(5), TILES)
    axes[0].set(yscale="log", ylim=(0.0005, 140), ylabel="Afterstate visits (%)")
    axes[0].set_title("Afterstate visits by maximum tile · last 1,000 training games")
    axes[0].legend(frameon=False, fontsize=8)

    visit = np.sum([r["empties"] for r in combined(lines, 2, "after")], axis=0)
    freq = visit / visit.sum(axis=1, keepdims=True) * 100
    panel = axes[1].imshow(freq[:, :16], aspect="auto", cmap="YlGn", vmin=0)
    fig.colorbar(panel, ax=axes[1], label="% within tile class")
    axes[1].set(yticks=range(5), yticklabels=TILES, xlabel="Empty cells after the selected move")
    axes[1].set_title("Neural-2 at 5,000 · tile × available space")

    for i, (line, color) in enumerate(zip(lines, COLORS, strict=True)):
        row = line["evaluation"]["5000-2"]["action"]["5000"]["by_pre_tile"]
        frac = [
            100 * row[str(j)]["disagree_count"] / row[str(j)]["boards"] if str(j) in row else np.nan
            for j in range(5)
        ]
        axes[2].plot(TILES, frac, marker="o", color=color, label="ABC"[i])
    axes[2].set(ylabel="Sample boards with different top actions (%)", ylim=(0, 100))
    axes[2].set_title("Same boards and weights · Neural-1 vs Neural-2")
    axes[2].legend(frameon=False, title="Lineage")

    counts = np.sum(
        [r["evaluation"]["5000-2"]["coverage"]["counts_by_bucket_0_1to4_gt4"] for r in lines],
        axis=0,
    )
    fractions = (100 * counts / counts.sum(axis=1, keepdims=True)).T
    bottom = np.zeros(5)
    for rates, label, color in zip(
        fractions, ("Unseen", "1–4 prior visits", ">4 prior visits"), COLORS, strict=True
    ):
        axes[3].bar(TILES, rates, bottom=bottom, color=color, label=label)
        bottom += rates
    axes[3].set(ylabel="Neural-2 Afterstates (%)", ylim=(0, 100))
    axes[3].set_title("Approximate coverage by the same lineage's 5,000 training games")
    axes[3].legend(frameon=False, fontsize=8)
    with (OUT / "visits-coverage.png").open("xb") as output:
        fig.savefig(output, format="png")


def value_chart(data, sample):
    fig = Figure(figsize=(13, 6), dpi=135, layout="constrained")
    FigureCanvasAgg(fig)
    fig.suptitle("Phase 7.12 | Frozen predictions versus realized continuation", fontweight="bold")
    left, right = fig.subplots(1, 2)
    eval_rows = [r for r in sample if r["group"].endswith("-5000-2") and r["natural"]]
    for i, (n, color) in enumerate(zip(("1000", "5000"), ("#a85c26", "#19694f"), strict=True)):
        x = [r["future"] for r in eval_rows]
        y = [r["models"][n]["recorded_v"] for r in eval_rows]
        left.scatter(x, y, alpha=0.20, s=11, color=color, label=f"{n} games", zorder=2 + i)
    x = np.linspace(0, max(x), 50)
    left.plot(x, x, color="#767c79", linewidth=1, linestyle="--")
    left.axhline(0, color="#767c79", linewidth=0.7)
    left.set(
        xlabel="Realized future score ÷ 1,024",
        ylabel="Predicted Afterstate value",
        title="Recorded Neural-2 paths · stratified boards",
    )
    left.legend(frameon=False)
    for i, (line, color) in enumerate(zip(data["lines"].values(), COLORS, strict=True)):
        row = line["evaluation"]["5000-2"]
        values = [row["value"]["1000"]["all"]["mae"]]
        values += [row["reference_intermediate"][str(n)]["mae"] for n in (2000, 3000, 4000)]
        values.append(row["value"]["5000"]["all"]["mae"])
        right.plot(range(1000, 5001, 1000), values, color=color, marker="o", label="ABC"[i])
    right.set(
        xlabel="Training games in frozen model",
        ylabel="MAE (score ÷ 1,024)",
        title="Same sampled Afterstates at every checkpoint",
    )
    right.set_xticks(range(1000, 5001, 1000))
    right.legend(frameon=False, title="Lineage")
    with (OUT / "value-diagnosis.png").open("xb") as output:
        fig.savefig(output, format="png")


def main():
    data = json.loads((OUT / "diagnosis.json").read_bytes())
    with gzip.open(OUT / "positions.jsonl.gz", "rt", encoding="utf-8") as file:
        selected = [r for r in map(json.loads, file) if r["group"].endswith("-5000-2")]
    visit_chart(data)
    value_chart(data, selected)
    examples = {}
    for tag, predicate in (
        (
            "disagreement_1024",
            lambda r: r["pre_tile_bucket"] == 3
            and r["models"]["5000"]["best1"] != r["models"]["5000"]["best2"],
        ),
        ("recorded_2048", lambda r: r["pre_tile_bucket"] == 4),
        ("negative_prediction", lambda r: r["models"]["5000"]["recorded_v"] < 0),
    ):
        matches = [r for r in selected if predicate(r)]
        examples[tag] = (
            min(
                matches,
                key=lambda r: keyed(7121069, r["group"], r["slot"], r["step_before_action"]),
            )
            if matches
            else None
        )
    write_json(OUT / "examples.json", examples)


if __name__ == "__main__":
    main()
