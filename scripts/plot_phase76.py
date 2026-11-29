"""Plot registered lineage statistics and paired independent-game contrasts."""

import json
from collections import Counter
from itertools import accumulate

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from scripts.phase76_run import ARTIFACTS, RUN_IDS

COLORS = ("#17644f", "#a55924", "#527192")


def save(figure, name):
    with (ARTIFACTS / name).open("xb") as handle:
        figure.savefig(handle, format="png")


def growth_plot(data):
    figure = Figure(figsize=(15, 12), dpi=130, layout="constrained")
    FigureCanvasAgg(figure)
    figure.suptitle("2048 | Three independent 100-generation lineages", fontweight="bold")
    axes = figure.subplots(4, 2, sharex=True).ravel()
    for index, info in enumerate(data):
        rows = info["generations"]
        counts = {
            kind: Counter(row["generation"] for row in info["score_and_tile_records"][kind])
            for kind in ("score", "tile")
        }
        g = [row["generation"] for row in rows]
        values = [
            [r["mean_score"] for r in rows],
            [r["best_score"] for r in rows],
            [r["mean_fitness"] for r in rows],
            [r["max_tile"] for r in rows],
            [r["diversity"]["fixed_board_action_disagreement"] for r in rows],
            [r["diversity"]["max_founder_share"] for r in rows],
            list(accumulate(counts["score"][n] for n in g)),
            list(accumulate(counts["tile"][n] for n in g)),
        ]
        for axis, series in zip(axes, values, strict=True):
            axis.plot(
                g,
                series,
                color=COLORS[index],
                lw=1.5,
                alpha=0.94,
                label=f"Lineage {RUN_IDS[index][-1].upper()}",
            )
    titles = (
        "Mean selection score",
        "Best selection score",
        "Mean selection fitness",
        "Maximum tile",
        "Action disagreement on 17 shared boards",
        "Largest founder share",
        "Cumulative score records",
        "Cumulative tile records",
    )
    for axis, title in zip(axes, titles, strict=True):
        axis.set_title(title, loc="left")
        axis.grid(axis="y", alpha=0.2)
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_xticks([0, 24, 49, 74, 99])
    axes[0].legend(frameon=False, loc="upper left", ncol=3)
    axes[3].set_yscale("log", base=2)
    for axis in axes[4:6]:
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    for axis in axes[-2:]:
        axis.set_xlabel("Generation")
    figure.supxlabel("Selection seeds change between generations", fontsize=10)
    save(figure, "growth.png")


def independent_plot(rows, reference):
    figure = Figure(figsize=(10, 4.3), dpi=140, layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    for i, (row, color) in enumerate(zip(rows, COLORS, strict=True)):
        score = row["score"]
        center = score["mean_difference"]
        low, high = score["interval_95"]
        axis.hlines(3 - i, low, high, color=color, lw=2)
        axis.plot(center, 3 - i, "o", color=color)
    low, high = reference["score"]["interval_95"]
    axis.hlines(0, low, high, color="#777", lw=2)
    axis.plot(reference["score"]["mean_difference"], 0, "o", color="#777")
    axis.axvline(0, color="#333", lw=0.8, linestyle="--")
    axis.set_yticks([3, 2, 1, 0], ["Lineage A", "Lineage B", "Lineage C", "Phase 7.5 (reference)"])
    axis.set_xlabel("Mean paired merge-score difference, generation 99 minus 0")
    axis.set_title("95% intervals from paired game-seed resampling", loc="left")
    axis.spines[["top", "right"]].set_visible(False)
    save(figure, "independent-effects.png")


def main():
    data = [json.loads((ARTIFACTS / tag / "growth.json").read_bytes()) for tag in RUN_IDS]
    results = json.loads((ARTIFACTS / "comparison.json").read_bytes())
    growth_plot(data)
    independent_plot(results["lineages"], results["phase75_reference"])


if __name__ == "__main__":
    main()
