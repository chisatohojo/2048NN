"""Plot stored Phase 7.5 selection scores, reach rates and diversity."""

import json

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from scripts.phase75_run import ARTIFACTS


def main():
    with (ARTIFACTS / "growth.json").open(encoding="utf-8") as handle:
        rows = json.load(handle)["generations"]
    generations = [row["generation"] for row in rows]
    figure = Figure(figsize=(12, 8), layout="constrained", dpi=140)
    FigureCanvasAgg(figure)
    score, reach, diversity = figure.subplots(3, 1, sharex=True)
    figure.suptitle("2048 Evolution Arena | Phase 7.5", fontsize=19, fontweight="bold")
    score.set_title("Selection games use different common seeds in each generation", loc="left")
    for field, label, color in (
        ("best_score", "Best", "#a55924"),
        ("mean_score", "Mean", "#17644f"),
        ("median_score", "Median", "#527192"),
    ):
        score.plot(generations, [row[field] for row in rows], color=color, label=label, lw=1.6)
    score.set_ylabel("Merge score")
    score.legend(ncols=3, frameon=False, loc="upper left")
    for tile, color in ((256, "#17644f"), (512, "#a55924"), (1024, "#527192")):
        rate = [row["reach_rate"][str(tile)] for row in rows]
        reach.plot(generations, rate, lw=1.6, label=f"{tile}+", color=color)
    reach.set_ylabel("Tile reach")
    reach.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    reach.legend(ncols=3, frameon=False, loc="upper left")
    for key, label, color in (
        ("max_founder_share", "Largest founder share", "#a55924"),
        ("fixed_board_action_disagreement", "Action disagreement", "#17644f"),
    ):
        values = [row["diversity"][key] for row in rows]
        diversity.plot(generations, values, lw=1.6, label=label, color=color)
    diversity.set_ylabel("Share")
    diversity.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    diversity.legend(ncols=2, frameon=False, loc="upper right")
    diversity.set_xlabel("Generation")
    diversity.set_xticks([0, 24, 49, 74, 99])
    for axis in (score, reach, diversity):
        axis.grid(axis="y", alpha=0.2)
        axis.spines[["top", "right"]].set_visible(False)
    with (ARTIFACTS / "growth.png").open("xb") as handle:
        figure.savefig(handle, format="png")


if __name__ == "__main__":
    main()
