"""Plot read-only parent and continuation summaries with the generation-99 boundary."""

import json

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from scripts.phase78_guard import ARTIFACTS


def main():
    rows = json.loads((ARTIFACTS / "growth.json").read_bytes())["generations"]
    g = [r["generation"] for r in rows]
    figure = Figure(figsize=(14, 11), dpi=140, layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(3, 2, sharex=True).ravel()
    figure.suptitle(f"2048 | Lineage B through generation {g[-1]}", fontweight="bold")
    for key, title, color in (
        ("mean_score", "Mean", "#17644f"),
        ("median_score", "Median", "#527192"),
        ("best_score", "Best", "#a55924"),
    ):
        axes[0].plot(g, [r[key] for r in rows], color=color, lw=1.05, label=title)
    axes[0].legend(frameon=False, ncol=3)
    for tile, color in ((512, "#17644f"), (1024, "#a55924"), (2048, "#527192")):
        axes[1].plot(
            g, [r["reach_rate"][str(tile)] for r in rows], lw=1.0, color=color, label=f"{tile}+"
        )
    axes[1].legend(frameon=False, ncol=3)
    axes[2].plot(
        g, [r["diversity"]["fixed_board_action_disagreement"] for r in rows], color="#17644f"
    )
    axes[3].plot(g, [r["diversity"]["mean_l2_distance"] for r in rows], color="#527192")
    axes[4].plot(g, [r["diversity"]["max_founder_share"] for r in rows], color="#a55924")
    for role, label, color in (
        ("elite", "Elite", "#17644f"),
        ("immigrant", "New individual", "#527192"),
        ("mutation", "Mutation offspring", "#a55924"),
    ):
        series = [r["diversity"]["scores_by_origin"].get(role, {}).get("mean_score") for r in rows]
        axes[5].plot(g, series, lw=1, label=label, color=color)
    axes[5].legend(frameon=False, ncol=2)
    titles = (
        "Selection merge score",
        "High-tile reach in selection games",
        "Action disagreement on 17 fixed boards",
        "Mean genotype L2 distance",
        "Largest founder share",
        "Selection mean by individual origin",
    )
    for ax, title in zip(axes, titles, strict=True):
        ax.set_title(title, loc="left")
        ax.axvline(99.5, color="#777", linestyle="--", lw=0.9)
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xticks([n for n in (0, 99, 199, 299, 399, 499) if n <= g[-1]])
    for n in (1, 2, 4):
        axes[n].yaxis.set_major_formatter(PercentFormatter(xmax=1))
    figure.supxlabel(
        "Generation | Dashed: parent / continuation | Selection seeds vary by generation",
        fontsize=10,
    )
    with (ARTIFACTS / "growth.png").open("xb") as handle:
        figure.savefig(handle, format="png")


if __name__ == "__main__":
    main()
