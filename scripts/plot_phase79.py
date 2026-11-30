"""Plot the audited selection metrics and their 100-generation high-tile counts."""

import json

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from scripts.phase79_guard import ARTIFACTS

GREEN, GOLD, BLUE = "#17644f", "#a55924", "#527192"


def lines(ax, g, series):
    for values, label, color in series:
        ax.plot(g, values, lw=1.05, color=color, label=label)
    if len(series) > 1:
        ax.legend(frameon=False, ncol=len(series))


def main():
    rows = json.loads((ARTIFACTS / "growth.json").read_bytes())["generations"]
    blocks = json.loads((ARTIFACTS / "high-tile.json").read_bytes())["blocks"]
    g = [row["generation"] for row in rows]
    last = g[-1]
    frame = Figure(figsize=(15, 12), dpi=130, layout="constrained")
    FigureCanvasAgg(frame)
    frame.suptitle(f"2048 | Lineage B through generation {last}", fontweight="bold")
    axes = frame.subplots(4, 2, sharex=True).ravel()
    lines(
        axes[0],
        g,
        [
            ([r[k] for r in rows], label, c)
            for k, label, c in (("mean_score", "Mean", GREEN), ("best_score", "Best", GOLD))
        ],
    )
    lines(axes[1], g, [([r["mean_fitness"] for r in rows], "Fitness", BLUE)])
    lines(axes[2], g, [([r["mean_moves"] for r in rows], "Moves", GREEN)])
    centers = [(b["first_generation"] + b["last_generation"]) / 2 for b in blocks]
    for tile, c, offset in (("1024", GOLD, -15), ("2048", GREEN, 15)):
        axes[3].bar(
            [x + offset for x in centers],
            [b["rate_at_least"][tile] for b in blocks],
            width=27,
            color=c,
            label=f"{tile}+",
        )
    axes[3].legend(loc="upper left", frameon=False)
    for idx, key, color in (
        (4, "fixed_board_action_disagreement", GREEN),
        (5, "mean_l2_distance", BLUE),
        (6, "max_founder_share", GOLD),
    ):
        lines(axes[idx], g, [([r["diversity"][key] for r in rows], key, color)])
    origins = (
        ("elite", "Elite", GREEN),
        ("mutation", "Offspring", GOLD),
        ("immigrant", "New individual", BLUE),
    )
    lines(
        axes[7],
        g,
        [
            (
                [r["diversity"]["scores_by_origin"].get(k, {}).get("mean_score") for r in rows],
                label,
                color,
            )
            for k, label, color in origins
        ],
    )
    titles = (
        "Selection merge score",
        "Mean selection fitness",
        "Mean moves per selection game",
        "High-tile reach by 100-generation block",
        "Action disagreement on 17 fixed boards",
        "Mean genotype L2 distance",
        "Largest founder share",
        "Selection mean by individual origin",
    )
    for ax, title in zip(axes, titles, strict=True):
        ax.set_title(title, loc="left")
        for boundary in (99.5, 499.5):
            if boundary < last:
                ax.axvline(boundary, color="#777", linestyle="--", lw=0.85)
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xticks([0, *range(99, last + 1, 100)])
    for idx in (3, 4, 6):
        axes[idx].yaxis.set_major_formatter(PercentFormatter(xmax=1))
    frame.supxlabel("Generation | Dashed: archive boundaries | Selection seeds vary by generation")
    with (ARTIFACTS / "growth.png").open("xb") as handle:
        frame.savefig(handle, format="png")


if __name__ == "__main__":
    main()
