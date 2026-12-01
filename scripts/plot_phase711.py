"""Draw audited learning and update metrics from each training lineage."""

import json

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from scripts.phase711_run import ARTIFACTS


def main():
    data = json.loads((ARTIFACTS / "results.json").read_bytes())
    frame = Figure(figsize=(13, 9), dpi=140, layout="constrained")
    FigureCanvasAgg(frame)
    frame.suptitle("2048 | Neural afterstate TD through 5,000 games", fontweight="bold")
    axes = frame.subplots(2, 2, sharex=True).ravel()
    colors = ("#17644f", "#a55924", "#527192")
    for trial, color in zip(data["training"], colors, strict=True):
        blocks = [x for x in trial["blocks"] if x["game_metrics"] is not None]
        games = [x["completed_games"] for x in blocks]
        name = trial["condition"]
        axes[0].plot(
            games, [x["game_metrics"]["mean_score"] for x in blocks], color=color, label=name
        )
        axes[1].plot(games, [x["game_metrics"]["best_score"] for x in blocks], color=color)
        axes[2].plot(games, [x["td"].get("td_abs", {}).get("mean") for x in blocks], color=color)
        axes[3].plot(games, [x["weight_l2_from_initial"] for x in blocks], color=color)
    axes[0].legend(frameon=False)
    titles = (
        "Mean training merge score per checkpoint",
        "Best training merge score per checkpoint",
        "Mean absolute TD error (score / 1,024)",
        "Weight L2 distance from initialization",
    )
    for ax, title in zip(axes, titles, strict=True):
        ax.set_title(title, loc="left")
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    frame.supxlabel("Completed training games | Selection includes epsilon-greedy actions")
    with (ARTIFACTS / "growth.png").open("xb") as handle:
        frame.savefig(handle, format="png")


if __name__ == "__main__":
    main()
