"""Draw saved paired learning, exposure and compute comparisons."""

import json

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from scripts.phase713_run import ARTIFACTS


def main():
    data = json.loads((ARTIFACTS / "results.json").read_bytes())
    fig = Figure(figsize=(13, 8), dpi=140, layout="constrained")
    FigureCanvasAgg(fig)
    fig.suptitle("Phase 7.13 | Behavior-policy depth in Afterstate TD", fontweight="bold")
    axes = fig.subplots(2, 2).ravel()
    depth_colors = ("#a45d31", "#196950")
    curves, heights = [[], []], [[], []]
    for i, names in enumerate(data["groups"]):
        for side, (name, color) in enumerate(zip(names, depth_colors, strict=True)):
            model = data["training"][name]
            blocks = model["hundred_game_blocks"]
            scores = [x["mean_score"] for x in blocks]
            curves[side].append(scores)
            axes[0].plot([x["last_game"] for x in blocks], scores, color=color, alpha=0.22)
            visits = model["training"]["visits"]["after"]
            fractions = [
                100 * sum(visits["boards"][3:]) / sum(visits["boards"]),
                100 * sum(visits["game_weighted_fraction"][3:]),
                100 * model["final_buffer"]["high"] / model["final_buffer"]["size"],
                100 * model["batch_tiles"]["high"] / model["batch_tiles"]["sampled"],
            ]
            heights[side].append(fractions)
            x = model["profile"]["seconds"]
            y = data["evaluation"][name]["mean_score"]
            axes[3].scatter(x, y, color=color, marker=("o", "s", "^")[i], s=60)
            axes[3].annotate(
                f"{i + 1}{'AB'[side]}",
                (x, y),
                xytext=(6, 5),
                textcoords="offset points",
            )
    for side, color in enumerate(depth_colors):
        axes[0].plot(
            range(100, 1001, 100),
            np.mean(curves[side], axis=0),
            linewidth=2.4,
            color=color,
            label=f"{'AB'[side]}: train depth {side + 1}",
        )
        means = np.mean(heights[side], axis=0)
        axes[1].bar(np.arange(4) + (side - 0.5) * 0.35, means, width=0.35, color=color)
        for i, value in enumerate(means):
            axes[1].text(
                i + (side - 0.5) * 0.35,
                value + 0.05,
                f"{value:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    effects = data["score"]["by_pair"] + [data["score"]["paired_shared_seed"]]
    axes[2].axvline(0, color="#7a7974", linewidth=1)
    for i, row in enumerate(effects):
        point = row["mean_difference"]
        lo, hi = row["interval_95"]
        axes[2].errorbar(
            point, i, xerr=[[point - lo], [hi - point]], fmt="o", color="#315d72", capsize=3
        )
    axes[2].set(yticks=range(4), yticklabels=("Pair 1", "Pair 2", "Pair 3", "Mean"))
    axes[2].invert_yaxis()
    axes[2].set(
        xlabel="Merge score difference (B − A)", title="Paired evaluation · 95% seed intervals"
    )
    axes[0].set(
        xlabel="Training games", ylabel="Mean score", title="Training score by 100-game block"
    )
    axes[0].legend(frameon=False)
    axes[1].set(
        xticks=range(4),
        xticklabels=("All steps", "Each game", "Final buffer", "TD batches"),
        ylabel="At least 1024 (%)",
        title="High-tile experience · mean over three pairs",
    )
    axes[3].set(
        xlabel="Training wall time (s)",
        ylabel="Evaluation mean score",
        title="Same game count · evaluation fixed at depth 2",
    )
    for ax in axes:
        ax.grid(axis="y", alpha=0.17)
        ax.spines[["right", "top"]].set_visible(False)
    with (ARTIFACTS / "growth.png").open("xb") as handle:
        fig.savefig(handle, format="png")


if __name__ == "__main__":
    main()
