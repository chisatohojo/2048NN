"""Standalone figures of every main mechanism and the primary paired uncertainty."""

import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from scripts.phase621_support import ROOT  # noqa: E402


def main():
    s = json.loads((ROOT / "analysis.json").read_text())
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    colors = ["#357b9c", "#cc8351"]
    model = s["models"]
    x = np.arange(5)
    for offset, label, color in zip((-0.18, 0.18), ("A", "B"), colors, strict=True):
        rates = [100 * m[label + "_wins"] / m["arrivals"] for m in model]
        axes[0, 0].bar(x + offset, rates, 0.35, label=label, color=color)
    axes[0, 0].set(
        title="8192 among 4096 arrivals", ylabel="Percent", xticks=x, xlabel="Fixed model ID"
    )
    axes[0, 0].legend()
    specs = [
        (axes[0, 1], "natural_within500", "Natural end within 500 moves (%)", 100),
        (axes[0, 2], "post_moves", "Mean post-4096 survival (moves)", 1),
        (axes[1, 0], "crowded_fraction", "Game mean: empty 0-2 frequency (%)", 100),
        (axes[1, 1], "mean_empty", "Game mean: empty cells", 1),
    ]
    for ax, name, title, scale in specs:
        vals = [
            s["conditions"][c]["game_unit_distributions"][name]["mean"] * scale for c in ("A", "B")
        ]
        ax.bar(["A", "B"], vals, color=colors)
        for k, value in enumerate(vals):
            ax.text(k, value, f"{value:.2f}", ha="center", va="bottom")
        ax.set_title(title, fontsize=10)
    compare = s["comparisons"]["win8192"]
    ax = axes[1, 2]
    for row, (_label, center, interval) in enumerate(
        [
            (
                "Five-model t95",
                compare["unweighted_model_mean_difference"],
                compare["five_model_t95"],
            ),
            (
                "Common-seed bootstrap95",
                compare["pooled_game_paired_difference"],
                compare["common_seed_cluster95"],
            ),
        ]
    ):
        ax.plot(np.array(interval) * 100, [row, row], color="#357b9c", lw=2)
        ax.plot(center * 100, row, "o", color="#cc8351")
    ax.axvline(0, color="gray", ls="--")
    ax.set(
        yticks=[0, 1],
        yticklabels=["Model t95", "Seed bootstrap95"],
        xlabel="8192 B-A (percentage points)",
        title="Separate uncertainty components",
        ylim=(-0.5, 1.5),
    )
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        f"Phase 6.21: fixed leaf correction 100 × min(empty, 4)\n"
        f"{s['games']} fresh normal starts, {s['arrivals']} paired arrivals; exploratory",
        fontsize=13,
    )
    output = ROOT / "paired-results.png"
    if output.exists():
        raise FileExistsError(output)
    fig.savefig(output, dpi=160, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
