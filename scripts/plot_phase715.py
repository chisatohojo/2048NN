"""Compare exact-backup timing and duplicate leaf prevalence."""

import json

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from scripts.phase715_config import ARTIFACTS


def main():
    data = json.loads((ARTIFACTS / "technical-gate.json").read_bytes())
    chart = Figure(figsize=(12, 6), dpi=140, layout="constrained")
    FigureCanvasAgg(chart)
    chart.suptitle("Phase 7.15 | Exact leaf reuse in the two-move TD target", fontweight="bold")
    timing, duplicates = chart.subplots(1, 2)
    axes = np.arange(2)
    for i, (key, title, color) in enumerate(
        (
            ("1", "TD1", "#60839a"),
            ("old2", "TD2 old", "#aa592d"),
            ("2", "TD2 optimized", "#216a53"),
        )
    ):
        rows = [data["measurements"][key][pool] for pool in ("uniform", "1024_enriched")]
        med = np.array([np.median([r["update_ms"] for r in group]) for group in rows])
        p75 = np.array([np.percentile([r["update_ms"] for r in group], 75) for group in rows])
        timing.bar(axes + (i - 1) * 0.24, med, 0.23, label=title, color=color)
        timing.errorbar(
            axes + (i - 1) * 0.24,
            med,
            yerr=[np.zeros(2), p75 - med],
            fmt="none",
            capsize=4,
            color=color,
        )
    timing.set_xticks(axes, ("Uniform", "1024-enriched"))
    timing.set_ylabel("Update time (ms) · median and P75")
    timing.set_title("Same saved 128-transition batches")
    timing.legend(frameon=False)
    pools = ("low", "uniform", "1024_enriched", "near_terminal")
    counts = [
        [sum(r[name] for r in data["profiling"][pool]) for name in ("requests", "unique")]
        for pool in pools
    ]
    rates = [100 * (1 - u / n) for n, u in counts]
    duplicates.bar(range(len(pools)), rates, color="#216a53")
    for i, value in enumerate(rates):
        duplicates.text(i, value + 1, f"{value:.1f}%", ha="center", fontsize=10)
    duplicates.set_xticks(range(len(pools)), ("Low", "Uniform", "1024-enriched", "Near terminal"))
    duplicates.set_ylim(0, 100)
    duplicates.set_ylabel("Encoded leaf requests reused (%)")
    duplicates.set_title("All branch occurrences retained")
    for ax in (timing, duplicates):
        ax.grid(axis="y", alpha=0.21)
        ax.spines[["right", "top"]].set_visible(False)
    with (ARTIFACTS / "speed.png").open("xb") as output:
        chart.savefig(output, format="png")


if __name__ == "__main__":
    main()
