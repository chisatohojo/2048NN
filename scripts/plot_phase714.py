"""Visualize target changes by archived game source and tile rank."""

import json

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from scripts.phase714_config import ARTIFACTS


def main():
    source = json.loads((ARTIFACTS / "diagnosis.json").read_bytes())
    figures = {}
    for phase, groups in source["phases"].items():
        for name, group in groups.items():
            series = (
                "Phase 7.12 reference"
                if phase == "712"
                else ("Phase 7.13 A" if "depth1" in name else "Phase 7.13 B")
            )
            figures.setdefault(series, []).extend(group["records"])
    fig = Figure(figsize=(12, 6), dpi=140, layout="constrained")
    FigureCanvasAgg(fig)
    difference, choices = fig.subplots(1, 2)
    fig.suptitle("Phase 7.14 | Frozen one- and two-move TD backups", fontweight="bold")
    colors = ("#607a97", "#a45d31", "#196950")
    for (name, group), color in zip(figures.items(), colors, strict=True):
        data = [[] for _ in range(5)]
        for r in group:
            data[min(4, max(0, r["post_max_rank"] - 7))].append(r)
        diffs = [np.mean([r["td2"] - r["td1"] for r in rows]) if rows else np.nan for rows in data]
        switches = [
            100
            * np.mean([r["post_target"][0]["best"] != r["post_target"][1]["best"] for r in rows])
            if rows
            else np.nan
            for rows in data
        ]
        difference.plot(range(5), diffs, color=color, marker="o", label=name)
        choices.plot(range(5), switches, color=color, marker="o", label=name)
    categories = ("≤128", "256", "512", "1024", "≥2048")
    difference.axhline(0, linewidth=1, color="#817c79")
    difference.set(ylabel="TD2 − TD1 (merge score ÷ 1,024)", title="Target value difference")
    choices.set(ylabel="Different top actions (%)", title="Decision after the recorded spawn")
    for axis in (difference, choices):
        axis.set_xticks(range(5), categories)
        axis.set_xlabel("Maximum tile after the recorded spawn")
        axis.grid(axis="y", alpha=0.22)
        axis.spines[["right", "top"]].set_visible(False)
    choices.legend(frameon=False)
    with (ARTIFACTS / "target-diagnosis.png").open("xb") as stream:
        fig.savefig(stream, format="png")


if __name__ == "__main__":
    main()
