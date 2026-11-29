"""Draw matched selection and diversity trajectories from saved results."""

import json

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from scripts.phase77_run import ARTIFACTS, RUN_IDS


def main():
    figure = Figure(figsize=(14, 9), dpi=130, layout="constrained")
    FigureCanvasAgg(figure)
    figure.suptitle("2048 | Matched founder-cap comparison", fontweight="bold")
    axes = figure.subplots(3, 3, sharex=True, sharey="row")
    for column, run_id in enumerate(RUN_IDS):
        rows = json.loads((ARTIFACTS / run_id / "trajectories.json").read_bytes())
        gs = [row["generation"] for row in rows]
        for index, key in enumerate(("mean_score", "action_disagreement", "max_founder_share")):
            axis = axes[index][column]
            for role, color, label in (
                ("control", "#45698b", "A · frozen control"),
                ("capped", "#aa5428", "B · founder cap"),
            ):
                axis.plot(gs, [r[role][key] for r in rows], lw=1.5, color=color, label=label)
            axis.grid(axis="y", alpha=0.2)
            axis.spines[["top", "right"]].set_visible(False)
            axis.set_xticks([0, 24, 49, 74, 99])
            if index:
                axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        axes[0][column].set_title(f"Lineage {run_id[-1].upper()}")
        axes[2][column].set_xlabel("Generation")
    for axis, label in zip(
        axes[:, 0],
        ("Selection mean score", "Action disagreement (17 boards)", "Largest founder share"),
        strict=True,
    ):
        axis.set_ylabel(label)
    axes[0][0].legend(frameon=False)
    with (ARTIFACTS / "trajectories.png").open("xb") as handle:
        figure.savefig(handle, format="png")


if __name__ == "__main__":
    main()
