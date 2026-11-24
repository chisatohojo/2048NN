"""Static figures of saved game-unit summaries and historical example boards."""

import io
import json
import zipfile

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from scripts.phase620_guard import ROOT, RUN  # noqa: E402


def save(fig, stem):
    for ext in ("png", "svg"):
        path = ROOT / f"{stem}.{ext}"
        if path.exists():
            raise FileExistsError(path)
        fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    colors = {"success": "#007c91", "failure": "#b65c45"}
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    times = [0, 100, 250, 500, 800, 1000]
    for col, phase in enumerate(("618", "616r", "614")):
        summary = json.loads((ROOT / f"phase{phase}-summary.json").read_text())
        for outcome in ("success", "failure"):
            groups = [summary["observations"][f"T+{t}"]["groups"][outcome] for t in times]
            medians = [g["features"]["empty"]["median"] for g in groups]
            q1 = [g["features"]["empty"]["q1"] for g in groups]
            q3 = [g["features"]["empty"]["q3"] for g in groups]
            label = f"{outcome}: n={groups[0]['n']} -> {groups[-1]['n']}"
            axes[0, col].plot(times, medians, "o-", label=label, color=colors[outcome])
            axes[0, col].fill_between(times, q1, q3, alpha=0.12, color=colors[outcome])
        axes[0, col].set(
            title=f"Phase {phase}: empty cells",
            ylim=(-0.1, 10),
            xlabel="Moves since first 4096",
            ylabel="Median and game IQR",
        )
        axes[0, col].legend(fontsize=8)
        risk = summary["risk_sets"]["T+0"]["empty"]
        keys = [k for k in ("0-2", "3-5", "6+") if k in risk]
        rates = [100 * risk[k]["natural_end_first_rate"] for k in keys]
        axes[1, col].bar(keys, rates, color="#b65c45", alpha=0.85)
        for x, key in enumerate(keys):
            count = risk[key]["events_within500"]["natural_end_first"]
            n = risk[key]["games"]
            axes[1, col].text(x, rates[x] + 0.8, f"{count}/{n}", ha="center", fontsize=9)
        axes[1, col].set(
            xlabel="Empty cells at first 4096",
            ylabel="Natural end first, within 500 (%)",
            ylim=(0, max(20, max(rates) + 8)),
        )
        for ax in axes[:, col]:
            ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(
        "Saved baseline trajectories only; later landmarks include survivors only\n"
        "8192 is a competing first event; fixed five models; no causal claim",
        fontsize=12,
    )
    save(fig, "survival-diagnostics")

    examples = json.loads((ROOT / "phase618-examples.json").read_text())
    labels = [
        "representative_success",
        "crowded_at4096",
        "empty_decrease_500",
        "blocked",
        "danger_survived",
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12, 8), layout="constrained")
    actions = ["up", "right", "down", "left"]
    for ax, label in zip(axes.flat, labels, strict=False):
        row = next((r for r in examples if r["observation"] == label), None)
        if row is None:
            ax.axis("off")
            continue
        tiles = np.array(row["board_4x4"])
        ranks = np.log2(np.maximum(tiles, 1))
        ax.imshow(ranks, vmin=0, vmax=13, cmap="YlOrBr")
        for r in range(4):
            for c in range(4):
                text = str(tiles[r, c]) if tiles[r, c] else "·"
                ax.text(
                    c,
                    r,
                    text,
                    ha="center",
                    va="center",
                    fontsize=13,
                    color="white" if ranks[r, c] >= 10 else "#342e27",
                )
        a = row["next_recorded_action"]
        next_action = actions[a] if a is not None else "none"
        ax.set_title(
            f"{label}\nmodel {row['model']}, step {row['step']}, {row['outcome']}\n"
            f"empty={row['features']['empty']:g}, legal={row['features']['legal']:g}, "
            f"next={next_action}",
            fontsize=9,
        )
        ax.set_xticks([])
        ax.set_yticks([])
    axes.flat[-1].axis("off")
    fig.suptitle("Phase 6.18: historical boards selected by fixed descriptive rules", fontsize=13)
    save(fig, "historical-board-examples")

    row = next(r for r in examples if r["observation"] == "empty_decrease_500")
    with zipfile.ZipFile(RUN / "phase618-trajectories.zip") as archive:
        with np.load(io.BytesIO(archive.read(row["archive_key"]))) as game:
            empty = game["features"][:, 0]
    fig, ax = plt.subplots(figsize=(10, 3), layout="constrained")
    ax.plot(
        np.arange(len(empty)),
        empty,
        lw=0.6,
        alpha=0.45,
        color="#63727b",
        label="Observed empty cells",
    )
    if len(empty) >= 100:
        ax.plot(
            np.arange(99, len(empty)),
            np.convolve(empty, np.ones(100) / 100, mode="valid"),
            color="#007c91",
            label="Trailing 100-move mean (display only)",
        )
    ax.axvline(500, color="#b65c45", ls="--", lw=1)
    ax.set(
        title=f"Historical empty-space decrease example: seed {row['seed']}, model {row['model']}",
        xlabel="Moves since first 4096",
        ylabel="Empty cells",
        ylim=(-0.2, 11),
    )
    ax.legend(fontsize=8)
    save(fig, "example-empty-history")


if __name__ == "__main__":
    main()
