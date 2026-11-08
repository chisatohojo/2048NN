"""One-factor validation contrasts, initialization controls, telemetry and learning curves."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from learning_2048.training.runtime import write_json  # noqa: E402
from learning_2048_phase12.statistics import episode_metrics  # noqa: E402
from learning_2048_phase13.model import CONDITIONS  # noqa: E402
from learning_2048_phase13.protocol import effect, provenance  # noqa: E402


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def compact(record):
    return {key: value for key, value in record.items() if key != "paired_differences"}


def score_matrix(records, condition, seeds):
    rows = []
    for record in records:
        episodes = record[condition]["episodes"]
        if [e["seed"] for e in episodes] != seeds:
            raise ValueError("Paired game seed ordering differs")
        rows.append([e["score"] for e in episodes])
    return np.asarray(rows, dtype=float)


def pooled(records, condition):
    episodes = [e for row in records for e in row[condition]["episodes"]]
    result = {
        "episodes": episodes,
        "summary": {
            "invalid_fraction": sum(e["invalid_moves"] for e in episodes)
            / sum(e["length"] for e in episodes),
            "truncation_rate": sum(e["truncated"] for e in episodes) / len(episodes),
        },
    }
    return episode_metrics(result)


def telemetry(path):
    fields = (
        "loss",
        "td_mean",
        "td_std",
        "td_abs_max",
        "q_mean",
        "q_min",
        "q_max",
        "target_mean",
        "gradient_norm_before_clip",
        "gradient_norm_after_clip",
    )
    records = {
        key: {"count": 0, "sum": 0.0, "sum_square": 0.0, "min": float("inf"), "max": -float("inf")}
        for key in fields
    }
    nonfinite = clipped = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            nonfinite += row["nonfinite"]
            clipped += row["gradient_norm_before_clip"] > 10
            for field, item in records.items():
                value = row[field]
                if not np.isfinite(value):
                    raise ValueError("Nonfinite stored telemetry")
                item["count"] += 1
                item["sum"] += value
                item["sum_square"] += value * value
                item["min"] = min(item["min"], value)
                item["max"] = max(item["max"], value)
    summary = {}
    for field, item in records.items():
        mean = item["sum"] / item["count"]
        summary[field] = {
            "count": item["count"],
            "mean": mean,
            "min": item["min"],
            "max": item["max"],
            "std": float(np.sqrt(max(0, item["sum_square"] / item["count"] - mean * mean))),
        }
    return {
        "distribution_of_minibatch_summaries": summary,
        "nonfinite_records": nonfinite,
        "gradient_clipped_updates": clipped,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/phase13"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/phase13"))
    args = parser.parse_args()
    registration = read(args.root / "preregistered.json")
    if registration["runtime"] != provenance():
        raise ValueError("Study source changed after registration")
    plan = registration["plan"]
    timings = [read(args.root / f"seed-{seed}/summary.json") for seed in plan["training_seeds"]]
    if any(row["steps_per_condition"] != 100000 for row in timings):
        raise ValueError("A condition did not complete its fixed budget")
    inventory = read(args.root / "legacy-inventory.json")
    if not all(
        hashlib.sha256(Path(path).read_bytes()).hexdigest() == sha
        for path, sha in inventory.items()
    ):
        raise ValueError("An earlier artifact changed")
    seeds = list(range(plan["validation_seeds"][0], plan["validation_seeds"][1] + 1))
    initial = [
        read(args.root / f"seed-{seed}/validation-000000000.json")
        for seed in plan["training_seeds"]
    ]
    initial_matrices = {c: score_matrix(initial, c, seeds) for c in CONDITIONS}
    curves, differences = {}, {}
    for step in plan["checkpoints"]:
        rows = [
            read(args.root / f"seed-{seed}/validation-{step:09d}.json")
            for seed in plan["training_seeds"]
        ]
        matrices = {c: score_matrix(rows, c, seeds) for c in CONDITIONS}
        gains = {c: effect(matrices[c], initial_matrices[c], family=3) for c in CONDITIONS}
        versus = {
            c: effect(matrices[c], matrices["baseline"], family=2) for c in ("log2", "double")
        }
        did = {
            c: effect(
                matrices[c] - initial_matrices[c],
                matrices["baseline"] - initial_matrices["baseline"],
                family=2,
            )
            for c in ("log2", "double")
        }
        if not np.array_equal(
            did["double"]["paired_differences"], versus["double"]["paired_differences"]
        ):
            raise ValueError("Double and baseline initial policies must be identical")
        curves[str(step)] = {
            "metrics": {c: pooled(rows, c) for c in CONDITIONS},
            "between_seed_mean_score_std": {
                c: float(np.std([r[c]["metrics"]["mean_score"] for r in rows], ddof=1))
                for c in CONDITIONS
            },
            "own_initialization_gain": {c: compact(v) for c, v in gains.items()},
            "versus_baseline": {c: compact(v) for c, v in versus.items()},
            "incremental_learning_gain": {c: compact(v) for c, v in did.items()},
            "per_seed": {
                str(seed): {c: r[c]["metrics"] for c in CONDITIONS}
                for seed, r in zip(plan["training_seeds"], rows, strict=True)
            },
            "updates_per_seed": {c: rows[0][c]["optimizer_updates"] for c in CONDITIONS},
            "evaluation_q_distribution": {
                str(seed): {c: r[c]["summary"]["q_all"] for c in CONDITIONS}
                for seed, r in zip(plan["training_seeds"], rows, strict=True)
            },
        }
        differences[str(step)] = {"own": gains, "versus_baseline": versus, "incremental": did}
    logs = {
        str(seed): {c: telemetry(args.root / f"seed-{seed}/{c}-updates.jsonl") for c in CONDITIONS}
        for seed in plan["training_seeds"]
    }
    final = curves["100000"]
    judgement = {
        c: {
            "positive_learning_gain_supported": final["own_initialization_gain"][c][
                "familywise95_t_interval"
            ][0]
            > 0,
            "positive_learning_seed_count": final["own_initialization_gain"][c][
                "positive_seed_count"
            ],
            "positive_vs_baseline_supported": final["versus_baseline"][c][
                "familywise95_t_interval"
            ][0]
            > 0
            if c != "baseline"
            else None,
        }
        for c in CONDITIONS
    }
    hashes = {
        p.as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(args.root.rglob("*"))
        if p.is_file()
    }
    summary = {
        "base_commit": "69d8dd1",
        "preregistered": registration,
        "validation_curves": curves,
        "judgement_at_fixed_100k": judgement,
        "timings": timings,
        "training_telemetry": logs,
        "diagnosis": read(args.root / "diagnostic/summary.json"),
        "legacy_artifacts_unchanged": True,
        "legacy_artifact_count": len(inventory),
        "reserved_final_seeds_used": False,
        "retained_artifact_sha256": hashes,
        "interpretation": (
            "Main contrasts are fixed 100k on independent validation; "
            "intermediate points and difference-in-differences are sensitivity checks"
        ),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "study-summary.json", summary)
    write_json(args.output / "paired-differences.json", differences)
    steps = plan["checkpoints"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)
    colors = {"baseline": "C0", "log2": "C1", "double": "C2"}
    for c in CONDITIONS:
        axes[0].plot(
            steps,
            [curves[str(s)]["metrics"][c]["mean_score"] for s in steps],
            "o-",
            color=colors[c],
            label=c,
        )
        gains = [curves[str(s)]["own_initialization_gain"][c] for s in steps]
        means = np.array([g["mean_difference"] for g in gains])
        ci = np.array([g["learning_seed_t_ci95_df4"] for g in gains])
        axes[1].errorbar(
            steps,
            means,
            yerr=[means - ci[:, 0], ci[:, 1] - means],
            fmt="o-",
            capsize=3,
            color=colors[c],
            label=c,
        )
    for c in ("log2", "double"):
        contrasts = [curves[str(s)]["versus_baseline"][c] for s in steps]
        means = np.array([v["mean_difference"] for v in contrasts])
        ci = np.array([v["learning_seed_t_ci95_df4"] for v in contrasts])
        axes[2].errorbar(
            steps,
            means,
            yerr=[means - ci[:, 0], ci[:, 1] - means],
            fmt="o-",
            capsize=3,
            color=colors[c],
            label=c,
        )
    for axis, title, ylabel in zip(
        axes,
        ("Validation means", "Change from own initialization", "Contrast against baseline"),
        ("Mean game score", "Paired score difference (t95)", "Paired score difference (t95)"),
        strict=True,
    ):
        axis.set(title=title, xlabel="Environment steps", ylabel=ylabel)
        axis.legend(fontsize=8)
        axis.ticklabel_format(axis="x", style="sci", scilimits=(3, 3))
    axes[1].axhline(0, color="grey", linestyle="--")
    axes[2].axhline(0, color="grey", linestyle="--")
    fig.savefig(args.output / "learning-curves.png", dpi=160)
    plt.close(fig)
    diagnostic = summary["diagnosis"]
    if diagnostic.get("untrained_networks"):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
        seed_labels = list(diagnostic["untrained_networks"])
        fractions = np.array(
            [
                [
                    diagnostic["untrained_networks"][s]["performance"]["action_fractions"][a]
                    for a in ("up", "right", "down", "left")
                ]
                for s in seed_labels
            ]
        )
        bottom = np.zeros(len(seed_labels))
        for i, direction in enumerate(("up", "right", "down", "left")):
            axes[0].bar(
                np.arange(len(seed_labels)), fractions[:, i], bottom=bottom, label=direction
            )
            bottom += fractions[:, i]
        axes[0].set(
            xticks=np.arange(len(seed_labels)),
            xticklabels=[f"{int(s) // 1000000}M" for s in seed_labels],
            ylabel="Fraction of chosen actions",
            xlabel="Initialization seed",
            title="Untrained direction preference",
        )
        axes[0].legend(fontsize=8)
        values = [v["mean_score"] for v in diagnostic["all_24_fixed_priorities"].values()]
        axes[1].scatter(
            np.linspace(-0.12, 0.12, len(values)),
            values,
            label="All 24 fixed priorities",
            alpha=0.7,
        )
        nn = [diagnostic["untrained_networks"][s]["performance"]["mean_score"] for s in seed_labels]
        axes[1].scatter(
            np.linspace(0.88, 1.12, len(nn)), nn, label="5 untrained NNs", marker="x", s=65
        )
        axes[1].axhline(
            diagnostic["legal_random"]["mean_score"],
            color="grey",
            linestyle="--",
            label="Legal random",
        )
        axes[1].set(
            xticks=[0, 1],
            xticklabels=["Fixed priorities", "Random initial NNs"],
            ylabel="Diagnostic mean score (20 games)",
            title="No optimizer updates in any policy",
        )
        axes[1].legend(fontsize=8)
        fig.savefig(args.output / "initialization-diagnostics.png", dpi=160)
        plt.close(fig)
    print(
        json.dumps(
            {
                "final_metrics": final["metrics"],
                "judgement": judgement,
                "contrasts": final["versus_baseline"],
                "learning": final["own_initialization_gain"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
