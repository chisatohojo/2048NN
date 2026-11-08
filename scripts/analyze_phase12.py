"""Paired checkpoint effects, uncertainty, distributions and exportable study figures."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from learning_2048.training.runtime import write_json  # noqa: E402
from learning_2048_phase12.statistics import episode_metrics, paired_scores  # noqa: E402


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def scores(result, seeds):
    if [e["seed"] for e in result["episodes"]] != seeds:
        raise ValueError("Paired game-seed ordering mismatch")
    return [e["score"] for e in result["episodes"]]


def compact(effect):
    return {key: value for key, value in effect.items() if key != "paired_differences"}


def pooled(results):
    episodes = [e for result in results for e in result["episodes"]]
    # Only descriptive pooled metrics; CIs always use the paired two-factor matrices.
    result = {
        "episodes": episodes,
        "summary": {
            "invalid_fraction": sum(e["invalid_moves"] for e in episodes)
            / sum(e["length"] for e in episodes),
            "truncation_rate": sum(e["truncated"] for e in episodes) / len(episodes),
        },
    }
    return episode_metrics(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/phase12"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/phase12"))
    args = parser.parse_args()
    registration = read(args.root / "preregistered.json")
    plan = registration["plan"]
    if not (args.root / "final/completed.json").exists():
        raise ValueError("All once-only final evaluations must complete before analysis")
    args.output.mkdir(parents=True, exist_ok=True)
    inventory = read(args.root / "legacy-inventory.json")
    if not all(
        hashlib.sha256(Path(p).read_bytes()).hexdigest() == sha for p, sha in inventory.items()
    ):
        raise ValueError("An existing phase artifact changed")
    kwargs = {"resamples": plan["bootstrap_resamples"], "seed": plan["analysis_seed"]}
    validation_seeds = list(
        range(plan["validation_start"], plan["validation_start"] + plan["validation_games"])
    )
    final_seeds = list(range(plan["final_start"], plan["final_start"] + plan["final_games"]))
    validation, all_deltas = {}, {}
    for step in plan["checkpoints"]:
        records = [
            read(args.root / f"seed-{seed}/validation-{step:09d}.json")
            for seed in plan["training_seeds"]
        ]
        matrices = {
            role: [scores(record[role], validation_seeds) for record in records]
            for role in ("B", "C", "D")
        }
        effect = paired_scores(matrices["C"], matrices["B"], **kwargs)
        control = paired_scores(matrices["D"], matrices["B"], **kwargs)
        if np.any(control["paired_differences"]):
            raise ValueError("Disabled-update control drifted")
        validation[str(step)] = {
            "metrics": {
                "A": records[0]["A"]["metrics"],
                **{role: pooled([record[role] for record in records]) for role in ("B", "C", "D")},
            },
            "per_learning_seed": {
                str(seed): {role: record[role]["metrics"] for role in ("B", "C", "D")}
                for seed, record in zip(plan["training_seeds"], records, strict=True)
            },
            "C_minus_B": compact(effect),
            "D_minus_B": compact(control),
        }
        all_deltas[f"validation-{step}"] = effect
    roles = ("B", "C_fixed", "D", "C_selected")
    final_records = {
        role: [read(args.root / f"final/{seed}-{role}.json") for seed in plan["training_seeds"]]
        for role in roles
    }
    matrices = {
        role: [scores(record, final_seeds) for record in records]
        for role, records in final_records.items()
    }
    final_effects = {
        "C_fixed_minus_B": paired_scores(matrices["C_fixed"], matrices["B"], **kwargs),
        "C_selected_minus_B": paired_scores(matrices["C_selected"], matrices["B"], **kwargs),
        "D_minus_B": paired_scores(matrices["D"], matrices["B"], **kwargs),
    }
    if np.any(final_effects["D_minus_B"]["paired_differences"]):
        raise ValueError("Final frozen control must match its exact initialization")
    a = read(args.root / "final/A.json")
    final_metrics = {
        "A": a["metrics"],
        **{role: pooled(records) for role, records in final_records.items()},
    }
    timings = [read(args.root / f"seed-{seed}/summary.json") for seed in plan["training_seeds"]]
    hashes = {
        p.as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(args.root.rglob("*"))
        if p.is_file()
    }
    summary = {
        "base_commit": "b97628f",
        "preregistered": registration,
        "validation": validation,
        "final_metrics": final_metrics,
        "between_learning_seed_score_std": {
            role: float(np.std([r["metrics"]["mean_score"] for r in records], ddof=1))
            for role, records in final_records.items()
        },
        "final_effects": {k: compact(v) for k, v in final_effects.items()},
        "final_per_learning_seed": {
            str(seed): {role: records[i]["metrics"] for role, records in final_records.items()}
            for i, seed in enumerate(plan["training_seeds"])
        },
        "selected_models": read(args.root / "final/sealed-selection.json"),
        "timings": timings,
        "total_C_learning_steps": sum(t["steps_per_arm"] for t in timings),
        "total_D_frozen_exposure_steps": sum(t["steps_per_arm"] for t in timings),
        "legacy_artifacts_unchanged": True,
        "legacy_artifact_count": len(inventory),
        "retained_artifact_sha256": hashes,
        "ci_notes": {
            "primary": "t95 on five learning-seed paired game means; fixed game set",
            "sensitivity": (
                "paired crossed bootstrap resamples learning rows and "
                "shared game columns independently"
            ),
            "limitations": (
                "Five learning seeds; no exact coverage guarantee; "
                "secondary checkpoint comparisons exploratory"
            ),
        },
    }
    write_json(args.output / "study-summary.json", summary)
    write_json(args.output / "paired-score-differences.json", {**all_deltas, **final_effects})
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    steps = plan["checkpoints"]
    means = [validation[str(step)]["C_minus_B"]["mean_difference"] for step in steps]
    intervals = np.array(
        [validation[str(step)]["C_minus_B"]["learning_seed_t_ci95_df4"] for step in steps]
    )
    for i, seed in enumerate(plan["training_seeds"]):
        axes[0].plot(
            steps,
            [validation[str(step)]["C_minus_B"]["learning_seed_means"][i] for step in steps],
            alpha=0.45,
            linewidth=1,
            label=f"seed {seed}",
        )
    axes[0].errorbar(
        steps,
        means,
        yerr=np.array([means - intervals[:, 0], intervals[:, 1] - means]),
        fmt="o-k",
        capsize=4,
        linewidth=2,
        label="mean + seed-level t95 CI",
    )
    axes[0].axhline(0, color="grey", linestyle="--")
    axes[0].set(
        xlabel="Training steps",
        ylabel="Paired score change C - B",
        title="Validation: learning beyond initialization",
    )
    axes[0].legend(fontsize=6)
    for role, values in [
        ("A legal random", scores(a, final_seeds)),
        ("B initial NN (= D)", np.ravel(matrices["B"])),
        ("C fixed 50k", np.ravel(matrices["C_fixed"])),
    ]:
        values = np.sort(values)
        axes[1].step(values, np.arange(1, len(values) + 1) / len(values), where="post", label=role)
    axes[1].set(
        xlabel="Game score",
        ylabel="Empirical cumulative fraction",
        title="Once-only final score distributions",
    )
    axes[1].legend(fontsize=8)
    figure.savefig(args.output / "learning-contribution.png", dpi=160)
    plt.close(figure)
    print(
        json.dumps(
            {"metrics": final_metrics, "primary_effect": compact(final_effects["C_fixed_minus_B"])},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
