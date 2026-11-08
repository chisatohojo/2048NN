"""Paired learning effects and curves; validation only, no final-set evaluation."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from learning_2048_phase12.statistics import paired_scores
from learning_2048_phase14.protocol import provenance, sha, write_json


def metrics(episodes):
    scores = np.asarray([e["score"] for e in episodes], dtype=float)
    lengths = np.asarray([e["length"] for e in episodes], dtype=float)
    return {
        "games": len(episodes),
        "mean_score": float(scores.mean()),
        "median_score": float(np.median(scores)),
        "score_std": float(scores.std(ddof=1)),
        "score_quantiles": dict(
            zip(
                ("p05", "p25", "p50", "p75", "p95"),
                np.quantile(scores, [0.05, 0.25, 0.5, 0.75, 0.95]).tolist(),
                strict=True,
            )
        ),
        "max_tile": max(e["max_tile"] for e in episodes),
        "reach_rates": {
            str(t): float(np.mean([e["max_tile"] >= t for e in episodes]))
            for t in [256, 512, 1024, 2048]
        },
        "mean_length": float(lengths.mean()),
        "truncation_rate": float(np.mean([e["truncated"] for e in episodes])),
    }


def analyze(root, output):
    if output.exists():
        raise FileExistsError(output)
    plan = json.loads((root / "preregistered.json").read_text())["plan"]
    frozen = json.loads((root / "preregistered.json").read_text())
    if frozen["runtime"] != provenance() or frozen["plan_sha256"] != sha(
        "configs/phase14-plan.json"
    ):
        raise ValueError("Source or protocol changed")
    inventory = json.loads((root / "legacy-inventory.json").read_text())
    if any(sha(p) != h for p, h in inventory.items()):
        raise ValueError("Legacy artifact changed")
    reference = root / "references"
    random = json.loads((reference / "legal-random.json").read_text())
    zero = json.loads((reference / "zero-network.json").read_text())
    game_seeds = list(range(plan["validation_seeds"][0], plan["validation_seeds"][1] + 1))
    if [e["seed"] for e in zero] != game_seeds:
        raise ValueError("Wrong validation game domain")
    zero_scores = np.tile([e["score"] for e in zero], (5, 1))
    random_scores = np.tile([e["score"] for e in random], (5, 1))
    dqn_records = [json.loads(p.read_text()) for p in sorted(reference.glob("dqn-*.json"))]
    if len(dqn_records) != 5:
        raise ValueError("All five historical DQN references are required")
    dqn_episodes = [e for r in dqn_records for e in r["result"]["episodes"]]
    curves, pairs = {}, {}
    for game in plan["checkpoints"]:
        rows, all_episodes, records = [], [], []
        for seed in plan["training_seeds"]:
            folder = root / f"seed-{seed}"
            path = folder / f"checkpoint-{game:06d}.json"
            record = json.loads(path.read_text())
            if record["model_sha256"] != sha(folder / f"game-{game:06d}.npz"):
                raise ValueError("Model checksum mismatch")
            episodes = record["episodes"]
            if [e["seed"] for e in episodes] != game_seeds:
                raise ValueError("Evaluation game order differs")
            all_episodes.extend(episodes)
            rows.append([e["score"] for e in episodes])
            records.append(record)
        matrix = np.asarray(rows)
        if game == 0 and not np.array_equal(matrix, zero_scores):
            raise ValueError("B and C must start at the same zero weights and policy")
        effect = paired_scores(
            matrix, zero_scores, resamples=plan["bootstrap_resamples"], seed=plan["analysis_seed"]
        )
        versus_random = paired_scores(
            matrix, random_scores, resamples=plan["bootstrap_resamples"], seed=plan["analysis_seed"]
        )
        win_matrix = np.array([[e["won"] for e in r["episodes"]] for r in records], dtype=float)
        win_effect = paired_scores(
            win_matrix,
            np.zeros_like(win_matrix),
            resamples=plan["bootstrap_resamples"],
            seed=plan["analysis_seed"],
        )
        seed_means = matrix.mean(1)
        seed_wins = win_matrix.mean(1)
        pairs[str(game)] = {
            "scores_minus_zero": effect,
            "scores_minus_random": versus_random,
            "win_rate_minus_zero": win_effect,
        }
        curves[str(game)] = {
            "metrics": metrics(all_episodes),
            "per_seed_mean_scores": seed_means.tolist(),
            "seed_mean_sample_std": float(seed_means.std(ddof=1)),
            "per_seed_win_rates": seed_wins.tolist(),
            "steps_per_seed": [r["steps"] for r in records],
            "updates_per_seed": [r["updates"] for r in records],
            "compressed_model_bytes": [r["model_bytes"] for r in records],
            "raw_weight_bytes": records[0]["raw_weight_bytes"],
            "score_gain": {k: v for k, v in effect.items() if k != "paired_differences"},
        }
    segments = [json.loads(p.read_text()) for p in sorted(root.glob("seed-*/segment-*.json"))]
    if sum(s["games"] for s in segments) != 250000:
        raise ValueError("All five 50k trainings must finish")
    final = curves[str(plan["primary_games"])]
    summary = {
        "base_commit": plan["base_commit"],
        "registration": frozen,
        "smoke": json.loads((root / "smoke-gate.json").read_text()),
        "curve": curves,
        "references": {
            "legal_random": metrics(random),
            "zero_network": metrics(zero),
            "dqn": metrics(dqn_episodes),
            "dqn_per_learning_seed": [
                r["result"]["summary"]["mean_score"]
                if "mean_score" in r["result"]["summary"]
                else np.mean([e["score"] for e in r["result"]["episodes"]])
                for r in dqn_records
            ],
            "dqn_model_sha256": {r["model"]: r["sha256"] for r in dqn_records},
        },
        "resources": {
            "training_games": sum(s["games"] for s in segments),
            "training_steps": sum(s["steps"] for s in segments),
            "weight_updates": sum(s["updates"] for s in segments),
            "training_seconds": sum(s["training_seconds"] for s in segments),
            "wall_seconds": sum(s["wall_seconds"] for s in segments),
            "peak_rss_bytes": max(s["peak_rss_bytes"] for s in segments),
            "segments": segments,
        },
        "positive_learning_seed_count": int(
            (np.asarray(final["score_gain"]["learning_seed_means"]) > 0).sum()
        ),
        "positive_learning_supported_by_seed_t95": final["score_gain"]["learning_seed_t_ci95_df4"][
            0
        ]
        > 0,
        "legacy_hash_count": len(inventory),
        "legacy_hashes_unchanged": True,
        "reserved_final_used": False,
        "uncertainty": "Primary: fixed 50k C-B score contrast. Five independent learning seeds; "
        "shared validation games. Score/win intervals are marginal 95%, "
        "not simultaneous. DQN uses a different training budget and is contextual only.",
        "retained_artifact_sha256": {
            p.as_posix(): sha(p) for p in sorted(root.rglob("*")) if p.is_file()
        },
    }
    output.mkdir(parents=True)
    write_json(output / "study-summary.json", summary)
    write_json(output / "paired-differences.json", pairs)
    steps = np.array(plan["checkpoints"])
    seed_scores = np.array([curves[str(s)]["per_seed_mean_scores"] for s in steps])
    seed_wins = np.array([curves[str(s)]["per_seed_win_rates"] for s in steps])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), constrained_layout=True)
    for i, seed in enumerate(plan["training_seeds"]):
        label = f"{seed // 1000000}M"
        axes[0].plot(steps, seed_scores[:, i], alpha=0.6, label=label)
        axes[1].plot(steps, seed_wins[:, i] * 100, alpha=0.6, label=label)
    for ax, values in zip(axes[:2], (seed_scores, seed_wins * 100), strict=True):
        means = values.mean(1)
        half = 2.776445105 * values.std(1, ddof=1) / np.sqrt(5)
        ax.errorbar(steps, means, yerr=half, color="black", marker="o", label="Mean + t95")
        ax.legend(fontsize=7)
    axes[0].axhline(
        summary["references"]["zero_network"]["mean_score"],
        color="grey",
        linestyle="--",
        label="Zero network",
    )
    axes[0].set(title="Validation learning curves", ylabel="Mean game score")
    axes[1].set(title="2048 reach rate", ylabel="Win rate (%)", ylim=(-5, 105))
    gains = [curves[str(s)]["score_gain"] for s in steps]
    means = np.array([g["mean_difference"] for g in gains])
    lower = np.array([g["learning_seed_t_ci95_df4"][0] for g in gains])
    upper = np.array([g["learning_seed_t_ci95_df4"][1] for g in gains])
    axes[2].errorbar(steps, means, yerr=[means - lower, upper - means], marker="o")
    axes[2].axhline(0, color="grey", linestyle="--")
    axes[2].set(title="Paired gain over own initialization", ylabel="Score difference (seed t95)")
    for ax in axes:
        ax.set_xlabel("Training games per seed")
    fig.savefig(output / "learning-curves.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    trained = [
        e["score"]
        for seed in plan["training_seeds"]
        for e in json.loads((root / f"seed-{seed}/checkpoint-050000.json").read_text())["episodes"]
    ]
    ax.boxplot(
        [
            [e["score"] for e in random],
            [e["score"] for e in zero],
            trained,
            [e["score"] for e in dqn_episodes],
        ],
        tick_labels=["A: Legal random", "B: Zero N-tuple", "C: TD 50k", "D: DQN reference"],
        showmeans=True,
    )
    ax.set(title="Common validation seeds (C/D pool 5 models; A/B 50 games)", ylabel="Game score")
    fig.savefig(output / "score-distributions.png", dpi=160)
    plt.close(fig)
    print(
        json.dumps(
            {
                "final": final,
                "references": summary["references"],
                "resources": {k: v for k, v in summary["resources"].items() if k != "segments"},
            },
            indent=2,
        )
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/phase14"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/phase14"))
    args = parser.parse_args()
    analyze(args.root, args.output)


if __name__ == "__main__":
    main()
