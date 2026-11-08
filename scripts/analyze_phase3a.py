"""Fixed 50k/75k/100k validation comparison with separate seed/game uncertainty."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from learning_2048_phase3a.experiment import weight_hash
from learning_2048_phase3a.model import load_extended
from learning_2048_phase3a.protocol import validate_plan, verify_registration
from learning_2048_phase12.statistics import paired_scores
from learning_2048_phase13.protocol import t4_quantile
from learning_2048_phase14.model import Config
from learning_2048_phase14.protocol import sha, write_json


def metrics(episodes):
    scores = np.asarray([e["score"] for e in episodes], dtype=float)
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
            for t in (512, 1024, 2048)
        },
        "truncation_rate": float(np.mean([e["truncated"] for e in episodes])),
        "mean_length": float(np.mean([e["length"] for e in episodes])),
    }


def contrast(after, before, plan, *, primary):
    result = paired_scores(
        after, before, resamples=plan["bootstrap_resamples"], seed=plan["analysis_seed"]
    )
    means = np.asarray(result["learning_seed_means"])
    half = t4_quantile(1 - 0.05 / (2 * (2 if primary else 1))) * means.std(ddof=1) / np.sqrt(5)
    result["adjusted_seed_t95"] = [float(means.mean() - half), float(means.mean() + half)]
    result["family_size"] = 2 if primary else 1
    result["positive_seed_count"] = int((means > 0).sum())
    result["negative_seed_count"] = int((means < 0).sum())
    result["positive_supported"] = bool(primary and result["adjusted_seed_t95"][0] > 0)
    return result


def analyze(root, output, plan_path):
    if output.exists():
        raise FileExistsError(output)
    plan = validate_plan(json.loads(plan_path.read_text()))
    registration = verify_registration(root, plan, plan_path)
    inventory = json.loads((root / "legacy-inventory.json").read_text())
    if any(sha(path) != checksum for path, checksum in inventory.items()):
        raise AssertionError("Legacy artifact changed")
    game_seeds = list(range(plan["validation_seeds"][0], plan["validation_seeds"][1] + 1))
    curves, paired, matrices, win_matrices, records_by_game = {}, {}, {}, {}, {}
    for game in plan["checkpoints"]:
        rows, win_rows, all_episodes, records = [], [], [], []
        for seed in plan["training_seeds"]:
            folder = root / f"seed-{seed}"
            path = folder / f"game-{game:06d}.npz"
            model = load_extended(path)
            record = json.loads((folder / f"checkpoint-{game:06d}.json").read_text())
            if (
                model.config != Config(seed=seed)
                or model.games != game
                or weight_hash(model) != record["weight_sha256"]
            ):
                raise AssertionError("Training conditions/model identity changed")
            parent = (
                registration["sources"][str(seed)]["model_sha256"]
                if game == 50000
                else sha(folder / f"game-{game - 25000:06d}.npz")
            )
            if record["parent_sha256"] != parent:
                raise AssertionError("Checkpoint ancestry changed")
            if game == 50000 and sha(path) != parent:
                raise AssertionError("50k copy differs from legacy source")
            episodes = record["episodes"]
            if [e["seed"] for e in episodes] != game_seeds:
                raise ValueError("Wrong validation seed order/domain")
            rows.append([e["score"] for e in episodes])
            win_rows.append([float(e["won"]) for e in episodes])
            all_episodes.extend(episodes)
            records.append(record)
        matrix, win_matrix = np.asarray(rows), np.asarray(win_rows)
        matrices[game], win_matrices[game], records_by_game[game] = matrix, win_matrix, records
        curves[str(game)] = {
            "metrics": metrics(all_episodes),
            "seed_mean_scores": matrix.mean(1).tolist(),
            "seed_median_scores": np.median(matrix, axis=1).tolist(),
            "seed_win_rates": win_matrix.mean(1).tolist(),
            "seed_mean_score_std": float(matrix.mean(1).std(ddof=1)),
            "seed_win_rate_std": float(win_matrix.mean(1).std(ddof=1)),
            "model_bytes": [r["model_bytes"] for r in records],
            "raw_weight_bytes": records[0]["raw_weight_bytes"],
            "steps": [r["steps"] for r in records],
            "updates": [r["updates"] for r in records],
        }
        if game > 50000:
            paired[str(game)] = {
                "score": contrast(matrix, matrices[50000], plan, primary=game == 100000),
                "won": contrast(win_matrix, win_matrices[50000], plan, primary=game == 100000),
            }
    segments, integrity = [], {}
    for seed in plan["training_seeds"]:
        folder = root / f"seed-{seed}"
        total_games = total_steps = truncations = 0
        for start, end in ((50000, 75000), (75000, 100000)):
            segment = json.loads((folder / f"segment-{start:06d}-{end:06d}.json").read_text())
            segments.append(segment)
            if segment["games"] != 25000:
                raise AssertionError("Incomplete segment")
            n = steps = 0
            with Path(segment["log"]).open(encoding="utf-8") as stream:
                for line in stream:
                    r = json.loads(line)
                    n += 1
                    if (
                        r.get("event")
                        or r["training_game"] != start + n
                        or not np.isfinite(r["td_abs_mean"])
                    ):
                        raise AssertionError("Training log sequence/nonfinite/abort error")
                    steps += r["length"]
                    truncations += r["truncated"]
            if n != 25000 or steps != segment["steps"] or steps != segment["updates"]:
                raise AssertionError("Logged progress differs from segment")
            total_games += n
            total_steps += steps
        first, last = (
            records_by_game[50000][plan["training_seeds"].index(seed)],
            records_by_game[100000][plan["training_seeds"].index(seed)],
        )
        if last["steps"] - first["steps"] != total_steps:
            raise AssertionError("Restored total step counter differs")
        integrity[str(seed)] = {
            "additional_games": total_games,
            "additional_steps": total_steps,
            "truncations": truncations,
            "nonfinite_or_aborted": 0,
        }
    final = paired["100000"]
    summary = {
        "base_commit": plan["base_commit"],
        "registration": registration,
        "smoke": json.loads((root / "smoke-gate.json").read_text()),
        "curves": curves,
        "primary_100k_minus_50k": {
            k: {n: v for n, v in value.items() if n != "paired_differences"}
            for k, value in final.items()
        },
        "intermediate_75k_minus_50k": {
            k: {n: v for n, v in value.items() if n != "paired_differences"}
            for k, value in paired["75000"].items()
        },
        "resources": {
            "additional_games": sum(s["games"] for s in segments),
            "additional_steps": sum(s["steps"] for s in segments),
            "training_seconds": sum(s["training_seconds"] for s in segments),
            "wall_seconds": sum(s["wall_seconds"] for s in segments),
            "peak_rss_bytes": max(s["peak_rss_bytes"] for s in segments),
            "segments": segments,
        },
        "training_integrity": integrity,
        "legacy_files_verified": len(inventory),
        "legacy_artifacts_unchanged": True,
        "final_sets_used": False,
        "uncertainty": "5 independent learning seeds, 200 shared validation games. "
        "Nominal t95 df4 and crossed bootstrap; two co-primary 100k-vs-50k endpoints "
        "use Bonferroni familywise 95% t intervals. 75k is descriptive. No checkpoint selection.",
        "retained_artifact_sha256": {
            p.as_posix(): sha(p) for p in sorted(root.rglob("*")) if p.is_file()
        },
    }
    output.mkdir(parents=True)
    write_json(output / "study-summary.json", summary)
    write_json(output / "paired-differences.json", paired)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    games = np.asarray(plan["checkpoints"])
    for ax, values, title, label in (
        (
            axes[0, 0],
            np.array([curves[str(g)]["seed_mean_scores"] for g in games]),
            "Mean validation score",
            "Game score",
        ),
        (
            axes[0, 1],
            100 * np.array([curves[str(g)]["seed_win_rates"] for g in games]),
            "2048 reach rate",
            "Rate (%)",
        ),
    ):
        for i, seed in enumerate(plan["training_seeds"]):
            ax.plot(games, values[:, i], alpha=0.6, marker=".", label=f"{seed // 1000000}M")
        ax.errorbar(
            games,
            values.mean(1),
            yerr=t4_quantile(0.975) * values.std(1, ddof=1) / np.sqrt(5),
            color="black",
            marker="o",
            label="Mean + nominal seed t95",
        )
        ax.set(title=title, ylabel=label)
        ax.legend(fontsize=7)
    for ax, key, multiplier in ((axes[1, 0], "score", 1), (axes[1, 1], "won", 100)):
        values = [paired[str(g)][key] for g in games[1:]]
        means = multiplier * np.array([v["mean_difference"] for v in values])
        bounds = multiplier * np.array([v["adjusted_seed_t95"] for v in values])
        ax.errorbar(games[1:], means, yerr=[means - bounds[:, 0], bounds[:, 1] - means], marker="o")
        ax.axhline(0, color="grey", linestyle="--")
        ax.set(
            title=f"Paired {key} change versus 50k",
            ylabel="Score difference" if key == "score" else "Percentage point difference",
        )
    for ax in axes.ravel():
        ax.set_xlabel("Training games per seed")
    fig.savefig(output / "continuation-curves.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    ax.boxplot(
        [matrices[g].ravel() for g in games], tick_labels=["50k", "75k", "100k"], showmeans=True
    )
    ax.set(
        title="Shared validation score distributions (5 models x 200 games)", ylabel="Game score"
    )
    fig.savefig(output / "score-distributions.png", dpi=160)
    plt.close(fig)
    print(
        json.dumps(
            {
                "curves": curves,
                "contrasts": summary["primary_100k_minus_50k"],
                "resources": {k: v for k, v in summary["resources"].items() if k != "segments"},
            },
            indent=2,
        )
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/phase3a"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/phase3a"))
    parser.add_argument("--plan", type=Path, default=Path("configs/phase3a-plan.json"))
    args = parser.parse_args()
    analyze(args.root, args.output, args.plan)


if __name__ == "__main__":
    main()
