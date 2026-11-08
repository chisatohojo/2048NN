"""Combine saved old/new outcomes; one fixed 50k-versus-100k primary comparison."""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from learning_2048_phase3a.model import load_extended
from learning_2048_phase3b.diagnostics import diagnose
from learning_2048_phase3b.protocol import NEW_SEEDS, OLD_SEEDS, validate, verify
from learning_2048_phase3b.statistics import decision, metrics, paired, precision_estimate
from learning_2048_phase14.model import Config
from learning_2048_phase14.protocol import sha, write_json


def records(root, plan):
    expected = list(range(81000, 81200))
    result = {}
    for seed in OLD_SEEDS + NEW_SEEDS:
        folder = (Path(plan["old_root"]) if seed in OLD_SEEDS else root) / f"seed-{seed}"
        result[seed] = {}
        for games in (50000, 100000):
            record = json.loads((folder / f"checkpoint-{games:06d}.json").read_text())
            if (
                record["games"] != games
                or record["config"] != asdict(Config(seed=seed))
                or record["model_sha256"] != sha(folder / f"game-{games:06d}.npz")
            ):
                raise AssertionError("Checkpoint identity/config mismatch")
            if [e["seed"] for e in record["episodes"]] != expected:
                raise AssertionError("Wrong common validation order/domain")
            if seed in NEW_SEEDS:
                model = load_extended(folder / f"game-{games:06d}.npz")
                if model.games != games or model.steps != record["steps"]:
                    raise AssertionError("New checkpoint counters differ")
                if games == 100000 and record["parent_sha256"] != sha(folder / "game-050000.npz"):
                    raise AssertionError("100k is not from the saved 50k series")
            result[seed][games] = record
    return result


def audit_learning(root, plan, new_records):
    segments = []
    integrity = {}
    for seed in NEW_SEEDS:
        folder = root / f"seed-{seed}"
        items = sorted(folder.glob("segment-*.json"))
        expected_start = 0
        total_steps = total_truncated = 0
        used_logs = set()
        for file in items:
            segment = json.loads(file.read_text())
            start, end = segment["start_games"], segment["end_games"]
            if start != expected_start or segment["games"] != end - start:
                raise AssertionError("Learning ranges have holes or duplicate executions")
            n = steps = 0
            log = Path(segment["log"])
            used_logs.add(log.resolve())
            with log.open(encoding="utf-8") as stream:
                for line in stream:
                    r = json.loads(line)
                    n += 1
                    if (
                        r.get("event")
                        or r["training_game"] != start + n
                        or r["seed"] != seed + start + n - 1
                        or not np.isfinite(r["td_abs_mean"])
                        or r["terminated"] == r["truncated"]
                    ):
                        raise AssertionError("Invalid learning log or abort")
                    steps += r["length"]
                    total_truncated += r["truncated"]
            if n != end - start or steps != segment["steps"]:
                raise AssertionError("Logged execution count differs")
            total_steps += steps
            expected_start = end
            segments.append(segment)
        if expected_start != 100000 or total_steps != new_records[seed][100000]["steps"]:
            raise AssertionError("New seed did not finish exactly 100k")
        if used_logs != {p.resolve() for p in folder.glob("episodes-*.jsonl")}:
            raise AssertionError("Unaccounted learning attempts exist")
        init = json.loads((folder / "initialization.json").read_text())
        expected_zero = hashlib.sha256(
            bytes(new_records[seed][50000]["raw_weight_bytes"])
        ).hexdigest()
        if (
            not init["zero_weights"]
            or init["config"] != asdict(Config(seed=seed))
            or init["weight_sha256"] != expected_zero
        ):
            raise AssertionError("Zero initialization/config differs")
        integrity[str(seed)] = {
            "learning_games": expected_start,
            "steps": total_steps,
            "truncations": total_truncated,
            "nonfinite_or_aborted": 0,
        }
    if sum(s["games"] for s in segments) != plan["maximum_learning_executions"]:
        raise AssertionError("The 500k execution budget was not met exactly")
    return segments, integrity


def analyze(root, output, plan_path):
    if output.exists():
        raise FileExistsError(output)
    plan = validate(json.loads(plan_path.read_text()))
    registration = verify(root, plan, plan_path)
    inventory = json.loads((root / "legacy-inventory.json").read_text())
    if any(sha(p) != h for p, h in inventory.items()):
        raise AssertionError("Legacy artifact changed")
    data = records(root, plan)
    cohorts = {"old_five": OLD_SEEDS, "new_five": NEW_SEEDS, "all_ten": OLD_SEEDS + NEW_SEEDS}
    summaries, contrasts, diagnostics = {}, {}, {}
    for name, seeds in cohorts.items():
        summaries[name] = {"learning_seeds": list(seeds), "checkpoints": {}}
        for games in (50000, 100000):
            episodes = [e for s in seeds for e in data[s][games]["episodes"]]
            summaries[name]["checkpoints"][str(games)] = metrics(episodes)
        contrasts[name] = {}
        for key in ("won", "score"):
            matrices = [
                np.asarray(
                    [[e[key] for e in data[s][games]["episodes"]] for s in seeds], dtype=float
                )
                for games in (50000, 100000)
            ]
            contrasts[name][key] = paired(
                matrices[1],
                matrices[0],
                resamples=plan["bootstrap_resamples"],
                seed=plan["analysis_seed"],
            )
    seed_results = {}
    for seed in OLD_SEEDS + NEW_SEEDS:
        pairs = {str(g): metrics(data[seed][g]["episodes"]) for g in (50000, 100000)}
        seed_results[str(seed)] = {
            "cohort": "old" if seed in OLD_SEEDS else "new",
            "checkpoints": pairs,
            "win_difference": pairs["100000"]["reach_rates"]["2048"]
            - pairs["50000"]["reach_rates"]["2048"],
            "score_difference": pairs["100000"]["mean_score"] - pairs["50000"]["mean_score"],
        }
        diagnostics[str(seed)] = {
            str(g): diagnose(data[seed][g]["episodes"]) for g in (50000, 100000)
        }
    segments, integrity = audit_learning(root, plan, data)
    main = contrasts["all_ten"]["won"]
    summary = {
        "base_commit": plan["base_commit"],
        "registration": registration,
        "smoke": json.loads((root / "smoke-gate.json").read_text()),
        "cohorts": summaries,
        "seed_results": seed_results,
        "primary": {k: v for k, v in main.items() if k != "paired_differences"},
        "cohort_contrasts": {
            name: {
                key: {k: v for k, v in value.items() if k != "paired_differences"}
                for key, value in group.items()
            }
            for name, group in contrasts.items()
        },
        "recommendation": decision(main, plan["practical_improvement"]),
        "practical_improvement": plan["practical_improvement"],
        "practical_gain_supported_by_primary_seed_ci": main["seed_t_ci95"][0] >= 0.05,
        "practical_gain_supported_by_both_intervals": decision(main, 0.05) == "A",
        "precision_planning": precision_estimate(
            main["paired_differences"], plan["future_precision_half_width"]
        ),
        "diagnostics": diagnostics,
        "training_integrity": integrity,
        "resources": {
            "learning_games": sum(s["games"] for s in segments),
            "learning_steps": sum(s["steps"] for s in segments),
            "training_seconds": sum(s["training_seconds"] for s in segments),
            "wall_seconds": sum(s["wall_seconds"] for s in segments),
            "peak_rss_bytes": max(s["peak_rss_bytes"] for s in segments),
            "segments": segments,
        },
        "legacy_files_verified": len(inventory),
        "legacy_artifacts_unchanged": True,
        "old_seeds_retrained": False,
        "final_sets_used": False,
        "interpretation": "Single primary pooled win-rate difference, nominal seed t95 df9; "
        "crossed bootstrap sensitivity. Old/new five-seed cohorts and all score metrics "
        "are descriptive. Reused validation does not establish final-set generalization.",
        "retained_artifact_sha256": {
            p.as_posix(): sha(p) for p in sorted(root.rglob("*")) if p.is_file()
        },
    }
    output.mkdir(parents=True)
    write_json(output / "study-summary.json", summary)
    write_json(output / "paired-differences.json", contrasts)
    write_json(output / "failure-diagnostics.json", diagnostics)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    for i, seed in enumerate(OLD_SEEDS + NEW_SEEDS):
        values = [
            100 * seed_results[str(seed)]["checkpoints"][str(g)]["reach_rates"]["2048"]
            for g in (50000, 100000)
        ]
        axes[0].plot([50000, 100000], values, color="C0" if i < 5 else "C1", alpha=0.55, marker=".")
    for name, color in (("old_five", "C0"), ("new_five", "C1"), ("all_ten", "black")):
        values = [
            100 * summaries[name]["checkpoints"][str(g)]["reach_rates"]["2048"]
            for g in (50000, 100000)
        ]
        axes[0].plot([50000, 100000], values, color=color, linewidth=2.5, label=name)
    axes[0].set(
        title="2048 reach rates: fixed learning series", xlabel="Training games", ylabel="Rate (%)"
    )
    axes[0].legend(fontsize=8)
    for i, name in enumerate(cohorts):
        result = contrasts[name]["won"]
        point = 100 * result["mean_difference"]
        seed = 100 * np.array(result["seed_t_ci95"])
        cross = 100 * np.array(result["crossed_seed_game_bootstrap_ci95"])
        axes[1].plot(cross, [i + 0.08, i + 0.08], color="C1", linewidth=2)
        axes[1].errorbar(
            point, i, xerr=[[point - seed[0]], [seed[1] - point]], fmt="o", color="C0", capsize=4
        )
    axes[1].axvline(0, color="grey", linestyle="--")
    axes[1].axvline(5, color="green", linestyle=":", label="Practical gain +5 pp")
    axes[1].plot([], [], color="C0", marker="o", label="Learning-seed t95")
    axes[1].plot([], [], color="C1", label="Crossed bootstrap 95%")
    axes[1].set(
        yticks=range(3),
        yticklabels=list(cohorts),
        title="100k minus 50k",
        xlabel="Percentage points",
    )
    axes[1].legend(fontsize=8)
    fig.savefig(output / "win-rate-comparison.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 4.5), constrained_layout=True)
    values = []
    labels = []
    for name, seeds in cohorts.items():
        for g in (50000, 100000):
            values.append([e["score"] for s in seeds for e in data[s][g]["episodes"]])
            labels.append(name + "\n" + str(g // 1000) + "k")
    ax.boxplot(values, tick_labels=labels, showmeans=True)
    ax.set(
        title="Validation score distributions (models share 200 game seeds)", ylabel="Game score"
    )
    fig.savefig(output / "score-distributions.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    tiles = sorted(
        {
            int(t)
            for d in diagnostics.values()
            for g in ("50000", "100000")
            for t in d[g]["failed_max_tile_counts"]
        }
    )
    for ax, g in zip(axes, ("50000", "100000"), strict=True):
        bottom = np.zeros(10)
        for tile in tiles:
            counts = np.array(
                [
                    diagnostics[str(s)][g]["failed_max_tile_counts"].get(str(tile), 0)
                    for s in OLD_SEEDS + NEW_SEEDS
                ]
            )
            ax.bar(range(10), counts, bottom=bottom, label=str(tile))
            bottom += counts
        ax.set(
            title=g + " games: maximum tile at completed failure",
            ylabel="Failed games",
            xticks=range(10),
            xticklabels=[f"O{i + 1}" for i in range(5)] + [f"N{i + 1}" for i in range(5)],
        )
        ax.legend(title="Tile", fontsize=7)
    fig.savefig(output / "failure-max-tiles.png", dpi=160)
    plt.close(fig)
    print(
        json.dumps(
            {
                "primary": summary["primary"],
                "recommendation": summary["recommendation"],
                "cohorts": summaries,
                "resources": {k: v for k, v in summary["resources"].items() if k != "segments"},
            },
            indent=2,
        )
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/phase3b"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/phase3b"))
    parser.add_argument("--plan", type=Path, default=Path("configs/phase3b-plan.json"))
    args = parser.parse_args()
    analyze(args.root, args.output, args.plan)


if __name__ == "__main__":
    main()
