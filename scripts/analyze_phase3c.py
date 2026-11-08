"""Audit one million fixed learning games and two adjusted 50k comparisons."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from learning_2048_phase3b.statistics import metrics
from learning_2048_phase3c.model import Config, TraceTuple
from learning_2048_phase3c.protocol import baseline_folder, validate, verify
from learning_2048_phase3c.statistics import contrast, verdict
from learning_2048_phase14.model import Config as OldConfig
from learning_2048_phase14.protocol import sha, write_json


def baseline_records(plan):
    records = {}
    for seed in plan["training_seeds"]:
        folder = baseline_folder(seed)
        record = json.loads((folder / "checkpoint-050000.json").read_text())
        if (
            record["model_sha256"] != sha(folder / "game-050000.npz")
            or record["config"] != asdict(OldConfig(seed=seed))
            or record["games"] != 50000
        ):
            raise AssertionError("Protected TD(0) checkpoint differs")
        if [e["seed"] for e in record["episodes"]] != list(range(81000, 81200)):
            raise AssertionError("Baseline validation domain differs")
        records[seed] = record
    return records


def audit(root, plan):
    results, segments, integrity, weights = {}, [], {}, {}
    expected_seeds = list(range(81000, 81200))
    for lam in plan["lambdas"]:
        arm = results[str(lam)] = {}
        for seed in plan["training_seeds"]:
            folder = root / f"lambda-{lam}" / f"seed-{seed}"
            arm[seed] = {}
            start = 0
            previous_steps = previous_writes = 0
            for end in plan["checkpoints"]:
                path = folder / f"game-{end:06d}.npz"
                record = json.loads((folder / f"checkpoint-{end:06d}.json").read_text())
                model = TraceTuple.load(path)
                if (
                    model.config != Config(seed=seed, lam=lam)
                    or model.games != end
                    or record["model_sha256"] != sha(path)
                    or record["config"] != asdict(model.config)
                    or model.steps != record["steps"]
                    or model.updates != record["updates"]
                    or model.feature_writes != record["feature_writes"]
                ):
                    raise AssertionError("New model identity/config/counters differ")
                expected_parent = (
                    sha(folder / f"game-{start:06d}.npz") if start else "zero-initialized"
                )
                if record["parent_sha256"] != expected_parent:
                    raise AssertionError("Learning lineage broken")
                if [e["seed"] for e in record["episodes"]] != expected_seeds:
                    raise AssertionError("Validation domain differs")
                segment = json.loads((folder / f"segment-{start:06d}-{end:06d}.json").read_text())
                n = steps = writes = truncations = 0
                max_td = 0.0
                with Path(segment["log"]).open(encoding="utf-8") as stream:
                    for line in stream:
                        e = json.loads(line)
                        n += 1
                        length = e["length"]
                        expected_writes = (
                            17 * (32 * length - 496)
                            if length >= 32
                            else 17 * length * (length + 1) // 2
                        )
                        if (
                            e.get("event")
                            or e["training_game"] != start + n
                            or e["seed"] != seed + start + n - 1
                            or e["feature_writes"] != expected_writes
                            or not np.isfinite(e["td_abs_mean"])
                            or e["terminated"] == e["truncated"]
                        ):
                            raise AssertionError("Invalid/aborted learning execution")
                        steps += length
                        writes += e["feature_writes"]
                        truncations += e["truncated"]
                        max_td = max(max_td, e["td_abs_mean"])
                if (
                    n != end - start
                    or segment["games"] != n
                    or segment["steps"] != steps
                    or segment["updates"] != steps
                    or segment["feature_writes"] != writes
                    or model.steps != previous_steps + steps
                    or model.feature_writes != previous_writes + writes
                ):
                    raise AssertionError("Learning budget/counters differ")
                integrity[f"{lam}/{seed}/{end}"] = {
                    "games": n,
                    "truncated": truncations,
                    "max_episode_mean_abs_td": max_td,
                    "finite": True,
                }
                weights[f"{lam}/{seed}/{end}"] = {
                    "model_bytes": path.stat().st_size,
                    "raw_weight_bytes": model.weights.nbytes,
                    "max_abs_weight": float(np.max(np.abs(model.weights))),
                }
                segments.append(segment)
                arm[seed][end] = record
                start, previous_steps, previous_writes = end, model.steps, model.feature_writes
    if sum(s["games"] for s in segments) != 1000000:
        raise AssertionError("Expected exactly the fixed million main learning games")
    logs = {Path(s["log"]).resolve() for s in segments}
    if logs != {p.resolve() for p in root.glob("lambda-*/seed-*/episodes-*.jsonl")}:
        raise AssertionError("Unaccounted learning attempts retained; do not silently ignore")
    return results, segments, integrity, weights


def analyze(root, output):
    if output.exists():
        raise FileExistsError(output)
    plan = validate(json.loads(Path("configs/phase3c-plan.json").read_text()))
    registration = verify(root, plan)
    base = baseline_records(plan)
    data, segments, integrity, sizes = audit(root, plan)
    summaries = {"0.0": {"50000": metrics([e for s in base.values() for e in s["episodes"]])}}
    seed_metrics, comparisons = {}, {}
    for seed in plan["training_seeds"]:
        seed_metrics[str(seed)] = {"0.0": {"50000": metrics(base[seed]["episodes"])}}
    for lam in plan["lambdas"]:
        key = str(lam)
        summaries[key] = {}
        for games in plan["checkpoints"]:
            summaries[key][str(games)] = metrics(
                [e for seed in plan["training_seeds"] for e in data[key][seed][games]["episodes"]]
            )
        for seed in plan["training_seeds"]:
            seed_metrics[str(seed)][key] = {
                str(g): metrics(data[key][seed][g]["episodes"]) for g in plan["checkpoints"]
            }
        comparisons[key] = {}
        for metric in ("won", "score"):
            before = [[e[metric] for e in base[s]["episodes"]] for s in plan["training_seeds"]]
            after = [
                [e[metric] for e in data[key][s][50000]["episodes"]] for s in plan["training_seeds"]
            ]
            comparisons[key][metric] = contrast(
                after, before, resamples=plan["bootstrap_resamples"], seed=plan["analysis_seed"]
            )
    by_arm = {
        str(lam): {
            "learning_games": sum(s["games"] for s in segments if s["lambda"] == lam),
            "training_seconds": sum(s["training_seconds"] for s in segments if s["lambda"] == lam),
            "wall_seconds": sum(s["wall_seconds"] for s in segments if s["lambda"] == lam),
            "steps": sum(s["steps"] for s in segments if s["lambda"] == lam),
            "td_updates": sum(s["updates"] for s in segments if s["lambda"] == lam),
            "feature_writes": sum(s["feature_writes"] for s in segments if s["lambda"] == lam),
            "peak_rss_bytes": max(s["peak_rss_bytes"] for s in segments if s["lambda"] == lam),
        }
        for lam in plan["lambdas"]
    }
    compact = {
        arm: {
            m: {k: v for k, v in result.items() if k != "paired_differences"}
            for m, result in group.items()
        }
        for arm, group in comparisons.items()
    }
    summary = {
        "base_commit": "9a5ff00",
        "plan": plan,
        "summaries": summaries,
        "seed_metrics": seed_metrics,
        "comparisons": compact,
        "verdicts": {arm: verdict(group["won"]) for arm, group in comparisons.items()},
        "resources": by_arm,
        "segments": segments,
        "learning_integrity": integrity,
        "model_sizes_and_finiteness": sizes,
        "smoke": json.loads((root / "smoke-gate.json").read_text()),
        "pilot": json.loads((root / "pilot-gate.json").read_text()),
        "legacy_files_sha256_verified": len(registration["legacy_sha256"]),
        "td0_main_learning_games": 0,
        "final_sets_used": False,
        "interpretation": "Two fixed 50k contrasts, familywise alpha .05 Bonferroni intervals. "
        "Ten learning seeds are independent units; 200 shared games are not 200 learning runs. "
        "Age-truncated H32 accumulating traces, not untruncated/true-online TD(lambda). "
        "Reused validation, exploratory; no final-set generalization claim.",
        "retained_sha256": {p.as_posix(): sha(p) for p in sorted(root.rglob("*")) if p.is_file()},
    }
    output.mkdir(parents=True)
    write_json(output / "study-summary.json", summary)
    write_json(output / "paired-differences.json", comparisons)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for color, key in enumerate(("0.5", "0.8")):
        games = plan["checkpoints"]
        for seed in plan["training_seeds"]:
            values = seed_metrics[str(seed)][key]
            axes[0].plot(
                games,
                [100 * values[str(g)]["reach_rates"]["2048"] for g in games],
                color=f"C{color}",
                alpha=0.16,
                linewidth=0.8,
            )
            axes[1].plot(
                games,
                [values[str(g)]["mean_score"] for g in games],
                color=f"C{color}",
                alpha=0.16,
                linewidth=0.8,
            )
        axes[0].plot(
            games,
            [100 * summaries[key][str(g)]["reach_rates"]["2048"] for g in games],
            marker="o",
            color=f"C{color}",
            label=f"lambda={key}, H=32",
        )
        axes[1].plot(
            games,
            [summaries[key][str(g)]["mean_score"] for g in games],
            marker="o",
            color=f"C{color}",
            label=f"lambda={key}, H=32",
        )
    axes[0].axhline(
        100 * summaries["0.0"]["50000"]["reach_rates"]["2048"],
        linestyle="--",
        color="grey",
        label="TD(0), 50k saved",
    )
    axes[1].axhline(summaries["0.0"]["50000"]["mean_score"], linestyle="--", color="grey")
    axes[0].set(ylabel="2048 reach rate (%)", xlabel="Training games")
    axes[1].set(ylabel="Mean score", xlabel="Training games")
    for ax in axes:
        ax.legend(fontsize=8)
    fig.savefig(output / "learning-curves.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    for i, key in enumerate(("0.5", "0.8")):
        result = comparisons[key]["won"]
        point = result["mean_difference"] * 100
        intervals = result["intervals"]["bonferroni97_5"]
        seed = np.array(intervals["seed_t"]) * 100
        crossed = np.array(intervals["crossed_bootstrap"]) * 100
        ax.errorbar(
            point, i, xerr=[[point - seed[0]], [seed[1] - point]], fmt="o", color="C0", capsize=4
        )
        ax.plot(crossed, [i + 0.08, i + 0.08], color="C1", linewidth=2)
    ax.axvline(0, color="grey", linestyle="--")
    ax.plot([], [], color="C0", marker="o", label="Learning-seed t, Bonferroni")
    ax.plot([], [], color="C1", label="Crossed bootstrap, Bonferroni")
    ax.set(
        yticks=[0, 1],
        yticklabels=["lambda=.5 - TD(0)", "lambda=.8 - TD(0)"],
        xlabel="2048 rate difference (percentage points)",
        title="50k games, two comparisons",
    )
    ax.legend(fontsize=8)
    fig.savefig(output / "paired-win-intervals.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
    for i, (key, records) in enumerate((("0.0", base), ("0.5", data["0.5"]), ("0.8", data["0.8"]))):
        values = [
            e["score"]
            for seed in plan["training_seeds"]
            for e in (records[seed] if key == "0.0" else records[seed][50000])["episodes"]
        ]
        ax.boxplot([values], positions=[i], widths=0.5, showmeans=True)
    ax.set(
        xticks=[0, 1, 2],
        xticklabels=["TD(0)", "lambda=.5", "lambda=.8"],
        ylabel="Score",
        title="50k validation score distributions, ten learning seeds",
    )
    fig.savefig(output / "score-distributions.png", dpi=160)
    plt.close(fig)
    print(
        json.dumps(
            {
                "summaries": summaries,
                "verdicts": summary["verdicts"],
                "resources": by_arm,
                "win_comparisons": {k: compact[k]["won"] for k in compact},
            },
            indent=2,
        )
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/phase3c"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/phase3c"))
    args = parser.parse_args()
    analyze(args.root, args.output)
