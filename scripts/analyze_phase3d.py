"""Audit fixed A/B reward comparison on the preregistered fresh 500-game validation."""

import argparse
import json
import shutil
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from learning_2048_phase3c.statistics import critical
from learning_2048_phase3d.model import BonusTuple, Config
from learning_2048_phase3d.protocol import validate, verify
from learning_2048_phase3d.statistics import contrast, metrics, verdict
from learning_2048_phase14.model import Config as OldConfig
from learning_2048_phase14.protocol import sha, write_json


def audit(root, plan):
    data = {"A": {}, "B": {}}
    segments = []
    integrity = {}
    sizes = {}
    expected = list(range(92000, 92500))
    for seed in plan["training_seeds"]:
        a = json.loads((root / "A" / f"seed-{seed}.json").read_text())
        if (
            a["games"] != 50000
            or sha(a["model"]) != a["model_sha256"]
            or a["config"] != asdict(OldConfig(seed=seed))
        ):
            raise AssertionError("Archived A model identity differs")
        if [e["seed"] for e in a["episodes"]] != expected:
            raise AssertionError("A validation domain differs")
        data["A"][seed] = {50000: a}
        data["B"][seed] = {}
        folder = root / f"seed-{seed}"
        start = 0
        cumulative_steps = score_sum = bonus_sum = events_sum = 0
        for end in plan["checkpoints"]:
            path = folder / f"game-{end:06d}.npz"
            r = json.loads((folder / f"checkpoint-{end:06d}.json").read_text())
            model = BonusTuple.load(path)
            if (
                model.config != Config(seed=seed)
                or model.games != end
                or r["model_sha256"] != sha(path)
            ):
                raise AssertionError("B model identity differs")
            if (
                r["config"] != asdict(model.config)
                or [e["seed"] for e in r["episodes"]] != expected
            ):
                raise AssertionError("B config or validation differs")
            parent = sha(folder / f"game-{start:06d}.npz") if start else "zero-initialized"
            if r["parent_sha256"] != parent:
                raise AssertionError("Learning lineage differs")
            segment = json.loads((folder / f"segment-{start:06d}-{end:06d}.json").read_text())
            n = steps = truncated = 0
            max_td = 0.0
            with Path(segment["log"]).open(encoding="utf-8") as stream:
                for line in stream:
                    e = json.loads(line)
                    n += 1
                    if (
                        e.get("event")
                        or e["training_game"] != start + n
                        or e["seed"] != seed + start + n - 1
                        or e["bonus_events"] != int(e["won"])
                        or e["bonus_reward"] != 4096 * int(e["won"])
                        or e["learning_reward"] != e["score"] + e["bonus_reward"]
                        or e["terminated"] == e["truncated"]
                        or not np.isfinite(e["td_abs_mean"])
                    ):
                        raise AssertionError("Invalid reward/learning ledger or aborted run")
                    steps += e["length"]
                    truncated += e["truncated"]
                    score_sum += e["score"]
                    bonus_sum += e["bonus_reward"]
                    events_sum += e["bonus_events"]
                    max_td = max(max_td, e["td_abs_mean"])
            cumulative_steps += steps
            if (
                n != end - start
                or segment["games"] != n
                or segment["steps"] != steps
                or model.steps != cumulative_steps
                or model.game_score_sum != score_sum
                or model.bonus_sum != bonus_sum
                or model.bonus_events != events_sum
                or model.learning_reward_sum != score_sum + bonus_sum
            ):
                raise AssertionError("Saved cumulative progress/reward differs from logs")
            for field in (
                "steps",
                "updates",
                "game_score_sum",
                "learning_reward_sum",
                "bonus_sum",
                "bonus_events",
            ):
                if getattr(model, field) != r[field]:
                    raise AssertionError("Sidecar differs")
            for e in r["episodes"]:
                if e["bonus_reward"] != 4096 * int(e["won"]) or e["bonus_events"] != int(e["won"]):
                    raise AssertionError("Evaluation reward is not first-win only")
            integrity[f"{seed}/{end}"] = {
                "games": n,
                "truncated": truncated,
                "max_episode_mean_abs_td": max_td,
                "max_abs_weight": float(np.max(np.abs(model.weights))),
            }
            sizes[f"{seed}/{end}"] = {
                "model_bytes": path.stat().st_size,
                "raw_weight_bytes": model.weights.nbytes,
            }
            segments.append(segment)
            data["B"][seed][end] = r
            start = end
    if sum(s["games"] for s in segments) != 500000:
        raise AssertionError("Learning budget differs")
    if {Path(s["log"]).resolve() for s in segments} != {
        p.resolve() for p in root.glob("seed-*/episodes-*.jsonl")
    }:
        raise AssertionError("Unaccounted attempts; do not discard failures")
    return data, segments, integrity, sizes


def analyze(root, output):
    if output.exists():
        raise FileExistsError(output)
    plan = validate(json.loads(Path("configs/phase3d-plan.json").read_text()))
    registration = verify(root, plan)
    data, segments, integrity, sizes = audit(root, plan)
    summaries = {}
    seed_metrics = {str(s): {} for s in plan["training_seeds"]}
    for arm in ("A", "B"):
        summaries[arm] = {}
        for games in [50000] if arm == "A" else plan["checkpoints"]:
            episodes = [
                e for seed in plan["training_seeds"] for e in data[arm][seed][games]["episodes"]
            ]
            summaries[arm][str(games)] = metrics(episodes)
            for seed in plan["training_seeds"]:
                seed_metrics[str(seed)].setdefault(arm, {})[str(games)] = metrics(
                    data[arm][seed][games]["episodes"]
                )
    comparisons = {}
    for metric in ("won", "score"):
        matrices = {
            arm: [
                [e[metric] for e in data[arm][s][50000]["episodes"]] for s in plan["training_seeds"]
            ]
            for arm in ("A", "B")
        }
        comparisons[metric] = contrast(
            matrices["B"],
            matrices["A"],
            resamples=plan["bootstrap_resamples"],
            seed=plan["analysis_seed"],
        )
    resources = {
        "games": sum(s["games"] for s in segments),
        "steps": sum(s["steps"] for s in segments),
        "training_seconds": sum(s["training_seconds"] for s in segments),
        "wall_seconds": sum(s["wall_seconds"] for s in segments),
        "peak_rss_bytes": max(s["peak_rss_bytes"] for s in segments),
    }
    # Descriptive secondary seed-summary contrasts; not a new primary family.
    getters = {
        "reach512": lambda d: d["reach_rates"]["512"],
        "reach1024": lambda d: d["reach_rates"]["1024"],
        **{
            k: (lambda d, k=k: d[k])
            for k in (
                "median_score",
                "mean_length",
                "mean_win_steps",
                "mean_win_score",
                "win_rate_given_1024",
                "decline_rate_given_opportunity",
            )
        },
    }
    secondary = {}
    for name, getter in getters.items():
        rows = [
            (getter(seed_metrics[str(s)]["A"]["50000"]), getter(seed_metrics[str(s)]["B"]["50000"]))
            for s in plan["training_seeds"]
        ]
        if any(a is None or b is None for a, b in rows):
            secondary[name] = {
                "seed_t_ci95": None,
                "note": "Undefined conditional metric; not imputed",
            }
            continue
        diff = np.array([b - a for a, b in rows], float)
        half = critical(9, 0.975) * diff.std(ddof=1) / np.sqrt(10)
        secondary[name] = {
            "mean_seed_difference": float(diff.mean()),
            "seed_differences": diff.tolist(),
            "seed_t_ci95": [float(diff.mean() - half), float(diff.mean() + half)],
            "interpretation": "descriptive; conditional subsets differ; no multiplicity guarantee",
        }
    compact = {
        name: {k: v for k, v in r.items() if k != "paired_differences"}
        for name, r in comparisons.items()
    }
    summary = {
        "base_commit": "5c8f162",
        "plan": plan,
        "summaries": summaries,
        "seed_metrics": seed_metrics,
        "comparisons": compact,
        "secondary_seed_summary_contrasts": secondary,
        "verdict": verdict(comparisons["won"]),
        "resources": resources,
        "segments": segments,
        "integrity": integrity,
        "model_sizes": sizes,
        "legacy_files_attributes_verified": len(registration["legacy"]),
        "permitted_content_sha_verified": sum(
            "sha256" in v for v in registration["legacy"].values()
        ),
        "final_dataset_content_reads": 0,
        "final_sets_used": False,
        "interpretation": "One fixed primary 50k contrast. Ten learning seeds; shared500 games. "
        "Fresh validation subsequently reused at 10k/25k/50k; exploratory, not final evaluation. "
        "Total reward-policy effect includes reward-aware greedy Q and learned weights; "
        "weight-learning attribution is not isolated.",
        "retained_sha256": {p.as_posix(): sha(p) for p in sorted(root.rglob("*")) if p.is_file()},
    }
    output.mkdir(parents=True)
    write_json(output / "study-summary.json", summary)
    write_json(output / "paired-differences.json", comparisons)
    shutil.copyfile(root / "prediagnosis.json", output / "prediagnosis.json")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    games = plan["checkpoints"]
    for seed in plan["training_seeds"]:
        row = seed_metrics[str(seed)]["B"]
        axes[0].plot(
            games, [100 * row[str(g)]["reach_rates"]["2048"] for g in games], color="C0", alpha=0.2
        )
        axes[1].plot(games, [row[str(g)]["mean_score"] for g in games], color="C0", alpha=0.2)
    axes[0].plot(
        games,
        [100 * summaries["B"][str(g)]["reach_rates"]["2048"] for g in games],
        "o-",
        label="B4096 mean",
    )
    axes[1].plot(
        games, [summaries["B"][str(g)]["mean_score"] for g in games], "o-", label="B4096 mean"
    )
    axes[0].axhline(
        100 * summaries["A"]["50000"]["reach_rates"]["2048"],
        ls="--",
        color="grey",
        label="A0 saved50k",
    )
    axes[1].axhline(
        summaries["A"]["50000"]["mean_score"], ls="--", color="grey", label="A0 saved50k"
    )
    axes[0].set(xlabel="Training games", ylabel="2048 reach rate (%)")
    axes[1].set(xlabel="Training games", ylabel="Game score (bonus excluded)")
    for ax in axes:
        ax.legend()
    fig.savefig(output / "learning-curves.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 3.5), constrained_layout=True)
    r = comparisons["won"]
    point = r["mean_difference"] * 100
    for i, (key, label) in enumerate(
        (
            ("seed_t_ci95", "Learning-seed t95"),
            ("game_only_bootstrap_ci95", "Game-only bootstrap95"),
            ("crossed_bootstrap_ci95", "Crossed bootstrap95"),
        )
    ):
        ci = np.array(r[key]) * 100
        ax.errorbar(
            point, i, xerr=[[point - ci[0]], [ci[1] - point]], fmt="o", capsize=4, label=label
        )
    ax.axvline(0, color="grey", ls="--")
    ax.axvline(5, color="green", ls=":", label="Practical +5 pp")
    ax.set(
        yticks=[],
        xlabel="B4096 - A0 win rate (percentage points)",
        title="One fixed 50k primary comparison",
    )
    ax.legend(fontsize=8)
    fig.savefig(output / "paired-win-intervals.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for i, arm in enumerate(("A", "B")):
        scores = [
            e["score"] for s in plan["training_seeds"] for e in data[arm][s][50000]["episodes"]
        ]
        axes[0].boxplot([scores], positions=[i], widths=0.5, showmeans=True)
    axes[0].set(xticks=[0, 1], xticklabels=["A0", "B4096"], ylabel="Game score")
    axes[1].bar(
        [0, 1], [100 * summaries[a]["50000"]["decline_rate_given_opportunity"] for a in ("A", "B")]
    )
    axes[1].set(
        xticks=[0, 1],
        xticklabels=["A0", "B4096"],
        ylabel="Declined / immediate win opportunities (%)",
    )
    fig.savefig(output / "score-and-declines.png", dpi=160)
    plt.close(fig)
    print(
        json.dumps(
            {
                "summaries": summaries,
                "primary": compact["won"],
                "verdict": summary["verdict"],
                "resources": resources,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/phase3d-main"))
    p.add_argument("--output", type=Path, default=Path("artifacts/phase3d"))
    args = p.parse_args()
    analyze(args.root, args.output)
