"""Analyze the preregistered fixed-experience comparison, without model selection."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from learning_2048_phase3d.statistics import metrics
from learning_2048_phase3e.statistics import summarize
from learning_2048_phase3f.experiment import COEFFICIENTS, CONDITIONS, SEEDS, plan, verify
from learning_2048_phase3f.model import FixedTuple
from learning_2048_phase14.protocol import sha, write_json


def training_audit(root):
    total_games = total_steps = 0
    teachers = {"A0": 0, "B1": 0}
    resources = []
    curves = {}
    per_seed = {}
    for seed in SEEDS:
        folder = root / f"seed-{seed}"
        previous_game = 0
        previous_updates = 0
        chain = "00" * 32
        score_sum = wins = 0
        curve = []
        for path in sorted(folder.glob("segment-*.json")):
            s = json.loads(path.read_text())
            end = s["last_game"] + 1
            raw = folder / f"episodes-{end:06d}.jsonl"
            if sha(raw) != s["raw_sha256"] or s["first_game"] != previous_game:
                raise AssertionError("Missing, reordered or altered training segment")
            rows = [json.loads(line) for line in raw.read_text().splitlines()]
            if len(rows) != 1000 or s["episodes"] != 1000:
                raise AssertionError("Main segment size differs")
            segment_steps = 0
            td = {n: 0.0 for n in ("U", "B")}
            for i, e in enumerate(rows):
                if e["game_id"] != previous_game + i or e["seed"] != seed + e["game_id"]:
                    raise AssertionError("Game/seed order differs")
                if (
                    e["learners"]["U"]["input_chain"] != e["learners"]["B"]["input_chain"]
                    or len(bytes.fromhex(e["experience_sha256"])) != 32
                    or e["first_win_events"] != int(e["won"])
                    or e["terminated"] == e["truncated"]
                ):
                    raise AssertionError("Unequal inputs or invalid episode ledger")
                chain = e["learners"]["U"]["input_chain"]
                segment_steps += e["length"]
                score_sum += e["score"]
                wins += int(e["won"])
                teachers[e["teacher"]] += 1
                for name in td:
                    r = e["learners"][name]
                    if not np.isfinite([r["td_abs_mean"], r["td_abs_max"]]).all():
                        raise AssertionError("Nonfinite TD diagnostics")
                    td[name] += e["length"] * r["td_abs_mean"]
            previous_updates += segment_steps
            for name, bonus in (("U", 0), ("B", 4096)):
                m = s[name]
                if (
                    m["games"] != end
                    or m["steps"] != previous_updates
                    or m["updates"] != previous_updates
                    or m["input_chain"] != chain
                    or m["game_score_sum"] != score_sum
                    or m["bonus_events"] != wins
                    or m["bonus_sum"] != bonus * wins
                    or m["learning_reward_sum"] != score_sum + bonus * wins
                ):
                    raise AssertionError("Training inputs, update counts or reward totals differ")
            curve.append({"games": end, "U": td["U"] / segment_steps, "B": td["B"] / segment_steps})
            resources.append(s)
            previous_game = end
        if previous_game != 50000:
            raise AssertionError("Incomplete shared training series")
        checkpoints = []
        for game in (10000, 25000, 50000):
            c = json.loads((folder / f"checkpoint-{game:06d}.json").read_text())
            for name in ("U", "B"):
                entry = c["models"][name]
                if sha(entry["path"]) != entry["sha256"]:
                    raise AssertionError("Checkpoint changed")
                model = FixedTuple.load(Path(entry["path"]))
                if model.state() != entry["state"] or model.games != game:
                    raise AssertionError("Checkpoint state differs")
            if c["models"]["U"]["state"]["input_chain"] != c["models"]["B"]["state"]["input_chain"]:
                raise AssertionError("Checkpoint input chains differ")
            checkpoints.append(c)
        per_seed[str(seed)] = {
            "games": previous_game,
            "updates_per_learner": previous_updates,
            "score_sum": score_sum,
            "behavior_wins": wins,
            "shared_input_chain": chain,
            "checkpoints": checkpoints,
        }
        curves[str(seed)] = curve
        total_games += previous_game
        total_steps += previous_updates
    return {
        "shared_games": total_games,
        "shared_transitions": total_steps,
        "updates_per_condition": total_steps,
        "total_weight_updates": 2 * total_steps,
        "teacher_games": teachers,
        "all_per_game_input_chains_identical": True,
        "per_seed": per_seed,
        "curves": curves,
        "timing": {
            key: sum(r[key] for r in resources)
            for key in (
                "wall_seconds",
                "generation_seconds",
                "ingest_seconds_including_two_input_hashes",
                "record_hash_seconds",
            )
        },
        "peak_rss_bytes": max(r["peak_rss_bytes"] for r in resources),
    }


def load_evaluation(root):
    data = {c: {} for c in CONDITIONS}
    times = {}
    for condition, (name, bonus) in CONDITIONS.items():
        seconds = steps = 0
        for seed in SEEDS:
            folder = root / f"seed-{seed}"
            r = json.loads((folder / f"evaluation-{condition}.json").read_text())
            p = r["policy"]
            model_path = folder / f"{name}-game-050000.npz"
            if (
                r["condition"] != condition
                or r["seed"] != seed
                or r["model_sha256"] != sha(model_path)
                or p["training_config"]["bonus"] != (4096 if name == "B" else 0)
                or p["inference_bonus"] != bonus
                or p["weights_writeable"]
            ):
                raise AssertionError("Evaluation factors differ")
            if [e["seed"] for e in r["episodes"]] != list(range(93000, 93500)):
                raise AssertionError("Not the fixed fresh validation set")
            for e in r["episodes"]:
                if (
                    e["td_abs_mean"] != 0
                    or e["bonus_reward"] != bonus * int(e["won"])
                    or e["learning_reward"] != e["score"] + e["bonus_reward"]
                    or sum(e["action_counts"]) != e["length"]
                    or sum((e["won"], e["game_over"], e["truncated"])) != 1
                ):
                    raise AssertionError("Evaluation mutated weights or mixed reward/score")
            data[condition][seed] = r
            seconds += r["inference_seconds"]
            steps += sum(e["length"] for e in r["episodes"])
        times[condition] = {
            "seconds": seconds,
            "games": 5000,
            "steps": steps,
            "milliseconds_per_game": seconds / 5,
            "microseconds_per_action": seconds / steps * 1e6,
        }
    for seed in SEEDS:
        for a, b in (("U0", "U1"), ("B0", "B1")):
            x, y = data[a][seed], data[b][seed]
            if (
                x["model_sha256"] != y["model_sha256"]
                or x["policy"]["source_weight_sha256"] != y["policy"]["source_weight_sha256"]
                or x["policy"]["training_state"] != y["policy"]["training_state"]
            ):
                raise AssertionError("Inference factors must use the same saved weights")
    return data, times


def analyze(root, output):
    if output.exists():
        raise FileExistsError(output)
    reg = verify(root)
    p = plan()
    training = training_audit(root)
    data, timing = load_evaluation(root)
    summaries = {c: metrics([e for s in SEEDS for e in data[c][s]["episodes"]]) for c in CONDITIONS}
    seed_metrics = {str(s): {c: metrics(data[c][s]["episodes"]) for c in CONDITIONS} for s in SEEDS}
    comparisons = {}
    for metric in ("won", "score"):
        matrices = {
            c: np.array([[e[metric] for e in data[c][s]["episodes"]] for s in SEEDS], float)
            for c in CONDITIONS
        }
        comparisons[metric] = {
            name: summarize(
                sum(
                    (k * matrices[c] for k, c in zip(coeff, CONDITIONS, strict=True)),
                    np.zeros((10, 500)),
                ),
                resamples=p["bootstrap_resamples"],
                seed=p["analysis_seed"],
            )
            for name, coeff in COEFFICIENTS.items()
        }
    old = json.loads(Path("artifacts/phase3e/study-summary.json").read_text())
    compact = {
        metric: {
            n: {k: v for k, v in r.items() if k != "paired_differences"} for n, r in group.items()
        }
        for metric, group in comparisons.items()
    }
    summary = {
        "base_commit": "d9e254f",
        "plan": p,
        "summaries": summaries,
        "seed_metrics": seed_metrics,
        "comparisons": compact,
        "training": training,
        "inference_timing": timing,
        "old_phase3e_reference": old["summaries"],
        "old_phase3e_note": "Different validation seeds, experience distribution and sampled "
        "policy-evaluation backup; absolute changes are not update-reward effects.",
        "legacy_files_attributes_verified": len(reg["legacy"]),
        "permitted_legacy_sha_verified": sum("sha256" in r for r in reg["legacy"].values()),
        "old_teacher_files_unchanged": 20,
        "final_sets_used": False,
        "retained_sha256": {
            path.as_posix(): sha(path) for path in sorted(root.rglob("*")) if path.is_file()
        },
    }
    output.mkdir(parents=True)
    write_json(output / "study-summary.json", summary)
    write_json(output / "paired-differences.json", comparisons)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for group, color in (("U", "C0"), ("B", "C1")):
        for seed in SEEDS:
            axes[0].plot(
                [0, 4096],
                [
                    100 * seed_metrics[str(seed)][group + str(i)]["reach_rates"]["2048"]
                    for i in (0, 1)
                ],
                color=color,
                alpha=0.18,
                lw=0.8,
            )
        axes[0].plot(
            [0, 4096],
            [100 * summaries[group + str(i)]["reach_rates"]["2048"] for i in (0, 1)],
            "o-",
            color=color,
            label=f"{group} update reward",
        )
    axes[0].set(xticks=[0, 4096], xlabel="Inference bonus", ylabel="2048 reach rate (%)")
    axes[0].legend()
    axes[1].bar(list(CONDITIONS), [summaries[c]["mean_score"] for c in CONDITIONS])
    axes[1].set(ylabel="Mean game score (bonus excluded)")
    fig.savefig(output / "factorial-comparison.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    for i, r in enumerate(comparisons["won"].values()):
        point = 100 * r["mean_difference"]
        ci = r["intervals"]["bonferroni98_75"]
        a = np.array(ci["seed_t"]) * 100
        b = np.array(ci["crossed_bootstrap"]) * 100
        ax.errorbar(point, i, xerr=[[point - a[0]], [a[1] - point]], fmt="o", color="C0", capsize=4)
        ax.plot(b, [i + 0.09, i + 0.09], color="C1")
    ax.axvline(0, color="grey", ls="--")
    ax.plot([], [], "o-", color="C0", label="Learning-seed t, Bonferroni")
    ax.plot([], [], color="C1", label="Crossed bootstrap, Bonferroni")
    ax.set(
        yticks=range(4),
        yticklabels=["1 B0-U0", "2 B1-U1", "3 U1-U0", "4 B1-B0"],
        xlabel="2048 rate difference (percentage points)",
        title="Fixed experience: central98.75 intervals",
    )
    ax.legend(fontsize=8)
    fig.savefig(output / "update-contributions.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4.5), constrained_layout=True)
    for n, color in (("U", "C0"), ("B", "C1")):
        curves = np.array([[row[n] for row in training["curves"][str(s)]] for s in SEEDS])
        x = [row["games"] for row in training["curves"][str(SEEDS[0])]]
        for curve in curves:
            ax.plot(x, curve, color=color, alpha=0.12, lw=0.6)
        ax.plot(x, curves.mean(0), color=color, label=n)
    ax.set(
        xlabel="Shared games",
        ylabel="Step-weighted mean absolute TD error",
        title="Training diagnostics: behavior is frozen for both learners",
    )
    ax.legend()
    fig.savefig(output / "td-error-curves.png", dpi=160)
    plt.close(fig)
    print(
        json.dumps(
            {
                "summaries": summaries,
                "comparisons": compact["won"],
                "training_games": training["shared_games"],
                "timing": training["timing"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/phase3f-main"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/phase3f"))
    args = parser.parse_args()
    analyze(args.root, args.output)
