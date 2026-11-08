"""Four paired factorial contrasts on fixed saved policies, with no learning."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from learning_2048_phase3d.statistics import metrics
from learning_2048_phase3e.experiment import COEFFICIENTS, CONDITIONS, SEEDS, validate, verify
from learning_2048_phase3e.statistics import differences, summarize
from learning_2048_phase14.protocol import sha, write_json


def load_cells(root, registration):
    data = {}
    timing = {}
    anchor = 0
    for condition, (group, bonus) in CONDITIONS.items():
        data[condition] = {}
        seconds = steps = 0
        for seed in SEEDS:
            folder = root / condition
            r = json.loads((folder / f"seed-{seed}.json").read_text())
            source = registration["models"][f"{group}/{seed}"]
            identity = r["policy_identity"]
            if (
                r["source"] != source
                or identity["training_config"] != source["training_config"]
                or identity["training_state"] != source["training_state"]
                or identity["source_weight_sha256"] != source["weight_sha256"]
                or identity["inference_bonus"] != bonus
                or identity["weights_writeable"]
                or r["learning_executions"] != 0
            ):
                raise AssertionError("Source/factor/read-only identity differs")
            raw = folder / f"seed-{seed}.jsonl"
            if sha(raw) != r["raw_sha256"]:
                raise AssertionError("Raw inference log differs")
            rows = [json.loads(line) for line in raw.read_text().splitlines()]
            if len(rows) != 500 or [e["seed"] for e in r["episodes"]] != list(range(92000, 92500)):
                raise AssertionError("Expected fixed500 cases")
            for row, e in zip(rows, r["episodes"], strict=True):
                if (
                    row.get("event")
                    or row["episode"] != e
                    or row["condition"] != condition
                    or row["learning_seed"] != seed
                    or row["model_sha256"] != source["model_sha256"]
                    or row["weight_sha256"] != source["weight_sha256"]
                    or row["inference_bonus"] != bonus
                    or e["td_abs_mean"] != 0
                    or e["bonus_reward"] != bonus * int(e["won"])
                    or e["learning_reward"] != e["score"] + e["bonus_reward"]
                    or sum(e["action_counts"]) != e["length"]
                    or sum((e["won"], e["game_over"], e["truncated"])) != 1
                ):
                    raise AssertionError("Invalid condition/outcome/no-update ledger")
            if condition in ("A0", "B1"):
                if (
                    r["phase3d_saved_episodes_identical"] != 500
                    or r["legacy_full_trajectories_identical"] != 500
                ):
                    raise AssertionError("Missing full Phase3D anchor checks")
                anchor += 500
            data[condition][seed] = r
            seconds += r["inference_seconds"]
            steps += sum(e["length"] for e in r["episodes"])
        timing[condition] = {
            "inference_seconds": seconds,
            "cases": 5000,
            "steps": steps,
            "milliseconds_per_game": seconds / 5,
            "microseconds_per_action": seconds / steps * 1e6,
        }
    for seed in SEEDS:
        for x, y in (("A0", "A1"), ("B0", "B1")):
            if data[x][seed]["source"] != data[y][seed]["source"]:
                raise AssertionError("Inference factors must use identical trained models")
    if len(list(root.glob("*/seed-*.jsonl"))) != 40:
        raise AssertionError("Unaccounted/failed attempts; preserve them")
    return data, timing, anchor


def analyze(root, output):
    if output.exists():
        raise FileExistsError(output)
    plan = validate(json.loads(Path("configs/phase3e-plan.json").read_text()))
    registration = verify(root, plan)
    data, timing, anchor = load_cells(root, registration)
    summaries = {}
    per_seed = {str(s): {} for s in SEEDS}
    matrices = {}
    for condition in CONDITIONS:
        episodes = [e for s in SEEDS for e in data[condition][s]["episodes"]]
        summaries[condition] = metrics(episodes)
        summaries[condition]["end_reasons"] = {
            name: sum(e[key] for e in episodes)
            for name, key in (
                ("won", "won"),
                ("no_legal_moves", "game_over"),
                ("time_limit", "truncated"),
            )
        }
        for seed in SEEDS:
            per_seed[str(seed)][condition] = metrics(data[condition][seed]["episodes"])
    results = {}
    for metric in ("won", "score"):
        m = {
            c: np.array([[e[metric] for e in data[c][s]["episodes"]] for s in SEEDS], float)
            for c in CONDITIONS
        }
        matrices[metric] = m
        diffs = differences(m, COEFFICIENTS)
        results[metric] = {
            name: summarize(d, resamples=plan["bootstrap_resamples"], seed=plan["analysis_seed"])
            for name, d in diffs.items()
        }
    d = differences(matrices["won"], COEFFICIENTS)
    total = matrices["won"]["B1"] - matrices["won"]["A0"]
    if not np.array_equal(total, d["1_A1_minus_A0"] + d["3_B0_minus_A0"] + d["4_interaction"]):
        raise AssertionError("Factorial decomposition fails")
    derived = {
        "total_B1_minus_A0": summarize(
            total, resamples=plan["bootstrap_resamples"], seed=plan["analysis_seed"]
        ),
        "B1_minus_A1": summarize(
            matrices["won"]["B1"] - matrices["won"]["A1"],
            resamples=plan["bootstrap_resamples"],
            seed=plan["analysis_seed"],
        ),
    }
    original = json.loads(Path("artifacts/phase3d/study-summary.json").read_text())
    if (
        summaries["A0"]["reach_rates"]["2048"]
        != original["summaries"]["A"]["50000"]["reach_rates"]["2048"]
        or summaries["B1"]["reach_rates"]["2048"]
        != original["summaries"]["B"]["50000"]["reach_rates"]["2048"]
    ):
        raise AssertionError("Phase3D primary rates differ")
    compact = {
        metric: {
            name: {k: v for k, v in r.items() if k != "paired_differences"}
            for name, r in group.items()
        }
        for metric, group in results.items()
    }
    compact_derived = {
        name: {k: v for k, v in r.items() if k != "paired_differences"}
        for name, r in derived.items()
    }
    summary = {
        "base_commit": "81cdc78",
        "plan": plan,
        "summaries": summaries,
        "seed_metrics": per_seed,
        "comparisons": compact,
        "derived_descriptive": compact_derived,
        "timing": timing,
        "recorded_evaluation_episodes": 20000,
        "independent_learning_seeds": 10,
        "anchor_episodes_and_full_legacy_trajectories_identical": anchor,
        "learning_executions": 0,
        "model_selection": False,
        "final_sets_used": False,
        "legacy_files_attributes_verified": len(registration["legacy"]),
        "permitted_content_sha_verified": sum(
            "sha256" in r for r in registration["legacy"].values()
        ),
        "models": registration["models"],
        "peak_rss_bytes": max(data[c][s]["peak_rss_bytes"] for c in CONDITIONS for s in SEEDS),
        "interpretation": "Exploratory reused validation. Four win-rate contrasts Bonferroni98.75. "
        "Score and derived contrasts descriptive. Training-condition effect includes "
        "behavior and experience, "
        "not update-only causality. Decline rates use different visited opportunities. "
        "Positive interaction alone does not imply B1 is best.",
        "retained_sha256": {p.as_posix(): sha(p) for p in sorted(root.rglob("*")) if p.is_file()},
    }
    output.mkdir(parents=True)
    write_json(output / "study-summary.json", summary)
    write_json(output / "paired-differences.json", results)
    write_json(output / "derived-differences.json", derived)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for group, color in (("A", "C0"), ("B", "C1")):
        for seed in SEEDS:
            row = per_seed[str(seed)]
            axes[0].plot(
                [0, 4096],
                [100 * row[group + str(i)]["reach_rates"]["2048"] for i in (0, 1)],
                color=color,
                alpha=0.18,
                linewidth=0.8,
            )
        axes[0].plot(
            [0, 4096],
            [100 * summaries[group + str(i)]["reach_rates"]["2048"] for i in (0, 1)],
            "o-",
            color=color,
            label=f"{group} training weights",
        )
    axes[0].set(xticks=[0, 4096], xlabel="Inference bonus", ylabel="2048 reach rate (%)")
    axes[0].legend()
    conditions = list(CONDITIONS)
    axes[1].bar(conditions, [summaries[c]["mean_score"] for c in conditions])
    axes[1].set(ylabel="Mean game score (bonus excluded)")
    fig.savefig(output / "factorial-comparison.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    for i, (_name, r) in enumerate(results["won"].items()):
        point = 100 * r["mean_difference"]
        ci = r["intervals"]["bonferroni98_75"]
        seed = np.array(ci["seed_t"]) * 100
        cross = np.array(ci["crossed_bootstrap"]) * 100
        ax.errorbar(
            point, i, xerr=[[point - seed[0]], [seed[1] - point]], fmt="o", color="C0", capsize=4
        )
        ax.plot(cross, [i + 0.09, i + 0.09], color="C1", linewidth=2)
    ax.axvline(0, color="grey", ls="--")
    ax.plot([], [], "o-", color="C0", label="Learning-seed t, Bonferroni")
    ax.plot([], [], color="C1", label="Crossed bootstrap, Bonferroni")
    ax.set(
        yticks=range(4),
        yticklabels=["1 A1-A0", "2 B1-B0", "3 B0-A0", "4 interaction"],
        xlabel="2048 rate difference (percentage points)",
        title="Four prespecified contrasts, central98.75 intervals",
    )
    ax.legend(fontsize=8)
    fig.savefig(output / "contribution-intervals.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    axes[0].bar(conditions, [100 * summaries[c]["win_rate_given_1024"] for c in conditions])
    axes[0].set(ylabel="2048 / reached1024 (%)")
    axes[1].bar(
        conditions, [100 * summaries[c]["decline_rate_given_opportunity"] for c in conditions]
    )
    axes[1].set(ylabel="Declines / visited immediate-win opportunities (%)")
    fig.savefig(output / "conditional-diagnostics.png", dpi=160)
    plt.close(fig)
    print(
        json.dumps(
            {
                "summaries": summaries,
                "won_contrasts": compact["won"],
                "derived": compact_derived,
                "timing": timing,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/phase3e"))
    p.add_argument("--output", type=Path, default=Path("artifacts/phase3e"))
    args = p.parse_args()
    analyze(args.root, args.output)
