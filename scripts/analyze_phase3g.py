"""Fixed teacher-mixture study: six update effects, two endpoint interactions."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from learning_2048_phase3d.statistics import metrics
from learning_2048_phase3f.experiment import SEEDS
from learning_2048_phase3f.model import FixedTuple
from learning_2048_phase3g.experience import add, empty_diagnostic
from learning_2048_phase3g.protocol import COMPARISONS, CONDITIONS, MIXES, plan, verify
from learning_2048_phase3g.statistics import summarize
from learning_2048_phase14.protocol import sha, write_json


def training_summary(root):
    result = {}
    old = json.loads(Path("artifacts/phase3f/study-summary.json").read_text())
    for mix in MIXES:
        totals = empty_diagnostic()
        by_seed = {}
        seconds = 0.0
        peak = 0
        for seed in SEEDS:
            folder = root / mix / f"seed-{seed}"
            previous = 0
            seed_total = empty_diagnostic()
            chain = "00" * 32
            for path in sorted(folder.glob("segment-*.json")):
                s = json.loads(path.read_text())
                end = s["last_game"] + 1
                if s["mix"] != mix or s["first_game"] != previous:
                    raise AssertionError("Training/replay segments missing or reordered")
                if mix == "p05":
                    if s["learning_updates"] != 0 or sha(s["source_path"]) != s["source_sha256"]:
                        raise AssertionError("Historical replay source differs")
                    original = json.loads(
                        (
                            Path("runs/phase3f-main") / f"seed-{seed}" / f"segment-{end:06d}.json"
                        ).read_text()
                    )
                    if any(original[n]["input_chain"] != s["input_chain"] for n in ("U", "B")):
                        raise AssertionError("Historical input chain differs")
                    chain = s["input_chain"]
                    n = s["games"]
                else:
                    raw = folder / f"episodes-{end:06d}.jsonl"
                    if sha(raw) != s["raw_sha256"]:
                        raise AssertionError("New raw segment changed")
                    rows = [json.loads(line) for line in raw.read_text().splitlines()]
                    n = s["episodes"]
                    if len(rows) != n:
                        raise AssertionError("New segment episode count differs")
                    for i, e in enumerate(rows):
                        if (
                            e["game_id"] != previous + i
                            or e["seed"] != seed + e["game_id"]
                            or e["teacher"] != ("A0" if mix == "p0" else "B1")
                            or e["learners"]["U"]["input_chain"]
                            != e["learners"]["B"]["input_chain"]
                        ):
                            raise AssertionError("New paired experience differs")
                    chain = rows[-1]["learners"]["U"]["input_chain"]
                    if any(
                        s[k]["games"] != end or s[k]["input_chain"] != chain for k in ("U", "B")
                    ):
                        raise AssertionError("New model counters/input chain differ")
                d = s["diagnostic"]
                if (
                    n != end - previous
                    or d["games"] != n
                    or sum(d["empty_cells_hist"]) != d["steps"]
                    or sum(d["max_tile_hist"].values()) != n
                    or d["bonus_events"] != d["wins"]
                ):
                    raise AssertionError("Experience diagnostic does not match visits")
                add(seed_total, d)
                seconds += s["wall_seconds"]
                peak = max(peak, s["peak_rss_bytes"])
                previous = end
            if previous != 50000:
                raise AssertionError("Incomplete training/experience replay")
            if mix == "p05":
                reference = old["training"]["per_seed"][str(seed)]
                if (
                    seed_total["steps"] != reference["updates_per_learner"]
                    or seed_total["score_sum"] != reference["score_sum"]
                    or seed_total["wins"] != reference["behavior_wins"]
                    or chain != reference["shared_input_chain"]
                ):
                    raise AssertionError("Historical complete experience ledger differs")
            else:
                for step in (10000, 25000, 50000):
                    checkpoint = json.loads((folder / f"checkpoint-{step:06d}.json").read_text())
                    for name in ("U", "B"):
                        info = checkpoint["models"][name]
                        model = FixedTuple.load(Path(info["path"]))
                        if (
                            sha(info["path"]) != info["sha256"]
                            or model.state() != info["state"]
                            or model.games != step
                        ):
                            raise AssertionError("New checkpoint differs")
                    u, b = (checkpoint["models"][n]["state"] for n in ("U", "B"))
                    if u["input_chain"] != b["input_chain"] or u["updates"] != b["updates"]:
                        raise AssertionError("New checkpoint input/update mismatch")
                if any(
                    checkpoint["models"][n]["state"]["steps"] != seed_total["steps"]
                    or checkpoint["models"][n]["state"]["game_score_sum"] != seed_total["score_sum"]
                    for n in ("U", "B")
                ):
                    raise AssertionError("New model totals differ from experience")
            by_seed[str(seed)] = {**seed_total, "input_chain": chain}
            add(totals, seed_total)
        result[mix] = {
            "totals": totals,
            "per_seed": by_seed,
            "segment_wall_seconds": seconds,
            "peak_rss_bytes": peak,
            "experience_hash_and_U_B_chain_checked": True,
            "new_shared_learning_games": 0 if mix == "p05" else totals["games"],
        }
    return result


def load_evaluations(root):
    data = {mix: {c: {} for c in CONDITIONS} for mix in MIXES}
    timing = {}
    for mix in MIXES:
        timing[mix] = {}
        for condition, (name, bonus) in CONDITIONS.items():
            seconds = steps = 0
            for seed in SEEDS:
                folder = root / mix / f"seed-{seed}"
                r = json.loads((folder / f"evaluation-{condition}.json").read_text())
                expected = (
                    (Path("runs/phase3f-main") if mix == "p05" else root / mix)
                    / f"seed-{seed}"
                    / f"{name}-game-050000.npz"
                )
                if (
                    r["mix"] != mix
                    or r["condition"] != condition
                    or r["seed"] != seed
                    or Path(r["model_path"]) != expected
                    or r["model_sha256"] != sha(expected)
                    or r["policy"]["inference_bonus"] != bonus
                    or r["policy"]["training_config"]["bonus"] != (4096 if name == "B" else 0)
                    or r["policy"]["weights_writeable"]
                ):
                    raise AssertionError("Wrong evaluation factor or model")
                if [e["seed"] for e in r["episodes"]] != list(range(94000, 94500)):
                    raise AssertionError("Wrong validation seed set")
                for e in r["episodes"]:
                    if (
                        e["td_abs_mean"] != 0
                        or e["bonus_reward"] != bonus * int(e["won"])
                        or e["learning_reward"] != e["score"] + e["bonus_reward"]
                        or sum(e["action_counts"]) != e["length"]
                        or sum((e["won"], e["game_over"], e["truncated"])) != 1
                    ):
                        raise AssertionError("Evaluation ledger inconsistent")
                data[mix][condition][seed] = r
                seconds += r["inference_seconds"]
                steps += sum(e["length"] for e in r["episodes"])
            timing[mix][condition] = {
                "seconds": seconds,
                "games": 5000,
                "steps": steps,
                "milliseconds_per_game": seconds / 5,
                "microseconds_per_action": seconds / steps * 1e6,
            }
        for seed in SEEDS:
            for a, b in (("U0", "U1"), ("B0", "B1")):
                if data[mix][a][seed]["model_sha256"] != data[mix][b][seed]["model_sha256"]:
                    raise AssertionError("Inference conditions do not share model")
    return data, timing


def contrasts(matrices):
    result = {}
    for bonus in (0, 1):
        for mix in MIXES:
            result[f"{mix}_B{bonus}_minus_U{bonus}"] = (
                matrices[mix][f"B{bonus}"] - matrices[mix][f"U{bonus}"]
            )
    for bonus in (0, 1):
        result[f"interaction_infer{4096 * bonus}_p1_minus_p0"] = (
            result[f"p1_B{bonus}_minus_U{bonus}"] - result[f"p0_B{bonus}_minus_U{bonus}"]
        )
    if tuple(result) != COMPARISONS:
        raise AssertionError("Contrast order differs from registered family")
    return result


def analyze(root, output):
    if output.exists():
        raise FileExistsError(output)
    reg = verify(root)
    p = plan()
    training = training_summary(root)
    if sum(training[m]["new_shared_learning_games"] for m in MIXES) != 1000000:
        raise AssertionError("Incorrect new training budget")
    data, timing = load_evaluations(root)
    summaries = {
        m: {c: metrics([e for s in SEEDS for e in data[m][c][s]["episodes"]]) for c in CONDITIONS}
        for m in MIXES
    }
    per_seed = {
        str(s): {m: {c: metrics(data[m][c][s]["episodes"]) for c in CONDITIONS} for m in MIXES}
        for s in SEEDS
    }
    comparisons = {}
    for metric in ("won", "score"):
        matrices = {
            m: {
                c: np.array([[e[metric] for e in data[m][c][s]["episodes"]] for s in SEEDS], float)
                for c in CONDITIONS
            }
            for m in MIXES
        }
        comparisons[metric] = {
            n: summarize(d, resamples=p["bootstrap_resamples"], seed=p["analysis_seed"])
            for n, d in contrasts(matrices).items()
        }
    compact = {
        metric: {
            name: {k: v for k, v in r.items() if k != "paired_differences"}
            for name, r in group.items()
        }
        for metric, group in comparisons.items()
    }
    summary = {
        "base_commit": "2e545c7",
        "plan": p,
        "training": training,
        "summaries": summaries,
        "seed_metrics": per_seed,
        "comparisons": compact,
        "inference_timing": timing,
        "new_shared_training_games": 1000000,
        "historical_replay_games": 500000,
        "historical_replay_learning_updates": 0,
        "evaluation_cases": 60000,
        "old_teacher_models": len(reg["teachers"]),
        "old_p05_models": len(reg["p05_models"]),
        "legacy_files_attributes_verified": len(reg["legacy"]),
        "permitted_legacy_sha_verified": sum("sha256" in r for r in reg["legacy"].values()),
        "final_sets_used": False,
        "retained_sha256": {
            path.as_posix(): sha(path) for path in sorted(root.rglob("*")) if path.is_file()
        },
    }
    output.mkdir(parents=True)
    write_json(output / "study-summary.json", summary)
    write_json(output / "paired-differences.json", comparisons)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    x = np.arange(3)
    for condition in CONDITIONS:
        axes[0].plot(
            x,
            [100 * summaries[m][condition]["reach_rates"]["2048"] for m in MIXES],
            "o-",
            label=condition,
        )
    axes[0].set(
        xticks=x,
        xticklabels=["0", "0.5", "1"],
        xlabel="Probability of B1 teacher",
        ylabel="2048 reach rate (%)",
    )
    axes[0].legend()
    for bonus in (0, 1):
        axes[1].plot(
            x,
            [
                100 * comparisons["won"][f"{m}_B{bonus}_minus_U{bonus}"]["mean_difference"]
                for m in MIXES
            ],
            "o-",
            label=f"Inference bonus {4096 * bonus}",
        )
    axes[1].axhline(0, color="grey", ls="--")
    axes[1].set(
        xticks=x,
        xticklabels=["0", "0.5", "1"],
        xlabel="Probability of B1 teacher",
        ylabel="B minus U (percentage points)",
    )
    axes[1].legend()
    fig.savefig(output / "teacher-mixtures.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(11, 6), constrained_layout=True)
    for i, (_name, r) in enumerate(comparisons["won"].items()):
        ci = r["intervals"]["bonferroni99_375"]
        point = 100 * r["mean_difference"]
        a = np.array(ci["seed_t"]) * 100
        b = np.array(ci["crossed_bootstrap"]) * 100
        ax.errorbar(point, i, xerr=[[point - a[0]], [a[1] - point]], fmt="o", color="C0", capsize=4)
        ax.plot(b, [i + 0.09, i + 0.09], color="C1")
    ax.axvline(0, color="grey", ls="--")
    ax.plot([], [], "o-", color="C0", label="Learning seed t")
    ax.plot([], [], color="C1", label="Crossed bootstrap")
    ax.set(
        yticks=range(8),
        yticklabels=list(COMPARISONS),
        xlabel="2048 rate difference (pp)",
        title="Eight prespecified comparisons: Bonferroni 99.375% intervals",
    )
    ax.legend(fontsize=8)
    fig.savefig(output / "comparisons.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4.5), constrained_layout=True)
    for mix in MIXES:
        d = training[mix]["totals"]
        ax.plot(range(17), np.asarray(d["empty_cells_hist"]) / d["steps"], "o-", label=mix)
    ax.set(
        xlabel="Empty cells before action",
        ylabel="Fraction of visited decision states",
        title="Teacher experience: occupancy distribution",
    )
    ax.legend()
    fig.savefig(output / "experience-occupancy.png", dpi=160)
    plt.close(fig)
    print(
        json.dumps(
            {
                "summaries": summaries,
                "comparisons": compact["won"],
                "training": {m: training[m]["totals"] for m in MIXES},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/phase3g"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/phase3g"))
    args = parser.parse_args()
    analyze(args.root, args.output)
