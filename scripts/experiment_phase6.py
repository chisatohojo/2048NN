"""Fixed Phase 6 pilot, bounded training and independent development/report evaluation."""

import hashlib
import json
import os
import sys
import time
import uuid
from pathlib import Path

for variable in (
    "NUMBA_NUM_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[variable] = "1"

# Thread limits must be set before NumPy/Numba are imported.
import numpy as np  # noqa: E402
import psutil  # noqa: E402

from learning_2048_phase4.protocol import load, path_for  # noqa: E402
from learning_2048_phase6.model import load_checkpoint, rollout, save_checkpoint  # noqa: E402

ROOT = Path("runs/phase6-main")
PLAN = Path("configs/phase6-plan.json")
SUMMARY = Path("artifacts/phase6")


def validate_plan(plan):
    limits = {
        "maximum_training_games_including_retries": 250000,
        "maximum_training_steps_including_retries": 100000000,
        "maximum_session_wall_seconds": 10800,
        "maximum_rss_bytes": 1073741824,
        "maximum_artifact_bytes": 5368709120,
        "max_steps": 4000,
        "cpu_threads": 2,
    }
    for key, upper in limits.items():
        if type(plan[key]) is not int or not 0 < plan[key] <= upper:
            raise ValueError(f"Unsafe plan limit: {key}")
    if plan["cpu_threads"] != 1:
        raise ValueError("This experiment requires one CPU thread")
    if (
        len(plan["training_model_indices"]) * 2 * plan["games_per_condition"] * plan["max_steps"]
        > plan["maximum_training_steps_including_retries"]
    ):
        raise ValueError("Worst-case planned actions exceed the budget")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def append(path, item):
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(item, sort_keys=True, allow_nan=False) + "\n")
        f.flush()


def metrics(rows):
    scores = np.asarray([x["score"] for x in rows], dtype=np.float64)
    steps = np.asarray([x["steps"] for x in rows], dtype=np.float64)
    maximum = [x["max_tile"] for x in rows]
    return {
        "games": len(rows),
        "mean_score": float(np.mean(scores)),
        "median_score": float(np.median(scores)),
        "mean_steps": float(np.mean(steps)),
        "reached_2048": sum(x >= 2048 for x in maximum) / len(rows),
        "reached_4096": sum(x >= 4096 for x in maximum) / len(rows),
        "reached_8192": sum(x >= 8192 for x in maximum) / len(rows),
        "truncation_rate": sum(x["truncated"] for x in rows) / len(rows),
        "game_over_rate": sum(x["game_over"] for x in rows) / len(rows),
        "max_tile_counts": {str(k): maximum.count(k) for k in sorted(set(maximum))},
        "reached_4096_given_2048": (
            sum(x >= 4096 for x in maximum) / sum(x >= 2048 for x in maximum)
            if any(x >= 2048 for x in maximum)
            else None
        ),
        "mean_empty_at_2048": (
            float(np.mean([x["empty2048"] for x in rows if x["first2048"] >= 0]))
            if any(x["first2048"] >= 0 for x in rows)
            else None
        ),
        "positions_at_2048": {str(i): sum(x["position2048"] == i for x in rows) for i in range(16)},
    }


def write_new_json(path, item):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(item, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def existing_usage(journal, reservations=None):
    games = steps = 0
    sessions = {}
    completed_attempts = set()
    if journal.exists():
        with journal.open(encoding="utf-8") as stream:
            for line in stream:
                x = json.loads(line)
                games += 1
                steps += x["steps"]
                if "attempt_id" in x:
                    completed_attempts.add(x["attempt_id"])
                sessions[x["session"]] = max(sessions.get(x["session"], 0), x["wall_seconds"])
    if reservations is not None and reservations.exists():
        with reservations.open(encoding="utf-8") as stream:
            for line in stream:
                x = json.loads(line)
                sessions[x["session"]] = max(sessions.get(x["session"], 0), x["wall_seconds"])
                if x["attempt_id"] not in completed_attempts:
                    games += 1
                    steps += x["max_steps"]
    return games, steps, sum(sessions.values())


def evaluate(weights, start_seed, games, *, goal, path):
    rows = []
    weights.flags.writeable = False
    with path.open("x", encoding="utf-8") as stream:
        for i in range(games):
            row = rollout(weights, start_seed + i, goal=goal, max_steps=4000, bonus4096=0)
            del row["actions"]
            stream.write(json.dumps(row, sort_keys=True) + "\n")
            rows.append(row)
    return metrics(rows)


def main():
    plan = json.loads(PLAN.read_text(encoding="utf-8-sig"))
    validate_plan(plan)
    ROOT.mkdir(parents=True, exist_ok=True)
    manifest = ROOT / "manifest.json"
    sources = {
        str(i): {"path": str(path_for("B", i)), "sha256": sha(path_for("B", i))} for i in range(10)
    }
    registered = {"plan_sha256": sha(PLAN), "source_models": sources}
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != registered:
            raise ValueError("Plan or source model changed; refusing resume")
    else:
        write_new_json(manifest, registered)
    journal = ROOT / "training.jsonl"
    reservations = ROOT / "training-reservations.jsonl"
    used_games, used_steps, previous_wall = existing_usage(journal, reservations)
    start = time.monotonic()
    session = uuid.uuid4().hex
    process = psutil.Process()
    peak_rss = process.memory_info().rss

    def guard():
        nonlocal peak_rss
        peak_rss = max(peak_rss, process.memory_info().rss)
        if peak_rss > plan["maximum_rss_bytes"]:
            raise RuntimeError("Safety stop: RSS exceeded 1 GiB")
        if used_games >= plan["maximum_training_games_including_retries"]:
            raise RuntimeError("Safety stop: game budget exhausted")
        if used_steps + plan["max_steps"] > plan["maximum_training_steps_including_retries"]:
            raise RuntimeError("Safety stop: action budget exhausted")
        if previous_wall + time.monotonic() - start > plan["maximum_session_wall_seconds"]:
            raise RuntimeError("Safety stop: conservative wall-time limit reached")
        if used_games % 100 == 0:
            size = sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())
            if size > plan["maximum_artifact_bytes"] - 25_000_000:
                raise RuntimeError("Safety stop: output budget almost exhausted")

    def train(index, condition, until):
        nonlocal used_games, used_steps
        folder = ROOT / f"model-{index}" / condition
        folder.mkdir(parents=True, exist_ok=True)
        available = sorted(folder.glob("checkpoint-*.npz"))
        if available:
            weights, info = load_checkpoint(available[-1])
            if (
                info["source_sha256"] != sources[str(index)]["sha256"]
                or info["condition"] != condition
                or info["model_index"] != index
                or info["plan_sha256"] != sha(PLAN)
                or info["games"] not in plan["checkpoints"]
                or available[-1].name != f"checkpoint-{info['games']:06d}.npz"
                or info["next_seed"]
                != plan["train_seed_start"] + index * plan["train_seed_stride"] + info["games"]
                or info["training_goal"] != plan["goal_training"]
                or info["max_steps"] != plan["max_steps"]
                or info["alpha"] != plan["alpha"]
                or info["bonus2048"] != plan["bonus_2048"]
                or info["bonus4096"] != (plan["bonus_4096_training_C"] if condition == "C" else 0)
                or not info["games"] <= info["updates"] <= info["games"] * plan["max_steps"]
                or info["learning_reward_sum"] < info["game_score_sum"]
            ):
                raise ValueError("Checkpoint provenance mismatch")
            completed = info["games"]
            total_score = info["game_score_sum"]
            total_reward = info["learning_reward_sum"]
            total_updates = info["updates"]
        else:
            weights = load("B", index).weights.copy()
            completed = total_score = total_reward = total_updates = 0
        if completed > until:
            return
        for n in range(completed, until):
            guard()
            seed = plan["train_seed_start"] + index * plan["train_seed_stride"] + n
            bonus = plan["bonus_4096_training_C"] if condition == "C" else 0
            attempt_id = uuid.uuid4().hex
            append(
                reservations,
                {
                    "attempt_id": attempt_id,
                    "session": session,
                    "wall_seconds": time.monotonic() - start,
                    "max_steps": plan["max_steps"],
                    "seed": seed,
                },
            )
            ep_start = time.monotonic()
            result = rollout(
                weights,
                seed,
                goal=plan["goal_training"],
                max_steps=plan["max_steps"],
                bonus4096=bonus,
                learning=True,
                alpha=plan["alpha"],
            )
            elapsed = time.monotonic() - ep_start
            used_games += 1
            used_steps += result["steps"]
            total_score += result["score"]
            total_reward += result["learning_reward"]
            total_updates += result["steps"]
            del result["actions"]
            append(
                journal,
                {
                    **result,
                    "session": session,
                    "attempt_id": attempt_id,
                    "condition": condition,
                    "model": index,
                    "game_index": n,
                    "seconds": elapsed,
                    "wall_seconds": time.monotonic() - start,
                },
            )
            if n + 1 in plan["checkpoints"]:
                meta = {
                    "model_index": index,
                    "condition": condition,
                    "games": n + 1,
                    "next_seed": seed + 1,
                    "updates": total_updates,
                    "game_score_sum": total_score,
                    "learning_reward_sum": total_reward,
                    "training_goal": plan["goal_training"],
                    "alpha": plan["alpha"],
                    "bonus2048": plan["bonus_2048"],
                    "bonus4096": bonus,
                    "max_steps": plan["max_steps"],
                    "source_sha256": sources[str(index)]["sha256"],
                    "plan_sha256": sha(PLAN),
                    "rng": "independent PCG64 per episode seed",
                }
                checkpoint = folder / f"checkpoint-{n + 1:06d}.npz"
                checksum = save_checkpoint(checkpoint, weights, meta)
                print(
                    f"model={index} condition={condition} games={n + 1} steps={total_updates} "
                    f"sha256={checksum[:12]} rss_mib={peak_rss / 1048576:.1f}",
                    flush=True,
                )

    for index in range(3):
        for condition in ("B", "C"):
            train(index, condition, plan["pilot_games_per_condition"])
    pilot_file = ROOT / "pilot-validation.json"
    if not pilot_file.exists():
        pilot = {}
        for index in range(3):
            for condition in ("B", "C"):
                w, _ = load_checkpoint(
                    ROOT / f"model-{index}" / condition / "checkpoint-000100.npz"
                )
                p = ROOT / f"pilot-{index}-{condition}-{session}.jsonl"
                pilot[f"{index}/{condition}"] = evaluate(
                    w,
                    plan["validation_seed_start"],
                    plan["evaluation_games_per_model"],
                    goal=None,
                    path=p,
                )
        write_new_json(pilot_file, pilot)
    print("Pilot completed, fixed settings unchanged.", flush=True)
    for index in plan["training_model_indices"]:
        for condition in ("B", "C"):
            train(index, condition, plan["games_per_condition"])
    report_file = ROOT / "report-metrics.json"
    if not report_file.exists():
        result = {}
        for index in plan["baseline_model_indices"]:
            w = load("B", index).weights.copy()
            p = ROOT / f"report-A-{index}-continue-{session}.jsonl"
            result[f"A/{index}/continue"] = evaluate(
                w, plan["report_seed_start"], plan["evaluation_games_per_model"], goal=None, path=p
            )
            if index < len(plan["training_model_indices"]):
                p = ROOT / f"report-A-{index}-2048-{session}.jsonl"
                result[f"A/{index}/2048"] = evaluate(
                    w,
                    plan["report_seed_start"],
                    plan["evaluation_games_per_model"],
                    goal=2048,
                    path=p,
                )
                for condition in ("B", "C"):
                    w, _ = load_checkpoint(
                        ROOT / f"model-{index}" / condition / "checkpoint-002000.npz"
                    )
                    for label, goal in (("continue", None), ("2048", 2048)):
                        p = ROOT / f"report-{condition}-{index}-{label}-{session}.jsonl"
                        result[f"{condition}/{index}/{label}"] = evaluate(
                            w,
                            plan["report_seed_start"],
                            plan["evaluation_games_per_model"],
                            goal=goal,
                            path=p,
                        )
        write_new_json(report_file, result)
    if any(sha(info["path"]) != info["sha256"] for info in sources.values()):
        raise RuntimeError("Protected source model changed")
    summary = {
        "plan": plan,
        "source_models": sources,
        "training_games_executed": used_games,
        "training_steps_executed": used_steps,
        "wall_seconds": previous_wall + time.monotonic() - start,
        "peak_rss_bytes": peak_rss,
        "pilot_validation": json.loads(pilot_file.read_text(encoding="utf-8")),
        "report": json.loads(report_file.read_text(encoding="utf-8")),
    }
    SUMMARY.mkdir(parents=True, exist_ok=True)
    destination = SUMMARY / "summary.json"
    if destination.exists():
        previous = json.loads(destination.read_text(encoding="utf-8"))
        for key in (
            "plan",
            "source_models",
            "training_games_executed",
            "training_steps_executed",
            "report",
        ):
            if previous[key] != summary[key]:
                raise ValueError("Existing summary differs; refusing to overwrite")
        summary = previous
        print("Existing completed study verified; no output was overwritten.", flush=True)
    else:
        write_new_json(destination, summary)
    print(
        "SUMMARY",
        json.dumps(
            {
                "games": used_games,
                "steps": used_steps,
                "seconds": summary["wall_seconds"],
                "peak_rss": summary["peak_rss_bytes"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"SAFETY STOP: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        raise
