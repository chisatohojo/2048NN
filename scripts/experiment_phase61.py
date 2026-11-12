"""Fixed, bounded comparison of inherited V1 and migrated V2 afterstate TD."""

import hashlib
import json
import os
import sys
import time
import uuid
from pathlib import Path

for name in (
    "NUMBA_NUM_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[name] = "1"

import numpy as np  # noqa: E402
import psutil  # noqa: E402

from learning_2048_phase6 import kernel as v1  # noqa: E402
from learning_2048_phase6.model import load_checkpoint as load_v1  # noqa: E402
from learning_2048_phase6.model import rollout as rollout_v1  # noqa: E402
from learning_2048_phase6.model import save_checkpoint as save_v1  # noqa: E402
from learning_2048_phase14 import kernel as original  # noqa: E402
from learning_2048_phase61 import kernel as v2  # noqa: E402
from learning_2048_phase61.model import load_checkpoint as load_v2  # noqa: E402
from learning_2048_phase61.model import migrate  # noqa: E402
from learning_2048_phase61.model import rollout as rollout_v2  # noqa: E402
from learning_2048_phase61.model import save_checkpoint as save_v2  # noqa: E402
from scripts.experiment_phase6 import (  # noqa: E402
    append,
    existing_usage,
    metrics,
    sha,
    write_new_json,
)

ROOT = Path("runs/phase61-main")
PLAN = Path("configs/phase61-plan.json")
OUT = Path("artifacts/phase61")


def validate_plan(plan):
    limits = {
        "max_training_games": 100000,
        "max_training_steps": 120000000,
        "max_wall_seconds": 7200,
        "max_rss_bytes": 1073741824,
        "max_output_bytes": 2147483648,
        "max_steps": 4000,
        "cpu_threads": 2,
        "games_per_condition": 10000,
    }
    for key, maximum in limits.items():
        if type(plan[key]) is not int or not 0 < plan[key] <= maximum:
            raise ValueError(f"Unsafe plan limit: {key}")
    if plan["cpu_threads"] != 1 or len(plan["training_indices"]) != 5:
        raise ValueError("Fixed experiment requires one thread and five models")
    if plan["games_per_condition"] * 10 > plan["max_training_games"]:
        raise ValueError("Planned game count exceeds limit")
    if plan["games_per_condition"] * 10 * plan["max_steps"] > plan["max_training_steps"]:
        raise ValueError("Worst-case actions exceed limit")


def source_path(index):
    return Path(f"runs/phase6-main/model-{index}/B/checkpoint-002000.npz")


def audit(plan, sources):
    path = ROOT / "migration-audit.json"
    if path.exists():
        result = json.loads(path.read_text(encoding="utf-8"))
        if result["plan_sha256"] != sha(PLAN) or result["sources"] != sources:
            raise ValueError("Migration audit provenance mismatch")
        return result
    rng = np.random.default_rng(plan["audit_seed_start"])
    report = {}
    for index in plan["training_indices"]:
        source, meta = load_v1(source_path(index))
        if (
            meta.get("condition") != "B"
            or meta.get("model_index") != index
            or meta.get("games") != 2000
            or meta.get("bonus4096") != 0
            or meta.get("training_goal") != 4096
        ):
            raise ValueError("Invalid or missing Phase 6 B checkpoint")
        before = hashlib.sha256(source.tobytes()).hexdigest()
        new = migrate(source)
        for _ in range(2000):
            board = rng.integers(0, 22, size=16, dtype=np.int8)
            if v1.value(source, board) != v2.value(new, board):
                raise AssertionError("Migration value differs")
            boards, gains, legal = v1.candidates(board)
            q1 = v1.action_values(source, board, boards, gains, legal, 0, False, False, 0)
            q2 = v2.action_values(new, board, boards, gains, legal, 0, False, False, 0)
            if not np.array_equal(q1, q2):
                raise AssertionError("Migration action values differ")
            if legal.any() and original.choose(q1, legal, 0.314) != original.choose(
                q2, legal, 0.314
            ):
                raise AssertionError("Migration chosen action differs")
        for goal in (2048, None):
            for j in range(20):
                seed = plan["audit_seed_start"] + j
                x = rollout_v1(source, seed, goal=goal)
                y = rollout_v2(new, seed, goal=goal)
                if x != y:
                    raise AssertionError("Migration game trajectory differs")
        if hashlib.sha256(source.tobytes()).hexdigest() != before:
            raise AssertionError("Source weights changed")
        report[str(index)] = {
            "boards": 2000,
            "episodes": 40,
            "values_actions_identical": True,
            "source_weight_sha256": before,
            "v1_bytes": source.nbytes,
            "v2_bytes": new.nbytes,
        }
        print(f"migration audit model {index}: exact", flush=True)
    result = {
        "plan_sha256": sha(PLAN),
        "sources": sources,
        "models": report,
        "high_ranks_tested": "0..21, including 2048 through >32768",
    }
    write_new_json(path, result)
    return result


def evaluate(weights, condition, seed_start, count, goal, path):
    fn = rollout_v1 if condition == "A" else rollout_v2
    rows = []
    weights.flags.writeable = False
    with path.open("x", encoding="utf-8") as stream:
        for j in range(count):
            row = fn(weights, seed_start + j, goal=goal, max_steps=4000)
            del row["actions"]
            stream.write(json.dumps(row, sort_keys=True) + "\n")
            rows.append(row)
    return metrics(rows)


def main():
    plan = json.loads(PLAN.read_text(encoding="utf-8-sig"))
    validate_plan(plan)
    ROOT.mkdir(parents=True, exist_ok=True)
    sources = {
        str(i): {"path": str(source_path(i)), "sha256": sha(source_path(i))}
        for i in plan["training_indices"]
    }
    manifest = {"plan_sha256": sha(PLAN), "sources": sources}
    mf = ROOT / "manifest.json"
    if mf.exists():
        if json.loads(mf.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Plan or source checkpoint changed")
    else:
        write_new_json(mf, manifest)
    audit_result = audit(plan, sources)
    journal, reservations = ROOT / "training.jsonl", ROOT / "reservations.jsonl"
    games, steps, elapsed_before = existing_usage(journal, reservations)
    session, started = uuid.uuid4().hex, time.monotonic()
    process = psutil.Process()
    peak = process.memory_info().rss

    def guard():
        nonlocal peak
        peak = max(peak, process.memory_info().rss)
        if peak > plan["max_rss_bytes"]:
            raise RuntimeError("Safety stop: RSS")
        if games >= plan["max_training_games"]:
            raise RuntimeError("Safety stop: game count")
        if steps + plan["max_steps"] > plan["max_training_steps"]:
            raise RuntimeError("Safety stop: action count")
        if elapsed_before + time.monotonic() - started > plan["max_wall_seconds"]:
            raise RuntimeError("Safety stop: time")
        if games % 100 == 0:
            size = sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())
            if size > plan["max_output_bytes"] - 30000000:
                raise RuntimeError("Safety stop: disk")

    def train(index, condition, until):
        nonlocal games, steps
        folder = ROOT / f"model-{index}" / condition
        folder.mkdir(parents=True, exist_ok=True)
        existing = sorted(folder.glob("checkpoint-*.npz"))
        load_fn = load_v1 if condition == "A" else load_v2
        save_fn = save_v1 if condition == "A" else save_v2
        run_fn = rollout_v1 if condition == "A" else rollout_v2
        if existing:
            weights, info = load_fn(existing[-1])
            if (
                info.get("source_sha256") != sources[str(index)]["sha256"]
                or info.get("plan_sha256") != sha(PLAN)
                or info.get("condition") != condition
                or info.get("model_index") != index
                or info.get("goal") != plan["training_goal"]
                or info.get("alpha") != plan["alpha"]
                or info.get("max_steps") != plan["max_steps"]
                or info.get("bonus2048") != plan["bonus2048"]
                or info.get("bonus4096") != plan["bonus4096"]
                or info.get("migration") != ("identity" if condition == "A" else plan["migration"])
                or info.get("games") not in (0, *plan["checkpoints"])
                or not info["games"] <= info["updates"] <= info["games"] * plan["max_steps"]
                or info["learning_reward_sum"] < info["game_score_sum"]
                or info.get("next_seed")
                != plan["training_seed_start"]
                + index * plan["training_seed_stride"]
                + info["games"]
                or existing[-1].name != f"checkpoint-{info['games']:06d}.npz"
            ):
                raise ValueError("Checkpoint provenance mismatch")
            completed, updates = info["games"], info["updates"]
            score_sum, reward_sum = info["game_score_sum"], info["learning_reward_sum"]
        else:
            source, _ = load_v1(source_path(index))
            weights = source.copy() if condition == "A" else migrate(source)
            completed = updates = score_sum = reward_sum = 0
            meta = {
                "model_index": index,
                "condition": condition,
                "games": 0,
                "updates": 0,
                "game_score_sum": 0,
                "learning_reward_sum": 0,
                "next_seed": plan["training_seed_start"] + index * plan["training_seed_stride"],
                "goal": plan["training_goal"],
                "alpha": plan["alpha"],
                "bonus2048": 4096,
                "bonus4096": 0,
                "max_steps": plan["max_steps"],
                "plan_sha256": sha(PLAN),
                "source_sha256": sources[str(index)]["sha256"],
                "migration": "identity" if condition == "A" else plan["migration"],
            }
            save_fn(folder / "checkpoint-000000.npz", weights, meta)
        for n in range(completed, until):
            guard()
            seed = plan["training_seed_start"] + index * plan["training_seed_stride"] + n
            attempt = uuid.uuid4().hex
            append(
                reservations,
                {
                    "attempt_id": attempt,
                    "session": session,
                    "wall_seconds": time.monotonic() - started,
                    "max_steps": 4000,
                    "seed": seed,
                },
            )
            st = time.monotonic()
            row = run_fn(
                weights,
                seed,
                goal=plan["training_goal"],
                max_steps=4000,
                learning=True,
                alpha=plan["alpha"],
            )
            seconds = time.monotonic() - st
            games += 1
            steps += row["steps"]
            updates += row["steps"]
            score_sum += row["score"]
            reward_sum += row["learning_reward"]
            del row["actions"]
            append(
                journal,
                {
                    **row,
                    "session": session,
                    "attempt_id": attempt,
                    "condition": condition,
                    "model": index,
                    "game_index": n,
                    "seconds": seconds,
                    "wall_seconds": time.monotonic() - started,
                },
            )
            if n + 1 in plan["checkpoints"]:
                meta = {
                    "model_index": index,
                    "condition": condition,
                    "games": n + 1,
                    "updates": updates,
                    "game_score_sum": score_sum,
                    "learning_reward_sum": reward_sum,
                    "next_seed": seed + 1,
                    "goal": plan["training_goal"],
                    "alpha": plan["alpha"],
                    "bonus2048": 4096,
                    "bonus4096": 0,
                    "max_steps": 4000,
                    "plan_sha256": sha(PLAN),
                    "source_sha256": sources[str(index)]["sha256"],
                    "migration": "identity" if condition == "A" else plan["migration"],
                }
                digest = save_fn(folder / f"checkpoint-{n + 1:06d}.npz", weights, meta)
                print(
                    f"model={index} condition={condition} games={n + 1} updates={updates} "
                    f"sha={digest[:12]} rss_mib={peak / 1048576:.1f}",
                    flush=True,
                )

    for i in range(3):
        for c in ("A", "B"):
            train(i, c, plan["pilot_games"])
    pilot_path = ROOT / "pilot-validation.json"
    if not pilot_path.exists():
        pilot = {}
        for i in range(3):
            for c in ("A", "B"):
                w, _ = (load_v1 if c == "A" else load_v2)(
                    ROOT / f"model-{i}" / c / "checkpoint-000100.npz"
                )
                pilot[f"{i}/{c}"] = evaluate(
                    w,
                    c,
                    plan["validation_seed_start"],
                    plan["pilot_evaluation_games"],
                    None,
                    ROOT / f"pilot-{i}-{c}-{session}.jsonl",
                )
        write_new_json(pilot_path, pilot)
    print("Pilot complete, fixed settings unchanged.", flush=True)
    for i in plan["training_indices"]:
        for c in ("A", "B"):
            train(i, c, plan["games_per_condition"])
    report_path = ROOT / "report-metrics.json"
    if not report_path.exists():
        report = {}
        for i in plan["training_indices"]:
            for c, checkpoint in (
                ("initial", "checkpoint-000000.npz"),
                ("A", "checkpoint-003000.npz"),
                ("B", "checkpoint-003000.npz"),
            ):
                kind = "A" if c == "initial" else c
                w, _ = (load_v1 if kind == "A" else load_v2)(
                    ROOT / f"model-{i}" / kind / checkpoint
                )
                for label, goal in (("continue", None), ("2048", 2048)):
                    report[f"{c}/{i}/{label}"] = evaluate(
                        w,
                        kind,
                        plan["report_seed_start"],
                        plan["report_evaluation_games"],
                        goal,
                        ROOT / f"report-{c}-{i}-{label}-{session}.jsonl",
                    )
        write_new_json(report_path, report)
    if any(sha(v["path"]) != v["sha256"] for v in sources.values()):
        raise RuntimeError("Source model changed")
    summary = {
        "plan": plan,
        "sources": sources,
        "audit": audit_result,
        "training_games_executed": games,
        "training_steps_executed": steps,
        "wall_seconds": elapsed_before + time.monotonic() - started,
        "peak_rss_bytes": peak,
        "pilot": json.loads(pilot_path.read_text(encoding="utf-8")),
        "report": json.loads(report_path.read_text(encoding="utf-8")),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    destination = OUT / "summary.json"
    if destination.exists():
        previous = json.loads(destination.read_text(encoding="utf-8"))
        for key in (
            "plan",
            "sources",
            "training_games_executed",
            "training_steps_executed",
            "report",
        ):
            if previous[key] != summary[key]:
                raise ValueError("Existing summary differs")
        summary = previous
        print("Completed study verified; no overwrite.", flush=True)
    else:
        write_new_json(destination, summary)
    print(
        "SUMMARY",
        json.dumps(
            {
                "games": games,
                "steps": steps,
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
