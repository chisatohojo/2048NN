"""Fixed mixed-curriculum experiment with checkpointed shared budget."""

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

import numpy as np  # noqa: E402
import psutil  # noqa: E402

from learning_2048_phase6 import kernel as v1  # noqa: E402
from learning_2048_phase6.model import load_checkpoint as load_v1  # noqa: E402
from learning_2048_phase6.model import rollout as rollout_v1  # noqa: E402
from learning_2048_phase6.model import save_checkpoint as save_v1  # noqa: E402
from learning_2048_phase61 import kernel as v2  # noqa: E402
from learning_2048_phase61.model import load_checkpoint as load_v2  # noqa: E402
from learning_2048_phase61.model import migrate  # noqa: E402
from learning_2048_phase61.model import rollout as rollout_v2  # noqa: E402
from learning_2048_phase61.model import save_checkpoint as save_v2  # noqa: E402
from learning_2048_phase62.kernel import episode  # noqa: E402
from learning_2048_phase62.states import validate_state, verify_resume  # noqa: E402
from learning_2048_phase63.branch import branch_state, choose_start  # noqa: E402
from scripts.experiment_phase6 import (  # noqa: E402
    append,
    existing_usage,
    metrics,
    sha,
    write_new_json,
)

ROOT = Path("runs/phase63-main")
COLLECTION = Path("runs/phase62-collection/selected.json")
PLAN = Path("configs/phase63-plan.json")
OUT = Path("artifacts/phase63")
CONDITIONS = {"A": (2, 0.0), "B": (2, 0.1), "C": (2, 0.25)}


def validate_plan(plan):
    limits = {
        "max_wall_seconds": 7200,
        "max_rss_bytes": 1073741824,
        "max_output_bytes": 2147483648,
        "max_training_episodes": 100000,
        "max_total_updates": 15000000,
        "max_steps_episode": 4000,
        "cpu_threads": 2,
    }
    for key, maximum in limits.items():
        if type(plan[key]) is not int or not 0 < plan[key] <= maximum:
            raise ValueError(f"Unsafe limit: {key}")
    if plan["cpu_threads"] != 1 or plan["model_indices"] != [0, 1, 2, 3, 4]:
        raise ValueError("Experiment requires one CPU thread and fixed five model indices")
    if plan["updates_per_cell"] * 15 > plan["max_total_updates"]:
        raise ValueError("Requested updates exceed budget")
    if (
        plan["checkpoint_updates"] != [250000, 500000, 750000, 1000000]
        or plan["updates_per_cell"] != 1000000
        or plan["bonus2048"] != 4096
        or plan["bonus4096"] != 0
        or plan["goal_training"] != 8192
        or plan["alpha"] != 0.1
    ):
        raise ValueError("Unexpected fixed experiment settings")
    if (
        plan["conditions"]
        != {
            "A": "V2 normal 100%",
            "B": "V2 normal 90% + branch 10%",
            "C": "V2 normal 75% + branch 25%",
        }
        or plan["train_seed_start"] != 40_000_000_000_000
        or plan["report_seed_start"] != 42_000_000_000_000
        or plan["report_games_per_model"] != 200
        or plan["comparison"] != ["B-A", "C-A", "C-B"]
    ):
        raise ValueError("Unexpected curriculum or seed settings")


def source_path(index):
    return Path(f"runs/phase61-main/model-{index}/A/checkpoint-003000.npz")


def evaluate(weights, version, start, count, goal, path, check=None):
    fn = rollout_v1 if version == 1 else rollout_v2
    weights.flags.writeable = False
    rows = []
    with path.open("x", encoding="utf-8") as stream:
        for j in range(count):
            if check is not None and j % 50 == 0:
                check()
            row = fn(weights, start + j, goal=goal, max_steps=4000)
            del row["actions"]
            stream.write(json.dumps(row, sort_keys=True) + "\n")
            rows.append(row)
    return metrics(rows)


def main():
    plan = json.loads(PLAN.read_text(encoding="utf-8-sig"))
    validate_plan(plan)
    collection = json.loads(COLLECTION.read_text(encoding="utf-8"))
    sources = {
        str(i): {"path": str(source_path(i)), "sha256": sha(source_path(i))}
        for i in plan["model_indices"]
    }
    if collection["sources"] != sources:
        raise ValueError("Collected states and starting models differ")
    states = {}
    for i in plan["model_indices"]:
        w, info = load_v1(source_path(i))
        if (
            info.get("model_index") != i
            or info.get("condition") != "A"
            or info.get("games") != 3000
        ):
            raise ValueError("Invalid initial model")
        if len(collection["selected"][str(i)]) != 20:
            raise ValueError("Insufficient selected authentic states")
        states[i] = []
        for ordinal, record in enumerate(collection["selected"][str(i)]):
            path = Path(record["path"])
            if sha(path) != record["state_sha256"]:
                raise ValueError("Authentic state changed")
            state = json.loads(path.read_text(encoding="utf-8"))
            validate_state(state)
            if (
                state["source_index"] != i
                or state["source_model_sha256"] != sources[str(i)]["sha256"]
            ):
                raise ValueError("State/source identity mismatch")
            verify_resume(state, w, state["remaining_actions"])
            if ordinal % 5 != 0:
                states[i].append(state)
    ROOT.mkdir(parents=True, exist_ok=True)
    manifest = {"plan_sha256": sha(PLAN), "collection_sha256": sha(COLLECTION), "sources": sources}
    mf = ROOT / "manifest.json"
    if mf.exists():
        if json.loads(mf.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Study provenance changed")
    else:
        write_new_json(mf, manifest)
    audit_file = ROOT / "migration-audit.json"
    if not audit_file.exists():
        audit = {}
        rng = np.random.default_rng(17_300_000_000_000)
        for i in plan["model_indices"]:
            w, _ = load_v1(source_path(i))
            migrated = migrate(w)
            for _ in range(1000):
                board = rng.integers(0, 16, size=16, dtype=np.int8)
                if v1.value(w, board) != v2.value(migrated, board):
                    raise ValueError("Migration value mismatch")
                boards, gains, legal = v1.candidates(board)
                if not np.array_equal(
                    v1.action_values(w, board, boards, gains, legal, 0, False, False, 0),
                    v2.action_values(migrated, board, boards, gains, legal, 0, False, False, 0),
                ):
                    raise ValueError("Migration Q mismatch")
            for state in states[i]:
                x = episode(w, 17_300_000_000_100, version=1, initial_state=state, max_steps=100)
                y = episode(
                    migrated, 17_300_000_000_100, version=2, initial_state=state, max_steps=100
                )
                if x["actions"] != y["actions"] or x["final_board"] != y["final_board"]:
                    raise ValueError("Migration high-state trajectory mismatch")
            audit[str(i)] = {
                "random_boards": 1000,
                "authentic_states": len(states[i]),
                "value_action_trajectory_identical": True,
            }
        write_new_json(
            audit_file,
            {"plan_sha256": sha(PLAN), "collection_sha256": sha(COLLECTION), "models": audit},
        )
    else:
        audit = json.loads(audit_file.read_text(encoding="utf-8"))
        if audit["plan_sha256"] != sha(PLAN) or audit["collection_sha256"] != sha(COLLECTION):
            raise ValueError("Migration audit provenance mismatch")
    journal, reservations = ROOT / "training.jsonl", ROOT / "reservations.jsonl"
    games, steps, previous_wall = existing_usage(journal, reservations)
    started, session = time.monotonic(), uuid.uuid4().hex
    process = psutil.Process()
    peak = process.memory_info().rss

    def guard(next_cap):
        nonlocal peak
        peak = max(peak, process.memory_info().rss)
        if peak > plan["max_rss_bytes"]:
            raise RuntimeError("Safety stop: RSS")
        if games >= plan["max_training_episodes"]:
            raise RuntimeError("Safety stop: episode count")
        if steps + next_cap > plan["max_total_updates"]:
            raise RuntimeError("Safety stop: update budget")
        if previous_wall + time.monotonic() - started > plan["max_wall_seconds"]:
            raise RuntimeError("Safety stop: elapsed time")
        if games % 100 == 0:
            size = sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())
            if size > plan["max_output_bytes"] - 30000000:
                raise RuntimeError("Safety stop: disk")

    def train(i, condition):
        nonlocal games, steps
        version, high = CONDITIONS[condition]
        load_fn, save_fn = (load_v1, save_v1) if version == 1 else (load_v2, save_v2)
        folder = ROOT / f"model-{i}" / condition
        folder.mkdir(parents=True, exist_ok=True)
        files = sorted(folder.glob("checkpoint-*.npz"))
        if files:
            weights, info = load_fn(files[-1])
            if (
                info.get("study") != "phase63"
                or info.get("condition") != condition
                or info.get("model_index") != i
                or info.get("source_sha256") != sources[str(i)]["sha256"]
                or info.get("plan_sha256") != sha(PLAN)
                or info.get("collection_sha256") != sha(COLLECTION)
                or info.get("updates") not in (0, *plan["checkpoint_updates"])
                or files[-1].name != f"checkpoint-{info['updates']:07d}.npz"
                or info.get("next_seed")
                != plan["train_seed_start"] + i * plan["train_seed_stride"] + info["episodes"]
                or info.get("version") != version
                or info.get("high_start") != high
                or info.get("goal") != 8192
                or info.get("alpha") != 0.1
                or info.get("bonus2048") != 4096
                or info.get("bonus4096") != 0
                or info.get("migration")
                != ("identity" if version == 1 else "radix16_each_digit_min11_v1")
            ):
                raise ValueError("Checkpoint identity mismatch")
            updates, completed = info["updates"], info["episodes"]
            effective = info["effective_updates"]
            score_sum, reward_sum = info["game_score_sum"], info["learning_reward_sum"]
            board_visits = np.array(info["board_visits"], np.int64)
            tuple_visits = np.array(info["tuple_visits"], np.int64)
            board_changed = np.array(info["board_effective_updates"], np.int64)
            tuple_changed = np.array(info["tuple_effective_updates"], np.int64)
        else:
            w, _ = load_v1(source_path(i))
            weights = w.copy() if version == 1 else migrate(w)
            updates = completed = effective = score_sum = reward_sum = 0
            board_visits = np.zeros(3, np.int64)
            tuple_visits = np.zeros(3, np.int64)
            board_changed = np.zeros(3, np.int64)
            tuple_changed = np.zeros(3, np.int64)
        while updates < plan["updates_per_cell"]:
            boundary = next(x for x in plan["checkpoint_updates"] if x > updates)
            cap = min(plan["max_steps_episode"], boundary - updates)
            guard(cap)
            seed = plan["train_seed_start"] + i * plan["train_seed_stride"] + completed
            if seed >= plan["train_seed_start"] + (i + 1) * plan["train_seed_stride"]:
                raise RuntimeError("Training seed range exhausted")
            state_index = choose_start(seed, high, len(states[i]))
            selected = states[i][state_index] if state_index is not None else None
            branched = branch_state(selected, seed) if selected is not None else None
            attempt = uuid.uuid4().hex
            append(
                reservations,
                {
                    "session": session,
                    "attempt_id": attempt,
                    "seed": seed,
                    "max_steps": cap,
                    "wall_seconds": time.monotonic() - started,
                },
            )
            st = time.monotonic()
            row = episode(
                weights,
                seed,
                version=version,
                initial_state=branched,
                max_steps=cap,
                learning=True,
                alpha=plan["alpha"],
            )
            duration = time.monotonic() - st
            games += 1
            steps += row["steps"]
            updates += row["updates"]
            completed += 1
            effective += row["effective_updates"]
            score_sum += row["score_gained"]
            reward_sum += row["learning_reward"]
            board_visits += row["board_visits"]
            tuple_visits += row["tuple_visits"]
            board_changed += row["board_effective_updates"]
            tuple_changed += row["tuple_effective_updates"]
            del row["actions"]
            del row["final_board"]
            append(
                journal,
                {
                    **row,
                    "session": session,
                    "attempt_id": attempt,
                    "model": i,
                    "condition": condition,
                    "episode_index": completed - 1,
                    "state_index": state_index,
                    "state_seed": selected["seed"] if selected is not None else None,
                    "branch_seed": seed if selected is not None else None,
                    "seconds": duration,
                    "wall_seconds": time.monotonic() - started,
                    "budget_boundary": updates == boundary,
                },
            )
            if updates in plan["checkpoint_updates"]:
                info = {
                    "study": "phase63",
                    "condition": condition,
                    "model_index": i,
                    "version": version,
                    "high_start": high,
                    "episodes": completed,
                    "updates": updates,
                    "effective_updates": effective,
                    "next_seed": seed + 1,
                    "game_score_sum": score_sum,
                    "learning_reward_sum": reward_sum,
                    "goal": 8192,
                    "alpha": 0.1,
                    "bonus2048": 4096,
                    "bonus4096": 0,
                    "migration": "identity" if version == 1 else "radix16_each_digit_min11_v1",
                    "plan_sha256": sha(PLAN),
                    "collection_sha256": sha(COLLECTION),
                    "source_sha256": sources[str(i)]["sha256"],
                    "board_visits": board_visits.tolist(),
                    "tuple_visits": tuple_visits.tolist(),
                    "board_effective_updates": board_changed.tolist(),
                    "tuple_effective_updates": tuple_changed.tolist(),
                }
                digest = save_fn(folder / f"checkpoint-{updates:07d}.npz", weights, info)
                if "--smoke" in sys.argv and updates == 250000:
                    print("SMOKE_CHECKPOINT_OK", flush=True)
                    return
                print(
                    f"model={i} condition={condition} updates={updates} episodes={completed} "
                    f"effective={effective} sha={digest[:12]} rss_mib={peak / 1048576:.1f}",
                    flush=True,
                )

    def guard_evaluation():
        guard(0)
        size = sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())
        if size > plan["max_output_bytes"] - 30000000:
            raise RuntimeError("Safety stop: evaluation disk")

    if "--smoke" in sys.argv:
        train(0, "B")
        return
    for i in plan["model_indices"]:
        for condition in CONDITIONS:
            train(i, condition)
    report_file = ROOT / "report-metrics.json"
    if not report_file.exists():
        report = {}
        for i in plan["model_indices"]:
            for condition, (version, _) in CONDITIONS.items():
                weights, _ = (load_v1 if version == 1 else load_v2)(
                    ROOT / f"model-{i}" / condition / "checkpoint-1000000.npz"
                )
                for label, goal in (("continue", None), ("2048", 2048)):
                    report[f"{condition}/{i}/{label}"] = evaluate(
                        weights,
                        version,
                        plan["report_seed_start"],
                        plan["report_games_per_model"],
                        goal,
                        ROOT / f"report-{condition}-{i}-{label}-{session}.jsonl",
                        check=guard_evaluation,
                    )
        write_new_json(report_file, report)
    if any(sha(x["path"]) != x["sha256"] for x in sources.values()):
        raise RuntimeError("Starting model changed")
    summary = {
        "plan": plan,
        "sources": sources,
        "collection_sha256": sha(COLLECTION),
        "training_episodes_executed": games,
        "updates_executed": steps,
        "wall_seconds": previous_wall + time.monotonic() - started,
        "peak_rss_bytes": peak,
        "migration_audit": json.loads(audit_file.read_text(encoding="utf-8")),
        "report": json.loads(report_file.read_text(encoding="utf-8")),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    destination = OUT / "summary.json"
    if destination.exists():
        old = json.loads(destination.read_text(encoding="utf-8"))
        for k in (
            "plan",
            "sources",
            "collection_sha256",
            "training_episodes_executed",
            "updates_executed",
            "report",
        ):
            if old[k] != summary[k]:
                raise ValueError("Existing summary mismatch")
        summary = old
        print("Completed study verified; no overwrite", flush=True)
    else:
        write_new_json(destination, summary)
    print(
        "SUMMARY",
        json.dumps(
            {
                "episodes": games,
                "updates": steps,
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
