"""Collect and verify real 4096 states without changing source models."""

import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

for name in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import psutil  # noqa: E402

from learning_2048_phase6.model import load_checkpoint, rollout  # noqa: E402
from learning_2048_phase62.states import capture, validate_state, verify_resume  # noqa: E402
from scripts.experiment_phase6 import append, sha, write_new_json  # noqa: E402

ROOT = Path("runs/phase62-collection")
PLAN = Path("configs/phase62-collection.json")
OUT = Path("artifacts/phase62")


def source_path(i):
    return Path(f"runs/phase61-main/model-{i}/A/checkpoint-003000.npz")


def main():
    plan = json.loads(PLAN.read_text(encoding="utf-8-sig"))
    if (
        plan["cpu_threads"] != 1
        or plan["max_wall_seconds"] > 7200
        or plan["max_rss_bytes"] > 1073741824
        or plan["max_output_bytes"] > 2147483648
        or plan["max_candidates_per_model"] > 2500
        or plan["max_steps_per_game"] != 4000
    ):
        raise ValueError("Unsafe collection settings")
    sources = {
        str(i): {"path": str(source_path(i)), "sha256": sha(source_path(i))} for i in range(5)
    }
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "states").mkdir(exist_ok=True)
    manifest = {"plan_sha256": sha(PLAN), "sources": sources}
    if (ROOT / "manifest.json").exists():
        if json.loads((ROOT / "manifest.json").read_text(encoding="utf-8")) != manifest:
            raise ValueError("Collection sources or plan changed")
    else:
        write_new_json(ROOT / "manifest.json", manifest)
    process = psutil.Process()
    peak = process.memory_info().rss
    start = time.monotonic()
    all_selected = {}
    diagnostics = {}
    for i in range(5):
        weights, metadata = load_checkpoint(source_path(i))
        if (
            metadata.get("condition") != "A"
            or metadata.get("model_index") != i
            or metadata.get("games") != 3000
        ):
            raise ValueError("Unexpected source model")
        weight_sha = hashlib.sha256(weights.tobytes()).hexdigest()
        weights.flags.writeable = False
        log = ROOT / f"candidates-{i}.jsonl"
        previous = (
            [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines()]
            if log.exists()
            else []
        )
        accepted = [r for r in previous if r["accepted"]]
        next_candidate = len(previous)
        if [r["candidate"] for r in previous] != list(range(next_candidate)):
            raise ValueError("Collection journal sequence mismatch")
        seen = {r["board_sha256"] for r in accepted}
        while (
            len(accepted) < plan["collected_per_model"]
            and next_candidate < plan["max_candidates_per_model"]
        ):
            peak = max(peak, process.memory_info().rss)
            if peak > plan["max_rss_bytes"] or time.monotonic() - start > plan["max_wall_seconds"]:
                raise RuntimeError("Collection safety stop: resource limit")
            if next_candidate % 100 == 0:
                size = sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())
                if size > plan["max_output_bytes"] - 30000000:
                    raise RuntimeError("Collection safety stop: output limit")
            seed = plan["seed_start"] + i * plan["seed_stride"] + next_candidate
            result = rollout(weights, seed, goal=None, max_steps=plan["max_steps_per_game"])
            state = None
            if result["max_tile"] >= plan["minimum_tile"]:
                state = capture(seed, i, sources[str(i)]["sha256"], weights, result)
            row = {
                "model": i,
                "candidate": next_candidate,
                "seed": seed,
                "score": result["score"],
                "max_tile": result["max_tile"],
                "steps": result["steps"],
                "accepted": False,
            }
            if state is not None:
                validate_state(state)
                board_sha = hashlib.sha256(json.dumps(state["board"]).encode()).hexdigest()
                if board_sha not in seen:
                    path = ROOT / "states" / f"model-{i}-seed-{seed}.json"
                    if path.exists():
                        previous_state = json.loads(path.read_text(encoding="utf-8"))
                        if previous_state != state:
                            raise ValueError("Existing state differs; refusing overwrite")
                        verify_resume(previous_state, weights, previous_state["remaining_actions"])
                    else:
                        write_new_json(path, state)
                    row.update(
                        {
                            "accepted": True,
                            "path": str(path),
                            "state_sha256": sha(path),
                            "board_sha256": board_sha,
                            "empty_cells": state["empty_cells"],
                            "count4096": state["count4096"],
                        }
                    )
                    seen.add(board_sha)
                    accepted.append(row)
            append(log, row)
            next_candidate += 1
        if len(accepted) < plan["collected_per_model"]:
            raise RuntimeError(f"Insufficient authentic 4096 states for model {i}; stopping")
        buckets = defaultdict(list)
        for row in accepted:
            buckets[row["empty_cells"]].append(row)
        if len(buckets) < plan["minimum_distinct_empty_counts"]:
            raise RuntimeError(f"Insufficient empty-cell diversity for model {i}; stopping")
        selected = []
        while len(selected) < plan["selected_per_model"]:
            for key in sorted(buckets):
                if buckets[key] and len(selected) < plan["selected_per_model"]:
                    selected.append(buckets[key].pop(0))
        for row in selected:
            if sha(row["path"]) != row["state_sha256"]:
                raise ValueError("Collected state hash mismatch")
            state = json.loads(Path(row["path"]).read_text(encoding="utf-8"))
            validate_state(state)
            verify_resume(state, weights, state["remaining_actions"])
        if (
            hashlib.sha256(weights.tobytes()).hexdigest() != weight_sha
            or sha(source_path(i)) != sources[str(i)]["sha256"]
        ):
            raise RuntimeError("Source weights changed")
        all_selected[str(i)] = [
            {k: row[k] for k in ("path", "state_sha256", "seed", "empty_cells", "count4096")}
            for row in selected
        ]
        diagnostics[str(i)] = {
            "candidates": next_candidate,
            "collected": len(accepted),
            "selected": len(selected),
            "empty_cells": [x["empty_cells"] for x in selected],
            "count4096": [x["count4096"] for x in selected],
        }
        print(
            f"model={i} candidates={next_candidate} "
            f"captured={len(accepted)} selected={len(selected)}",
            flush=True,
        )
    data = {
        "plan_sha256": sha(PLAN),
        "sources": sources,
        "selected": all_selected,
        "diagnostics": diagnostics,
        "elapsed_seconds": time.monotonic() - start,
        "peak_rss_bytes": peak,
    }
    selected_file = ROOT / "selected.json"
    if selected_file.exists():
        previous = json.loads(selected_file.read_text(encoding="utf-8"))
        for k in ("plan_sha256", "sources", "selected", "diagnostics"):
            if previous[k] != data[k]:
                raise ValueError("Existing selection differs")
        data = previous
    else:
        write_new_json(selected_file, data)
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / "collection.json"
    if not out.exists():
        write_new_json(out, data)
    elif json.loads(out.read_text(encoding="utf-8")) != data:
        raise ValueError("Existing collection summary differs")
    print(
        "COLLECTION",
        json.dumps(
            {
                "states": sum(len(x) for x in all_selected.values()),
                "seconds": data["elapsed_seconds"],
                "peak_rss": data["peak_rss_bytes"],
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
