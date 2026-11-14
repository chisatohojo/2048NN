"""Resumable, preregistered independent B/C game evaluation."""

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np  # noqa: E402
import psutil  # noqa: E402

from learning_2048_phase61.model import load_checkpoint  # noqa: E402
from learning_2048_phase610.expectimax_fast import play2, play_selective  # noqa: E402

ROOT = Path("runs/phase612-independent")
PLAN = Path("configs/phase612-preregistration.json")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_sources(plan):
    for path, expected in plan["source_sha256"].items():
        if sha(path) != expected:
            raise ValueError(f"Registered source changed: {path}")
    for item in plan["teachers"].values():
        if sha(item["path"]) != item["sha256"]:
            raise ValueError("Teacher hash mismatch")


def main():
    start = time.monotonic()
    if subprocess.check_output(["git", "status", "--porcelain"], text=True).strip():
        raise ValueError("Evaluation requires a committed plan and clean worktree")
    plan = json.loads(PLAN.read_text())
    verify_sources(plan)
    prior = json.loads(Path("configs/phase611-plan.json").read_text())
    if (
        plan["teachers"] != prior["teachers"]
        or plan["threshold"] != prior["threshold"]
        or plan["budget"] != prior["budget"]
        or sha("learning_2048_phase610/expectimax_fast.py")
        != prior["source_sha256"]["learning_2048_phase610/expectimax_fast.py"]
    ):
        raise ValueError("Phase 6.11 model or search settings changed")
    benchmark = json.loads(Path("artifacts/phase612/benchmark.json").read_text())
    if sha(benchmark["positions_path"]) != benchmark["positions_sha256"]:
        raise ValueError("Benchmark positions changed")
    ROOT.mkdir(parents=True, exist_ok=True)
    lock = ROOT / "active.lock"
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.close(fd)
    try:
        journal = ROOT / "events.jsonl"
        rows = [json.loads(x) for x in journal.read_text().splitlines()] if journal.exists() else []
        events = {r["id"]: r for r in rows}
        if len(events) != len(rows):
            raise ValueError("Duplicate event ID")
        if (ROOT / "active-game.json").exists():
            raise RuntimeError("Unresolved interrupted game; preserve and inspect before resuming")
        previous = max([plan["preflight_seconds"]] + [r["elapsed"] for r in rows])
        weights = []
        memory_hashes = []
        for i in range(5):
            item = plan["teachers"][str(i)]
            w, _ = load_checkpoint(item["path"])
            weights.append(w)
            memory_hashes.append(hashlib.sha256(w.tobytes()).hexdigest())
        rng = np.random.default_rng(plan["warmup_seed"])
        chance = rng.random((3, 2))
        ties = np.array([0.25])
        tick = time.perf_counter()
        play2(weights[0], chance, ties, 0)
        play_selective(weights[0], chance, ties, 0, plan["threshold"], plan["budget"])
        warmup = time.perf_counter() - tick
        proc = psutil.Process()
        for j, seed in enumerate(plan["evaluation_seeds"]):
            chance = np.random.default_rng(seed).random((4002, 2))
            ties = np.random.default_rng(seed + 2**40).random(4000)
            for i, w in enumerate(weights):
                for condition in "BC":
                    key = f"{j}/{i}/{condition}"
                    if key in events:
                        continue
                    elapsed = previous + time.monotonic() - start
                    if (
                        elapsed > plan["limits"]["seconds"]
                        or proc.memory_info().rss > plan["limits"]["rss_bytes"]
                    ):
                        raise RuntimeError("Time or RSS limit reached; completed records preserved")
                    if (
                        len(events) % 100 == 0
                        and sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())
                        > 1950000000
                    ):
                        raise RuntimeError("Output limit reached")
                    marker = ROOT / "active-game.json"
                    with marker.open("x", encoding="utf-8") as f:
                        json.dump({"id": key, "seed": seed, "started_elapsed": elapsed}, f)
                        f.flush()
                        os.fsync(f.fileno())
                    tick = time.perf_counter()
                    if condition == "B":
                        r = play2(w, chance, ties, 0)
                        nodes = r[6]
                        actions = r[7]
                        maximum = None
                        triggers = aborts = 0
                    else:
                        r = play_selective(w, chance, ties, 0, plan["threshold"], plan["budget"])
                        nodes = r[6]
                        maximum = r[7]
                        triggers = r[8]
                        aborts = r[9]
                        actions = r[10]
                    seconds = time.perf_counter() - tick
                    if hashlib.sha256(w.tobytes()).hexdigest() != memory_hashes[i]:
                        raise ValueError("Weights mutated")
                    if condition == "C" and (maximum > plan["budget"] or aborts > triggers):
                        raise ValueError("Search limit violated")
                    row = {
                        "id": key,
                        "model": i,
                        "seed": seed,
                        "condition": condition,
                        "score": int(r[0]),
                        "max_tile": 1 << int(r[1]),
                        "steps": int(r[2]),
                        "reached": bool(r[3]),
                        "over": bool(r[4]),
                        "truncated": bool(r[5]),
                        "nodes": int(nodes),
                        "max_nodes": maximum,
                        "triggers": int(triggers),
                        "aborts": int(aborts),
                        "inference_seconds": seconds,
                        "action_sha256": hashlib.sha256(actions.tobytes()).hexdigest(),
                        "elapsed": previous + time.monotonic() - start,
                        "rss": proc.memory_info().rss,
                        "warmup_seconds": warmup,
                    }
                    with journal.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
                        f.flush()
                        os.fsync(f.fileno())
                    events[key] = row
                    marker.unlink()
            if (j + 1) % 25 == 0:
                verify_sources(plan)
                print(
                    f"paired seeds={j + 1}/{len(plan['evaluation_seeds'])} "
                    f"elapsed={previous + time.monotonic() - start:.1f}s",
                    flush=True,
                )
        verify_sources(plan)
        print(f"Complete events={len(events)}", flush=True)
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
