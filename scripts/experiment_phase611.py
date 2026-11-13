"""Preregistered 2-ply equivalence and selective 3-ply development games."""

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np  # noqa: E402
import psutil  # noqa: E402

from learning_2048_phase61.model import load_checkpoint  # noqa: E402
from learning_2048_phase64.expectimax import play  # noqa: E402
from learning_2048_phase610.expectimax_fast import play2, play_selective  # noqa: E402

ROOT = Path("runs/phase611-main")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    started = time.monotonic()
    if subprocess.check_output(["git", "status", "--porcelain"], text=True).strip():
        raise ValueError("Preregistered evaluation requires a clean worktree")
    plan = json.loads(Path("configs/phase611-plan.json").read_text())
    for path, digest in plan["source_sha256"].items():
        if sha(path) != digest:
            raise ValueError(f"Registered source mismatch: {path}")
    for model in plan["teachers"].values():
        if sha(model["path"]) != model["sha256"]:
            raise ValueError("Teacher hash mismatch")
    calibration = json.loads(Path("artifacts/phase611/calibration.json").read_text())
    for record in calibration["games"]:
        if sha(record["path"]) != record["sha256"]:
            raise ValueError("Calibration trace changed")
    if (
        calibration["threshold"] != plan["threshold"]
        or calibration["node_budget"] != plan["budget"]
    ):
        raise ValueError("Selective settings changed")
    ROOT.mkdir(parents=True, exist_ok=True)
    lock = ROOT / "active.lock"
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.close(fd)
    try:
        journal = ROOT / "evaluation.jsonl"
        rows = [json.loads(x) for x in journal.read_text().splitlines()] if journal.exists() else []
        events = {row["id"]: row for row in rows}
        if len(events) != len(rows):
            raise ValueError("Duplicate event")
        previous = max([60.0] + [r["elapsed"] for r in rows])
        proc = psutil.Process()
        # One-step warmup excludes compilation from the saved per-game timings.
        w0, _ = load_checkpoint(plan["teachers"]["0"]["path"])
        warm_rng = np.random.default_rng(plan["warmup_seed"])
        warm = warm_rng.random((3, 2))
        tie = np.array([0.25])
        warm_start = time.perf_counter()
        play(w0, warm, tie, 0, 2)
        play2(w0, warm, tie, 0)
        play_selective(w0, warm, tie, 0, plan["threshold"], plan["budget"])
        warm_seconds = time.perf_counter() - warm_start
        for i in range(5):
            weights, _ = load_checkpoint(plan["teachers"][str(i)]["path"])
            frozen = hashlib.sha256(weights.tobytes()).hexdigest()
            for j in range(plan["games_per_model"]):
                seed = plan["evaluation_seed_start"] + j
                chance = np.random.default_rng(seed).random((4002, 2))
                ties = np.random.default_rng(seed + 2**40).random(4000)
                for c in "ABC":
                    key = f"{i}/{j}/{c}"
                    if key in events:
                        continue
                    elapsed = previous + time.monotonic() - started
                    if (
                        elapsed > plan["limits"]["seconds"]
                        or proc.memory_info().rss > plan["limits"]["rss_bytes"]
                    ):
                        raise RuntimeError("Resource limit reached")
                    if (
                        len(events) % 100 == 0
                        and sum(x.stat().st_size for x in ROOT.rglob("*") if x.is_file())
                        > 2100000000
                    ):
                        raise RuntimeError("Output limit reached")
                    tick = time.perf_counter()
                    if c == "A":
                        r = play(weights, chance, ties, 0, 2)
                        actions = r[10]
                        nodes = r[9]
                        maximum = None
                        triggers = aborts = 0
                    elif c == "B":
                        r = play2(weights, chance, ties, 0)
                        actions = r[7]
                        nodes = r[6]
                        maximum = None
                        triggers = aborts = 0
                    else:
                        r = play_selective(
                            weights, chance, ties, 0, plan["threshold"], plan["budget"]
                        )
                        actions = r[10]
                        nodes = r[6]
                        maximum = r[7]
                        triggers = r[8]
                        aborts = r[9]
                    inference = time.perf_counter() - tick
                    action_hash = hashlib.sha256(actions.tobytes()).hexdigest()
                    if c == "B":
                        a = events[f"{i}/{j}/A"]
                        if (
                            action_hash != a["action_sha256"]
                            or int(r[0]) != a["score"]
                            or int(r[1]) != a["max_rank"]
                            or int(r[2]) != a["steps"]
                            or int(nodes) != a["nodes"]
                        ):
                            raise ValueError("Fast/reference game mismatch")
                    if hashlib.sha256(weights.tobytes()).hexdigest() != frozen:
                        raise ValueError("Frozen weights changed")
                    record = {
                        "id": key,
                        "model": i,
                        "seed": seed,
                        "condition": c,
                        "score": int(r[0]),
                        "max_rank": int(r[1]),
                        "max_tile": 1 << int(r[1]),
                        "steps": int(r[2]),
                        "reached": bool(r[3]),
                        "over": bool(r[4]),
                        "truncated": bool(r[5]),
                        "nodes": int(nodes),
                        "max_nodes": maximum,
                        "triggers": int(triggers),
                        "aborts": int(aborts),
                        "inference_seconds": inference,
                        "action_sha256": action_hash,
                        "elapsed": previous + time.monotonic() - started,
                        "rss": proc.memory_info().rss,
                        "warmup_seconds": warm_seconds,
                    }
                    with journal.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
                        f.flush()
                        os.fsync(f.fileno())
                    events[key] = record
                if (j + 1) % 25 == 0:
                    print(
                        f"model={i} seed={j + 1}/{plan['games_per_model']} "
                        f"elapsed={previous + time.monotonic() - started:.1f}s",
                        flush=True,
                    )
        for model in plan["teachers"].values():
            if sha(model["path"]) != model["sha256"]:
                raise ValueError("Teacher changed")
        print(f"Complete events={len(events)}", flush=True)
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
