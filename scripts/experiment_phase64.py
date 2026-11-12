"""Fixed inference-only expectimax study with resumable, exclusive game logs."""

import hashlib
import json
import os
import time
from pathlib import Path

for name in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np  # noqa: E402
import psutil  # noqa: E402

from learning_2048_phase61.model import load_checkpoint, rollout  # noqa: E402
from learning_2048_phase64.expectimax import play  # noqa: E402

PLAN = Path("configs/phase64-plan.json")
ROOT = Path("runs/phase64-main")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    if (
        plan["depths"] != {"A": 1, "B": 2}
        or plan["report_seed_start"] != 52_000_000_000_000
        or plan["games_per_model"] != 100
        or plan["threads"] != 1
        or plan["rss_limit"] > 1073741824
        or plan["wall_seconds_limit"] > 7200
        or plan["disk_limit"] > 2147483648
    ):
        raise ValueError("Unsafe or changed experiment plan")
    ROOT.mkdir(parents=True, exist_ok=True)
    lock = ROOT / "active.lock"
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.close(fd)
    try:
        manifest = ROOT / "manifest.json"
        identity = {"plan_sha256": sha(PLAN), "models": plan["models"]}
        if manifest.exists():
            if json.loads(manifest.read_text(encoding="utf-8")) != identity:
                raise ValueError("Plan/model manifest changed")
        else:
            with manifest.open("x", encoding="utf-8") as out:
                json.dump(identity, out, indent=2)
        for x in plan["models"].values():
            if sha(x["path"]) != x["sha256"]:
                raise ValueError("Model hash mismatch")
        outputs = list(ROOT.glob("*.jsonl"))
        previous = 0.0
        for path in outputs:
            for line in path.read_text(encoding="utf-8").splitlines():
                previous = max(previous, json.loads(line)["cumulative_seconds"])
        start = time.monotonic()
        proc = psutil.Process()
        for i in plan["model_indices"]:
            weights, info = load_checkpoint(plan["models"][str(i)]["path"])
            if info["model_index"] != i or info["condition"] != "A":
                raise ValueError("Unexpected model identity")
            if not np.isfinite(weights).all() or np.max(np.abs(weights)) > 1e7:
                raise ValueError("Nonfinite or extreme model weights")
            original_hash = hashlib.sha256(weights.tobytes()).hexdigest()
            for condition, depth in plan["depths"].items():
                for label, target in plan["goals"].items():
                    dest = ROOT / f"{condition}-{i}-{label}.jsonl"
                    rows = (
                        [json.loads(x) for x in dest.read_text(encoding="utf-8").splitlines()]
                        if dest.exists()
                        else []
                    )
                    expected = [plan["report_seed_start"] + j for j in range(len(rows))]
                    if (
                        [r["seed"] for r in rows] != expected
                        or len(rows) > plan["games_per_model"]
                        or any(
                            r["model"] != i or r["condition"] != condition or r["goal"] != label
                            for r in rows
                        )
                    ):
                        raise ValueError("Partial evaluation log is inconsistent")
                    for j in range(len(rows), plan["games_per_model"]):
                        elapsed = previous + time.monotonic() - start
                        rss = proc.memory_info().rss
                        size = sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())
                        if (
                            elapsed > plan["wall_seconds_limit"]
                            or rss > plan["rss_limit"]
                            or size > plan["disk_limit"] - 10000000
                        ):
                            raise RuntimeError("Resource limit reached")
                        seed = plan["report_seed_start"] + j
                        cap = plan["max_steps"]
                        chance = np.random.default_rng(seed).random((cap + 2, 2))
                        ties = np.random.default_rng(seed + 2**40).random(cap)
                        t = time.perf_counter()
                        result = play(
                            weights,
                            chance,
                            ties,
                            0 if target is None else target.bit_length() - 1,
                            depth,
                        )
                        seconds = time.perf_counter() - t
                        if depth == 1:
                            prior = rollout(weights, seed, goal=target, max_steps=cap)
                            if (
                                prior["actions"] != result[10].tolist()
                                or prior["score"] != result[0]
                            ):
                                raise ValueError("One-step inference differs from original")
                        if hashlib.sha256(weights.tobytes()).hexdigest() != original_hash:
                            raise ValueError("Inference changed weights")
                        row = {
                            "seed": seed,
                            "model": i,
                            "condition": condition,
                            "goal": label,
                            "score": int(result[0]),
                            "max_tile": 1 << int(result[1]),
                            "steps": int(result[2]),
                            "goal_reached": bool(result[3]),
                            "game_over": bool(result[4]),
                            "truncated": bool(result[5]),
                            "first2048": int(result[6]),
                            "first4096": int(result[7]),
                            "first8192": int(result[8]),
                            "nodes": int(result[9]),
                            "seconds": seconds,
                            "rss_bytes": proc.memory_info().rss,
                            "cumulative_seconds": previous + time.monotonic() - start,
                        }
                        with dest.open("a", encoding="utf-8") as out:
                            out.write(json.dumps(row, sort_keys=True) + "\n")
                        if (j + 1) % 25 == 0:
                            print(
                                f"model={i} {condition} {label} "
                                f"games={j + 1} elapsed={elapsed:.1f}s",
                                flush=True,
                            )
        for x in plan["models"].values():
            if sha(x["path"]) != x["sha256"]:
                raise ValueError("Model changed")
        print("Evaluation complete", flush=True)
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
