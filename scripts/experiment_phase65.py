"""Independent, preregistered inference-only Phase 6.5 evaluation."""

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

for name in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np  # noqa: E402
import psutil  # noqa: E402

from learning_2048_phase61.model import load_checkpoint  # noqa: E402
from learning_2048_phase64.expectimax import play  # noqa: E402

PLAN = Path("configs/phase65-preregistration.json")
ROOT = Path("runs/phase65-independent")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_registration(plan):
    if subprocess.check_output(["git", "status", "--porcelain=v1"], text=True).strip():
        raise ValueError("Working tree must be clean before independent evaluation")
    commit = subprocess.check_output(
        ["git", "log", "-1", "--format=%H", "--", str(PLAN)], text=True
    ).strip()
    if not commit:
        raise ValueError("Preregistration was not committed")
    committed = subprocess.check_output(["git", "show", f"{commit}:{PLAN.as_posix()}"])
    if json.loads(committed) != plan:
        raise ValueError("Preregistration differs from committed version")
    for file, expected in plan["code_sha256"].items():
        if sha(file) != expected:
            raise ValueError(f"Evaluation code changed: {file}")
    for entry in plan["models"].values():
        if sha(entry["path"]) != entry["sha256"]:
            raise ValueError("Model hash mismatch")
    if (
        plan["seeds"] != list(range(62_000_000_000_000, 62_000_000_001_000))
        or plan["depths"] != {"A": 1, "B": 2}
        or plan["max_steps"] != 4000
        or plan["limits"]["cpu_threads"] != 1
        or plan["limits"]["wall_seconds"] > 7200
        or plan["limits"]["rss_bytes"] > 1073741824
        or plan["limits"]["output_bytes"] > 2147483648
    ):
        raise ValueError("Invalid fixed plan or resource limit")
    return commit


def read_logs(plan):
    rows = {}
    for i in range(5):
        for c in "AB":
            path = ROOT / f"{c}-{i}.jsonl"
            data = (
                [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
                if path.exists()
                else []
            )
            for j, row in enumerate(data):
                if (
                    j >= len(plan["seeds"])
                    or row["seed"] != plan["seeds"][j]
                    or row["model"] != i
                    or row["condition"] != c
                ):
                    raise ValueError("Invalid, duplicated or reordered result")
            rows[i, c] = data
    counts = [len(rows[i, c]) for i in range(5) for c in "AB"]
    total = sum(counts)
    expected = [total // 10 + (1 if k < total % 10 else 0) for k in range(10)]
    if counts != expected:
        raise ValueError("Partial run is not a prefix of the fixed evaluation order")
    return rows, total


def main():
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    registration = verify_registration(plan)
    ROOT.mkdir(parents=True, exist_ok=True)
    lock = ROOT / "active.lock"
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.close(fd)
    try:
        manifest = {"registration_commit": registration, "plan_sha256": sha(PLAN)}
        manifest_path = ROOT / "manifest.json"
        if manifest_path.exists():
            if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
                raise ValueError("Existing run identity mismatch")
        else:
            with manifest_path.open("x", encoding="utf-8") as out:
                json.dump(manifest, out, indent=2)
        rows, total = read_logs(plan)
        reservation = ROOT / "incomplete-game.json"
        if reservation.exists():
            raise RuntimeError(
                "Unresolved game reservation; preserve it and inspect before resuming"
            )
        previous = max(
            (r["cumulative_seconds"] for group in rows.values() for r in group), default=0.0
        )
        weights = []
        hashes = []
        for i in range(5):
            w, info = load_checkpoint(plan["models"][str(i)]["path"])
            if info["model_index"] != i or info["condition"] != "A":
                raise ValueError("Incorrect model checkpoint")
            if not np.isfinite(w).all() or np.max(np.abs(w)) > 1e7:
                raise ValueError("Invalid model weights")
            weights.append(w)
            hashes.append(hashlib.sha256(w.tobytes()).hexdigest())
        proc = psutil.Process()
        started = time.monotonic()
        for rank in range(total, len(plan["seeds"]) * 10):
            seed = plan["seeds"][rank // 10]
            model = (rank % 10) // 2
            condition = "AB"[rank % 2]
            elapsed = previous + time.monotonic() - started
            rss = proc.memory_info().rss
            size = sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())
            limits = plan["limits"]
            if (
                elapsed > limits["wall_seconds"]
                or rss > limits["rss_bytes"]
                or size > limits["output_bytes"] - 10000000
            ):
                print(f"SAFETY STOP: games={rank} seconds={elapsed:.2f} rss={rss}", flush=True)
                return
            with reservation.open("x", encoding="utf-8") as out:
                json.dump({"rank": rank, "seed": seed, "model": model, "condition": condition}, out)
            cap = plan["max_steps"]
            chance = np.random.default_rng(seed).random((cap + 2, 2))
            ties = np.random.default_rng(seed + 2**40).random(cap)
            tick = time.perf_counter()
            result = play(weights[model], chance, ties, 0, plan["depths"][condition])
            seconds = time.perf_counter() - tick
            if hashlib.sha256(weights[model].tobytes()).hexdigest() != hashes[model]:
                raise ValueError("Inference modified model weights")
            row = {
                "rank": rank,
                "seed": seed,
                "model": model,
                "condition": condition,
                "score": int(result[0]),
                "max_tile": 1 << int(result[1]),
                "steps": int(result[2]),
                "game_over": bool(result[4]),
                "truncated": bool(result[5]),
                "first2048": int(result[6]),
                "first4096": int(result[7]),
                "first8192": int(result[8]),
                "nodes": int(result[9]),
                "seconds": seconds,
                "rss_bytes": proc.memory_info().rss,
                "cumulative_seconds": previous + time.monotonic() - started,
            }
            with (ROOT / f"{condition}-{model}.jsonl").open("a", encoding="utf-8") as out:
                out.write(json.dumps(row, sort_keys=True) + "\n")
                out.flush()
                os.fsync(out.fileno())
            reservation.unlink()
            if (rank + 1) % 100 == 0:
                print(
                    f"games={rank + 1}/10000 elapsed={row['cumulative_seconds']:.1f}s "
                    f"rss={row['rss_bytes'] / 1048576:.1f}MiB",
                    flush=True,
                )
        print("Independent evaluation complete", flush=True)
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
