"""Preregistered long-play experiment, with durable segment checkpoints."""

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
from scripts.phase613_core import advance, initial, streams  # noqa: E402

ROOT = Path("runs/phase613-independent")
PLAN = Path("configs/phase613-preregistration.json")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, obj):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as f:
        json.dump(obj, f, allow_nan=False, separators=(",", ":"))
        f.flush()
        os.fsync(f.fileno())
    os.replace(temporary, path)


def rng_state(seed, draws):
    generator = np.random.default_rng(seed)
    generator.bit_generator.advance(draws)
    return generator.bit_generator.state


def check_inputs(plan):
    for path, expected in plan["source_sha256"].items():
        if digest(path) != expected:
            raise ValueError(f"Source changed: {path}")
    for model in plan["models"].values():
        if digest(model["path"]) != model["sha256"]:
            raise ValueError("Model changed")


def main():
    started = time.monotonic()
    if subprocess.check_output(["git", "status", "--porcelain"], text=True).strip():
        raise ValueError("A clean, committed preregistration is required")
    plan = json.loads(PLAN.read_text())
    check_inputs(plan)
    ROOT.mkdir(parents=True, exist_ok=True)
    lock = ROOT / "active.lock"
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.close(fd)
    try:
        journal = ROOT / "events.jsonl"
        rows = [json.loads(s) for s in journal.read_text().splitlines()] if journal.exists() else []
        ids = [x["id"] for x in rows]
        expected = [f"{j}/{i}" for j in range(1000) for i in range(5)]
        if ids != expected[:len(ids)]:
            raise ValueError("Ledger has a duplicate, gap or unexpected order")
        checkpoint = ROOT / "checkpoint.json"
        state = json.loads(checkpoint.read_text()) if checkpoint.exists() else None
        previous = max([plan["preflight_seconds"]] + [x["elapsed"] for x in rows] +
                       ([state["elapsed"]] if state else []))
        weights = []
        for i in range(5):
            w, _ = load_checkpoint(plan["models"][str(i)]["path"])
            weights.append(w)
        hashes = [hashlib.sha256(w.tobytes()).hexdigest() for w in weights]
        proc = psutil.Process()
        for n in range(len(rows), len(expected)):
            j, i = divmod(n, 5)
            seed = plan["seed_start"] + j
            key = expected[n]
            chance, ties = streams(seed)
            if state:
                if state["id"] != key or state["seed"] != seed:
                    raise ValueError("Checkpoint does not match next game")
            else:
                state = {"id": key, "model": i, "seed": seed,
                         "board": initial(chance).tolist(), "score": 0, "paid": False,
                         "actions": [], "ranks": [], "empty": [], "scores": [], "high": [],
                         "nodes": 0, "inference_seconds": 0.0, "over": False,
                         "elapsed": previous + time.monotonic() - started}
                save(checkpoint, state)
            while len(state["actions"]) < 12000 and not state["over"]:
                elapsed = previous + time.monotonic() - started
                if elapsed >= plan["limits"]["seconds"] - 10:
                    state["elapsed"] = elapsed
                    save(checkpoint, state)
                    print("Time limit reached; checkpoint retained", flush=True)
                    return
                if proc.memory_info().rss > plan["limits"]["rss_bytes"]:
                    raise RuntimeError("RSS limit; checkpoint retained")
                if sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file()) > 2000000000:
                    raise RuntimeError("Artifact limit; checkpoint retained")
                step = len(state["actions"])
                count = min(1000, 12000 - step)
                tick = time.perf_counter()
                result = advance(weights[i], np.array(state["board"], dtype=np.int8),
                                 state["score"], state["paid"], step, chance, ties, count)
                state["inference_seconds"] += time.perf_counter() - tick
                board, score, paid, actions, ranks, empty, high, hs, hscore, scores, nodes, over = (
                    result
                )
                state["board"] = board.tolist()
                state["score"] = int(score)
                state["paid"] = bool(paid)
                state["actions"].extend(actions.tolist())
                state["ranks"].extend(ranks.tolist())
                state["empty"].extend(empty.tolist())
                state["scores"].extend(scores.tolist())
                state["nodes"] += int(nodes)
                state["over"] = bool(over)
                for k in range(2):
                    if hs[k]:
                        reach = int(hs[k])
                        state["high"].append({"tile": 1 << (13 + k), "step": reach,
                                              "score": int(hscore[k]), "board": high[k].tolist(),
                                              "actions": state["actions"][:reach],
                                              "seed": seed, "chance_cursor": reach + 2,
                                              "tie_cursor": reach, "model": i,
                                              "chance_rng_state": rng_state(seed, 2 * (reach + 2)),
                                              "tie_rng_state": rng_state(seed + 2**40, reach),
                                              "model_sha256": plan["models"][str(i)]["sha256"],
                                              "paid_2048": True})
                state["elapsed"] = previous + time.monotonic() - started
                save(checkpoint, state)
            if hashlib.sha256(weights[i].tobytes()).hexdigest() != hashes[i]:
                raise ValueError("Model memory changed")
            ranks = state["ranks"]
            steps = len(ranks)
            first = {str(1 << r): next((k + 1 for k, v in enumerate(ranks) if v >= r), None)
                     for r in (11, 12, 13, 14)}
            row = {"id": key, "seed": seed, "model": i, "steps": steps,
                   "score": state["score"], "over": state["over"],
                   "truncated": not state["over"], "first": first,
                   "max_tile": 1 << max(ranks), "nodes": state["nodes"],
                   "inference_seconds": state["inference_seconds"],
                   "empty_by_1000": [state["empty"][k - 1] for k in range(1000, steps + 1, 1000)],
                   "horizons": {str(k): {"observed_steps": min(k, steps),
                                          "max_tile": 1 << int(ranks[min(k, steps) - 1]),
                                          "score": state["scores"][min(k, steps) - 1],
                                          "empty": state["empty"][min(k, steps) - 1],
                                          "already_over": state["over"] and steps <= k}
                                for k in (4000, 8000, 12000)},
                   "high": state["high"], "elapsed": state["elapsed"],
                   "rss": proc.memory_info().rss,
                   "action_sha256": hashlib.sha256(bytes(state["actions"])).hexdigest()}
            with journal.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
            checkpoint.unlink()
            state = None
            if (n + 1) % 100 == 0:
                check_inputs(plan)
                print(f"games={n + 1}/5000 elapsed={row['elapsed']:.1f}s", flush=True)
        check_inputs(plan)
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
