"""Immutable, resumable four-condition evaluation on preregistered seeds."""

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"

import psutil  # noqa: E402

from learning_2048_phase61.model import load_checkpoint  # noqa: E402
from scripts.experiment_phase613 import digest, rng_state  # noqa: E402
from scripts.experiment_phase614 import new_game, run_segment  # noqa: E402
from scripts.phase613_core import initial, streams  # noqa: E402
from scripts.phase613r_store import Store  # noqa: E402
from scripts.phase618_policy import ALPHAS, mixed_weights  # noqa: E402

ROOT = Path("runs/phase618-main")
PLAN = Path("configs/phase618-plan.json")
LABELS = ("A", "B", "C", "D")


def verify(plan):
    for path, expected in plan["source_sha256"].items():
        if digest(path) != expected:
            raise ValueError(f"Source changed: {path}")
    for model in plan["models"]:
        for item in (model["stage1"], model["stage2"]):
            if digest(item["path"]) != item["sha256"]:
                raise ValueError(f"Model changed: {item['path']}")


def main():
    started = time.monotonic()
    if subprocess.check_output(["git", "status", "--porcelain"], text=True).strip():
        raise ValueError("Committed plan and clean worktree required")
    plan = json.loads(PLAN.read_text())
    verify(plan)
    ROOT.mkdir(parents=True, exist_ok=True)
    lock = ROOT / "active.lock"
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.close(fd)
    try:
        store = Store(ROOT / "records")
        last_index, last_seq, last = -1, -1, None
        for ref, state in store.iter_records():
            index, seq = ref["index"], ref["sequence"]
            if index == last_index:
                expected = last_seq + 1
            elif index == last_index + 1 and (last is None or state["id"] != last["id"]
                                                and last.get("complete")):
                expected = 0
            else:
                raise ValueError("Checkpoint gap or unfinished predecessor")
            if seq != expected or state["id"] != f"{index//5}/{index%5}":
                raise ValueError("Invalid checkpoint sequence")
            last_index, last_seq, last = index, seq, state
        weights, hashes = [], []
        for item in plan["models"]:
            one, _ = load_checkpoint(item["stage1"]["path"])
            two, _ = load_checkpoint(item["stage2"]["path"])
            tables = [mixed_weights(one, two, alpha) for alpha in ALPHAS]
            weights.append(tables)
            hashes.append([hashlib.sha256(w.tobytes()).hexdigest() for w in tables])
        previous = plan["preflight_seconds"]
        if last is not None:
            previous = max(previous, last["elapsed"] + max(0, time.time()-last["wall"]))
        n = last_index if last is not None and not last.get("complete") else last_index + 1
        proc = psutil.Process()
        while n < 5 * plan["seed_count"]:
            j, i = divmod(n, 5)
            seed = plan["seed_start"] + j
            chance, ties = streams(seed)
            if n == last_index and last is not None and not last.get("complete"):
                seq, state = last_seq + 1, last
            else:
                seq = 0
                state = {"id": f"{j}/{i}", "model": i, "seed": seed, "stage": "prefix",
                         "model_sha256": [plan["models"][i][k]["sha256"]
                                          for k in ("stage1", "stage2")],
                         "prefix": new_game(initial(chance)), "complete": False,
                         "elapsed": previous+time.monotonic()-started, "wall": time.time()}
                store.save(n, seq, state)
                seq += 1
            while not state["complete"]:
                elapsed = previous + time.monotonic()-started
                if elapsed >= plan["limits"]["seconds"]-10:
                    print("Time budget reached; checkpoint preserved", flush=True)
                    return
                rss = proc.memory_info().rss
                if rss > plan["limits"]["rss_bytes"]:
                    raise RuntimeError("RSS limit")
                state["peak_rss"] = max(state.get("peak_rss", 0), rss)
                stage = state["stage"]
                game = state[stage]
                step = game["start"] + len(game["actions"])
                if game["over"] or step >= 12000:
                    if stage == "prefix" or stage == "D":
                        state["complete"] = True
                    else:
                        state["stage"] = LABELS[LABELS.index(stage)+1]
                else:
                    table = weights[i][0] if stage == "prefix" else weights[i][LABELS.index(stage)]
                    game = run_segment(game, table, chance, ties, False, stage == "prefix",
                                       plan["threshold"], plan["node_budget"])
                    state[stage] = game
                    if stage == "prefix" and game["reached"]:
                        step = len(game["actions"])
                        state["arrival"] = {"board": game["board"], "score": game["score"],
                            "step": step, "paid_2048": game["paid"], "seed": seed,
                            "chance_rng_state": rng_state(seed, 2*(step+2)),
                            "tie_rng_state": rng_state(seed+2**40, step)}
                        for label in LABELS:
                            state[label] = new_game(game["board"], game["score"],
                                                    game["paid"], step)
                            state[label]["over"] = game["over"]
                        state["stage"] = "A"
                state["elapsed"] = previous + time.monotonic()-started
                state["wall"] = time.time()
                store.save(n, seq, state)
                seq += 1
            if [hashlib.sha256(w.tobytes()).hexdigest() for w in weights[i]] != hashes[i]:
                raise ValueError("Frozen weights mutated")
            n += 1
            if n % 25 == 0:
                verify(plan)
                size = sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())
                if size > plan["limits"]["artifact_bytes"]:
                    raise RuntimeError("Artifact limit")
                print(f"games={n}/{5*plan['seed_count']} elapsed={state['elapsed']:.1f}s "
                      f"bytes={size}", flush=True)
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
