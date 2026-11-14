"""Preregistered paired continuations from new, unselected 4096 states."""

import copy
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
from scripts.experiment_phase613 import digest, rng_state  # noqa: E402
from scripts.phase613_core import initial, streams  # noqa: E402
from scripts.phase613r_store import Store  # noqa: E402
from scripts.phase614_core import advance614  # noqa: E402

ROOT = Path("runs/phase614-main")
PLAN = Path("configs/phase614-plan.json")


def new_game(board, score=0, paid=False, step=0):
    return {"board": np.asarray(board, dtype=np.int8).tolist(),
            "score": int(score), "paid": bool(paid), "start": step,
            "actions": [], "ranks": [], "empty": [], "nodes": 0, "triggers": 0,
            "fallbacks": 0, "over": False, "reached": False, "seconds": 0.0}


def run_segment(game, weights, chance, ties, selective, prefix, threshold, budget):
    game = copy.deepcopy(game)
    step = game["start"] + len(game["actions"])
    tick = time.perf_counter()
    result = advance614(weights, np.array(game["board"], np.int8), game["score"], game["paid"],
                        step, chance, ties, min(1000, 12000-step), selective, prefix,
                        threshold, budget)
    game["seconds"] += time.perf_counter()-tick
    board, score, paid, acts, ranks, empty, nodes, trig, fallback, over, reached = result
    game["board"], game["score"], game["paid"] = board.tolist(), int(score), bool(paid)
    for name, array in (("actions", acts), ("ranks", ranks), ("empty", empty)):
        game[name].extend(array.tolist())
    game["nodes"] += int(nodes)
    game["triggers"] += int(trig)
    game["fallbacks"] += int(fallback)
    game["over"], game["reached"] = bool(over), bool(reached)
    return game


def summarize(state, rss):
    prefix = state["prefix"]
    result = {"id": state["id"], "seed": state["seed"], "model": state["model"],
              "reached_2048": any(r >= 11 for r in prefix["ranks"]),
              "reached_4096": prefix["reached"], "prefix_steps": len(prefix["actions"]),
              "prefix_score": prefix["score"], "prefix_over": prefix["over"],
              "prefix_action_sha256": hashlib.sha256(bytes(prefix["actions"])).hexdigest(),
              "elapsed": state["elapsed"], "rss": rss, "branches": {}}
    if prefix["reached"]:
        for condition in ("A", "B"):
            b = state[condition]
            n = len(b["actions"])
            result["branches"][condition] = {
                "steps": n, "score": b["score"], "max_tile": 1 << max([12] + b["ranks"]),
                "reached_8192": any(r >= 13 for r in b["ranks"]),
                "reached_16384": any(r >= 14 for r in b["ranks"]),
                "over": b["over"], "truncated": not b["over"] and b["start"]+n == 12000,
                "nodes": b["nodes"], "triggers": b["triggers"], "fallbacks": b["fallbacks"],
                "seconds": b["seconds"],
                "action_sha256": hashlib.sha256(bytes(b["actions"])).hexdigest(),
            }
    return result


def verify(plan):
    for p, expected in plan["source_sha256"].items():
        if digest(p) != expected:
            raise ValueError(f"Frozen source changed: {p}")
    for item in plan["models"].values():
        if digest(item["path"]) != item["sha256"]:
            raise ValueError("Frozen model changed")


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
            elif index == last_index + 1 and (last is None or "_event" in last):
                expected = 0
            else:
                raise ValueError("Checkpoint gap or unfinished predecessor")
            if seq != expected or state["id"] != f"{index//5}/{index%5}":
                raise ValueError("Invalid checkpoint sequence")
            last_index, last_seq, last = index, seq, state
        weights = [load_checkpoint(plan["models"][str(i)]["path"])[0] for i in range(5)]
        hashes = [hashlib.sha256(w.tobytes()).hexdigest() for w in weights]
        prev = plan["preflight_seconds"]
        if last is not None:
            prev = max(prev, last["elapsed"] + max(0, time.time()-last["_wall"]))
        n = last_index if last is not None and "_event" not in last else last_index+1
        proc = psutil.Process()
        while n < 5 * plan["seed_count"]:
            j, i = divmod(n, 5)
            seed = plan["seed_start"] + j
            chance, ties = streams(seed)
            if n == last_index and last is not None:
                seq, state = last_seq + 1, last
            else:
                seq = 0
                state = {"id": f"{j}/{i}", "model": i, "seed": seed, "stage": "prefix",
                         "model_sha256": plan["models"][str(i)]["sha256"],
                         "prefix": new_game(initial(chance)),
                         "elapsed": prev+time.monotonic()-started,
                         "_wall": time.time()}
                store.save(n, seq, state)
                seq += 1
            while "_event" not in state:
                elapsed = prev + time.monotonic()-started
                if elapsed >= plan["limits"]["seconds"]-10:
                    print("Time budget reached; checkpoint preserved", flush=True)
                    return
                if proc.memory_info().rss > plan["limits"]["rss_bytes"]:
                    raise RuntimeError("RSS limit")
                stage = state["stage"]
                game = state[stage]
                step = game["start"] + len(game["actions"])
                if game["over"] or step >= 12000:
                    if stage == "A":
                        state["stage"] = "B"
                    else:
                        state["elapsed"] = elapsed
                        state["_event"] = summarize(state, proc.memory_info().rss)
                else:
                    game = run_segment(game, weights[i], chance, ties, stage == "B",
                                       stage == "prefix", plan["threshold"], plan["node_budget"])
                    state[stage] = game
                    if stage == "prefix" and game["reached"]:
                        step = len(game["actions"])
                        state["arrival"] = {"board": game["board"], "score": game["score"],
                            "step": step, "paid_2048": game["paid"],
                            "chance_rng_state": rng_state(seed, 2*(step+2)),
                            "tie_rng_state": rng_state(seed+2**40, step),
                            "actions": game["actions"], "seed": seed, "model": i,
                            "model_sha256": state["model_sha256"]}
                        for c in ("A", "B"):
                            state[c] = new_game(game["board"], game["score"], game["paid"], step)
                            state[c]["over"] = game["over"]
                        state["stage"] = "A"
                    elif stage == "prefix" and (game["over"] or len(game["actions"]) == 12000):
                        state["elapsed"] = elapsed
                        state["_event"] = summarize(state, proc.memory_info().rss)
                state["elapsed"] = prev + time.monotonic()-started
                state["_wall"] = time.time()
                store.save(n, seq, state)
                seq += 1
            if hashlib.sha256(weights[i].tobytes()).hexdigest() != hashes[i]:
                raise ValueError("Frozen model mutated")
            n += 1
            if n % 25 == 0:
                verify(plan)
                size = sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())
                if size > 2000000000:
                    raise RuntimeError("Artifact budget")
                total = 5 * plan["seed_count"]
                print(f"games={n}/{total} elapsed={state['elapsed']:.1f}s bytes={size}", flush=True)
        verify(plan)
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
