"""Verify committed events and replay recorded actions, without policy reruns."""

import hashlib
import json
import os
import subprocess
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np  # noqa: E402
from numba import njit  # noqa: E402

from learning_2048_phase6.kernel import candidates  # noqa: E402
from learning_2048_phase14.kernel import spawn  # noqa: E402
from scripts.analyze_phase614 import events  # noqa: E402
from scripts.experiment_phase613 import rng_state  # noqa: E402
from scripts.experiment_phase614 import ROOT, summarize, verify  # noqa: E402
from scripts.phase613_core import initial, streams  # noqa: E402
from scripts.phase613r_store import Store  # noqa: E402


@njit(cache=True)
def replay(board, actions, chance, start, score):
    board = board.copy()
    for j in range(len(actions)):
        boards, gains, legal = candidates(board)
        a = actions[j]
        if not legal[a]:
            raise ValueError("Illegal saved action")
        score += gains[a]
        board = spawn(boards[a], chance[start+j+2, 0], chance[start+j+2, 1])
    return board, score


def main():
    if (ROOT / "active.lock").exists():
        raise ValueError("Evaluation is active")
    plan = json.loads(Path("configs/phase614-plan.json").read_text())
    committed = json.loads(subprocess.check_output(
        ["git", "show", "7baab3e:configs/phase614-plan.json"]
    ))
    if plan != committed:
        raise ValueError("Registered plan changed")
    verify(plan)
    rows = events()
    if len(rows) != 2000:
        raise ValueError("Incomplete evaluation")
    count, arrivals = 0, 0
    for ref, state in Store(ROOT / "records").iter_records():
        if "_event" not in state:
            continue
        n = ref["index"]
        event = state["_event"]
        temp = {**state, "elapsed": event["elapsed"]}
        if (event != summarize(temp, event["rss"]) or state["id"] != f"{n//5}/{n%5}"
                or state["seed"] != plan["seed_start"]+n//5 or state["model"] != n%5
                or event["elapsed"] > plan["limits"]["seconds"]
                or event["rss"] > plan["limits"]["rss_bytes"]):
            raise ValueError("Bad event, resource or model mapping")
        count += 1
        p = state["prefix"]
        seed = state["seed"]
        chance, ties = streams(seed)
        board, score = replay(initial(chance), np.array(p["actions"], np.int8), chance, 0, 0)
        if board.tolist() != p["board"] or int(score) != p["score"]:
            raise ValueError("Prefix replay mismatch")
        if p["reached"]:
            arrivals += 1
            arrival = state["arrival"]
            step = len(p["actions"])
            if (arrival["board"] != p["board"] or arrival["score"] != p["score"]
                    or arrival["actions"] != p["actions"] or arrival["step"] != step
                    or arrival["seed"] != seed or arrival["model"] != n % 5
                    or not arrival["paid_2048"] or not p["ranks"]
                    or p["ranks"][-1] < 12 or any(r >= 12 for r in p["ranks"][:-1])
                    or arrival["model_sha256"] != plan["models"][str(n%5)]["sha256"]
                    or arrival["chance_rng_state"] != rng_state(seed, 2*(step+2))
                    or arrival["tie_rng_state"] != rng_state(seed+2**40, step)):
                raise ValueError("Arrival checkpoint mismatch")
            for condition in ("A", "B"):
                branch = state[condition]
                end, branch_score = replay(board, np.array(branch["actions"], np.int8),
                                           chance, step, score)
                if (end.tolist() != branch["board"] or int(branch_score) != branch["score"]
                        or branch["start"] != step or branch["fallbacks"] > branch["triggers"]):
                    raise ValueError("Branch replay mismatch")
    if count != len(rows):
        raise ValueError("Duplicate or missing completed event")
    h = hashlib.sha256()
    for row in rows:
        h.update((json.dumps(row, sort_keys=True, separators=(",", ":"))+"\n").encode())
    result = {"games": count, "arrival_checkpoints_replayed": arrivals,
              "canonical_event_sha256": h.hexdigest(), "models_verified": len(plan["models"]),
              "registered_sources_verified": len(plan["source_sha256"]),
              "elapsed": max(r["elapsed"] for r in rows), "rss": max(r["rss"] for r in rows),
              "bytes": sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())}
    target = Path("artifacts/phase614/verification.json")
    payload = json.dumps(result, indent=2) + "\n"
    if target.exists() and target.read_text() != payload:
        raise ValueError("Existing verification differs")
    if not target.exists():
        target.write_text(payload, encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
