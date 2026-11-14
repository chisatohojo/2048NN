"""Audit immutable continuation and reproduce high-tile snapshots."""

import json
import os
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np  # noqa: E402

from learning_2048_phase6.kernel import candidates  # noqa: E402
from learning_2048_phase14.kernel import choose, spawn  # noqa: E402
from learning_2048_phase61.model import load_checkpoint  # noqa: E402
from learning_2048_phase610.expectimax_fast import action_values2  # noqa: E402
from scripts.analyze_phase613r import combined  # noqa: E402
from scripts.experiment_phase613 import check_inputs, digest, rng_state  # noqa: E402
from scripts.experiment_phase613r import ROOT  # noqa: E402
from scripts.phase613_core import advance, initial, streams  # noqa: E402
from scripts.phase613r_engine import event  # noqa: E402
from scripts.phase613r_store import Store  # noqa: E402


def main():
    if (ROOT / "active.lock").exists():
        raise ValueError("Process is active")
    plan = json.loads(Path("configs/phase613-preregistration.json").read_text())
    recovery = json.loads(Path("configs/phase613r-recovery.json").read_text())
    check_inputs(plan)
    for path, expected in recovery["source_sha256"].items():
        if digest(path) != expected:
            raise ValueError(f"Recovery source changed: {path}")
    rows = combined()
    weights = [load_checkpoint(plan["models"][str(i)]["path"])[0] for i in range(5)]
    finished = 0
    snapshots = 0
    for ref, state in Store(ROOT / "records").iter_records():
        if "_event" not in state:
            continue
        ev = state["_event"]
        if (event(state, ev["rss"]) != ev or ev["id"] != f"{ref['index']//5}/{ref['index']%5}"
                or ev["seed"] != plan["seed_start"]+ref["index"]//5
                or ev["over"] == ev["truncated"] or not 0 < ev["steps"] <= 12000
                or (ev["truncated"] and ev["steps"] != 12000)
                or ev["elapsed"] > plan["limits"]["seconds"]
                or ev["rss"] > plan["limits"]["rss_bytes"]):
            raise ValueError("Invalid continuation event")
        finished += 1
        for high in state["high"]:
            snapshots += 1
            seed, i = ev["seed"], ev["model"]
            chance, ties = streams(seed)
            board, score, paid = initial(chance), 0, False
            for step, action in enumerate(high["actions"]):
                q, legal, _ = action_values2(weights[i], board, 0, paid)
                if choose(q, legal, ties[step]) != action:
                    raise ValueError("Snapshot action differs")
                boards, gains, _ = candidates(board)
                score += int(gains[action])
                paid = paid or np.max(boards[action]) >= 11
                board = spawn(boards[action], *chance[step+2])
            if (board.tolist() != high["board"] or score != high["score"] or not paid
                    or high["model_sha256"] != plan["models"][str(i)]["sha256"]
                    or high["chance_rng_state"] != rng_state(seed, 2*(high["step"]+2))
                    or high["tie_rng_state"] != rng_state(seed+2**40, high["step"])):
                raise ValueError("Snapshot differs")
            remain = ev["steps"] - high["step"]
            if remain:
                replay = advance(weights[i], board, score, paid, high["step"], chance, ties, remain)
                if (replay[1] != ev["score"] or len(replay[3]) != remain
                        or (1 << int(np.max(replay[0]))) != ev["max_tile"]
                        or bool(replay[-1]) != ev["over"]):
                    raise ValueError("Snapshot continuation differs")
    if finished != len(rows)-368:
        raise ValueError("Duplicate or missing continuation events")
    size = sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())
    result = {"games": len(rows), "remaining": 5000-len(rows),
              "continuation_events": finished, "snapshots_replayed": snapshots,
              "old_ledger_unchanged": True, "models_verified": 5,
              "elapsed": max(x["elapsed"] for x in rows),
              "max_rss": max(x["rss"] for x in rows), "continuation_bytes": size}
    target = Path("artifacts/phase613r/verification.json")
    payload = json.dumps(result, indent=2) + "\n"
    if target.exists() and target.read_text() != payload:
        raise ValueError("Existing verification differs")
    if not target.exists():
        target.write_text(payload, encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
