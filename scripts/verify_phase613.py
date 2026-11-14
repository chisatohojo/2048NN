"""Validate the frozen inputs, ordered ledger and high-tile replay."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np  # noqa: E402

from learning_2048_phase6.kernel import candidates  # noqa: E402
from learning_2048_phase14.kernel import choose, spawn  # noqa: E402
from learning_2048_phase61.model import load_checkpoint  # noqa: E402
from learning_2048_phase610.expectimax_fast import action_values2  # noqa: E402
from scripts.experiment_phase613 import check_inputs, rng_state  # noqa: E402
from scripts.phase613_core import advance, initial, streams  # noqa: E402


def main():
    plan = json.loads(Path("configs/phase613-preregistration.json").read_text())
    committed = json.loads(subprocess.check_output([
        "git", "show", "66aef0e:configs/phase613-preregistration.json"
    ]))
    if plan != committed:
        raise ValueError("Preregistration differs from committed version")
    check_inputs(plan)
    root = Path("runs/phase613-independent")
    partial = "--allow-partial" in sys.argv[1:]
    if (root / "active.lock").exists():
        raise ValueError("Evaluation is running")
    if (root / "checkpoint.json").exists() and not partial:
        raise ValueError("Checkpoint requires audit")
    path = root / "events.jsonl"
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    weights = [load_checkpoint(plan["models"][str(i)]["path"])[0] for i in range(5)]
    snapshots = 0
    for n, row in enumerate(rows):
        j, i = divmod(n, 5)
        if (row["id"] != f"{j}/{i}" or row["seed"] != plan["seed_start"] + j
                or row["model"] != i or row["over"] == row["truncated"]
                or not 0 < row["steps"] <= 12000
                or (row["truncated"] and row["steps"] != 12000)
                or row["elapsed"] > plan["limits"]["seconds"]
                or row["rss"] > plan["limits"]["rss_bytes"]):
            raise ValueError(f"Invalid event {n}")
        for high in row["high"]:
            snapshots += 1
            seed = row["seed"]
            chance, ties = streams(seed)
            board, score, paid = initial(chance), 0, False
            for step, action in enumerate(high["actions"]):
                q, legal, _ = action_values2(weights[i], board, 0, paid)
                if choose(q, legal, ties[step]) != action:
                    raise ValueError("Snapshot action differs from frozen policy")
                boards, gains, _ = candidates(board)
                score += int(gains[action])
                paid = paid or np.max(boards[action]) >= 11
                board = spawn(boards[action], *chance[step + 2])
            if (board.tolist() != high["board"] or score != high["score"]
                    or len(high["actions"]) != high["step"] or not paid
                    or high["model_sha256"] != plan["models"][str(i)]["sha256"]
                    or high["chance_rng_state"] != rng_state(seed, 2 * (high["step"] + 2))
                    or high["tie_rng_state"] != rng_state(seed + 2**40, high["step"])):
                raise ValueError("Snapshot replay mismatch")
            remaining = row["steps"] - high["step"]
            if remaining:
                replay = advance(weights[i], board, score, paid, high["step"],
                                 chance, ties, remaining)
                if (int(replay[1]) != row["score"] or len(replay[3]) != remaining
                        or (1 << int(np.max(replay[0]))) != row["max_tile"]
                        or bool(replay[-1]) != row["over"]):
                    raise ValueError("Snapshot continuation mismatch")
    result = {"games": len(rows), "remaining": 5000 - len(rows),
              "partial": len(rows) != 5000,
              "snapshots_replayed": snapshots,
              "ledger_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
              "models_verified": 5, "sources_verified": len(plan["source_sha256"]),
              "elapsed": max(x["elapsed"] for x in rows),
              "max_rss": max(x["rss"] for x in rows)}
    target = Path("artifacts/phase613/verification.json")
    payload = json.dumps(result, indent=2) + "\n"
    if target.exists() and target.read_text() != payload:
        raise ValueError("Existing verification differs")
    if not target.exists():
        target.write_text(payload, encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
