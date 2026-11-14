"""Replay only recorded actions and verify each saved four-way policy decision."""

import hashlib
import json
import os
import time
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np  # noqa: E402
import psutil  # noqa: E402
from numba import njit  # noqa: E402

from learning_2048_phase6.kernel import candidates  # noqa: E402
from learning_2048_phase14.kernel import choose, spawn  # noqa: E402
from learning_2048_phase61.model import load_checkpoint  # noqa: E402
from learning_2048_phase610.expectimax_fast import action_values2  # noqa: E402
from scripts.experiment_phase618 import LABELS, ROOT, verify  # noqa: E402
from scripts.phase613_core import initial, streams  # noqa: E402
from scripts.phase613r_store import Store  # noqa: E402
from scripts.phase618_policy import ALPHAS, mixed_weights  # noqa: E402


@njit(cache=True)
def replay(w, board, score, paid, start, actions, chance, ties):
    board = board.copy()
    nodes = 0
    for j in range(len(actions)):
        q, legal, n = action_values2(w, board, 0, paid)
        a = actions[j]
        if not np.any(legal) or a != choose(q, legal, ties[start+j]):
            raise ValueError("Recorded policy action differs")
        boards, gains, _ = candidates(board)
        score += gains[a]
        paid = paid or int(np.max(boards[a])) >= 11
        board = spawn(boards[a], chance[start+j+2, 0], chance[start+j+2, 1])
        nodes += n
    _, _, legal = candidates(board)
    return board, score, paid, not np.any(legal), nodes


def check_game(w, game, board, score, paid, chance, ties):
    if game["start"]+len(game["actions"]) > 12000:
        raise ValueError("Excessive game length")
    result = replay(w, board, score, paid, game["start"],
                    np.array(game["actions"], np.int8), chance, ties)
    if (result[0].tolist() != game["board"] or result[1] != game["score"]
            or result[2] != game["paid"] or result[3] != game["over"]
            or result[4] != game["nodes"]):
        raise ValueError("Recorded game terminal state differs")
    return len(game["actions"])


def main():
    started = time.monotonic()
    plan = json.loads(Path("configs/phase618-plan.json").read_text())
    verify(plan)
    weights = []
    for m in plan["models"]:
        one, _ = load_checkpoint(m["stage1"]["path"])
        two, _ = load_checkpoint(m["stage2"]["path"])
        weights.append([mixed_weights(one, two, a) for a in ALPHAS])
    hashes = [[hashlib.sha256(w.tobytes()).hexdigest() for w in model] for model in weights]
    games = branches = moves = 0
    last = None
    for ref, state in Store(ROOT / "records").iter_records():
        if not state["complete"]:
            continue
        i, j = state["model"], games//5
        if (ref["index"] != games or state["id"] != f"{j}/{i}" or i != games % 5
                or state["seed"] != plan["seed_start"]+j):
            raise ValueError("Completed checkpoint gap or duplicate")
        chance, ties = streams(state["seed"])
        p = state["prefix"]
        moves += check_game(weights[i][0], p, initial(chance), 0, False, chance, ties)
        if p["reached"]:
            board = np.array(p["board"], np.int8)
            if np.max(board) < 12 or state["arrival"]["board"] != p["board"]:
                raise ValueError("Invalid arrival")
            for k, label in enumerate(LABELS):
                moves += check_game(weights[i][k], state[label], board, p["score"], p["paid"],
                                    chance, ties)
                branches += 1
        games += 1
        last = state
        if games % 200 == 0:
            print(f"verified={games} branches={branches}", flush=True)
        if psutil.Process().memory_info().rss > plan["limits"]["rss_bytes"]:
            raise RuntimeError("RSS limit")
    if games != 5*plan["seed_count"] or last is None:
        raise ValueError("Incomplete evaluation")
    for i, tables in enumerate(weights):
        if [hashlib.sha256(w.tobytes()).hexdigest() for w in tables] != hashes[i]:
            raise ValueError("Weights changed")
    verify(plan)
    result = {"games": games, "branches": branches, "moves_verified": moves,
              "seconds": time.monotonic()-started, "rss_bytes": psutil.Process().memory_info().rss}
    path = Path("artifacts/phase618/verification.json")
    with path.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
