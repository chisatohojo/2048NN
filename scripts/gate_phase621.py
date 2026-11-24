"""Ten-thousand-board correctness gate and fresh-seed runner/resume smoke."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
from numba import njit

from learning_2048_phase6.kernel import candidates
from learning_2048_phase14.kernel import spawn
from learning_2048_phase61.model import load_checkpoint
from learning_2048_phase610.expectimax_fast import action_values2
from scripts.experiment_phase614 import new_game, run_segment
from scripts.phase613_core import initial, streams
from scripts.phase621_policy import adjusted_values2, decision, values
from scripts.phase621_reference import reference_values
from scripts.phase621_runner import branch_segment, iter_chains, new_branch, run
from scripts.phase621_support import GATE_SEED, ROOT, RUN, TECH_START, check_budget, write_json


@njit(cache=True)
def verify_prefix(weights, saved_actions, chance, ties):
    board = spawn(
        spawn(np.zeros(16, np.int8), chance[0, 0], chance[0, 1]), chance[1, 0], chance[1, 1]
    )
    score = 0
    paid = False
    for j in range(len(saved_actions)):
        if np.max(board) >= 12:
            raise ValueError("Saved prefix continued after first 4096")
        a, _, _, _ = decision(weights, board, paid, ties[j], True)
        if a != saved_actions[j]:
            raise ValueError("B's pre-4096 action sequence differs from A")
        after, gains, _ = candidates(board)
        score += gains[a]
        paid = paid or np.max(after[a]) >= 11
        board = spawn(after[a], chance[j + 2, 0], chance[j + 2, 1])
    return board, score


def source_models():
    prior = json.loads(Path("configs/phase618-plan.json").read_text())
    return [m["stage1"] for m in prior["models"]]


def main():
    started = time.monotonic()
    rng = np.random.default_rng(GATE_SEED)
    models = source_models()
    checked = virtual = nonterminal = 0
    max_error = max_delta = 0.0
    technical = []
    for i, model in enumerate(models):
        weights, _ = load_checkpoint(model["path"])
        before = hashlib.sha256(weights.tobytes()).hexdigest()
        weights.flags.writeable = False
        for j in range(2000):
            board = rng.integers(0, 15 if j % 2 else 12, size=16, dtype=np.int8)
            board[rng.random(16) < 0.25] = 0
            if j == 0:
                board = np.array([12, 1, 2, 1, 1, 2, 1, 2, 2, 1, 2, 1, 1, 2, 1, 2], np.int8)
            if j == 1:
                board[:] = 0
                board[:2] = 11
            paid = bool(board.max() >= 11)
            q0, mask0, nodes0 = action_values2(weights, board, 0, paid)
            off, off_mask, off_nodes = adjusted_values2(weights, board, 0, paid, False)
            if not (
                np.array_equal(q0, off) and np.array_equal(mask0, off_mask) and nodes0 == off_nodes
            ):
                raise ValueError("Correction-disabled cloned tree differs from original")
            q, mask, nodes = values(weights, board, paid, True)
            ref, ref_mask, ref_nodes = reference_values(weights, board, paid, True)
            if not (
                np.array_equal(mask, ref_mask)
                and np.array_equal(mask, mask0)
                and nodes == ref_nodes == nodes0
                and np.allclose(q[mask], ref[mask], rtol=0, atol=1e-8)
            ):
                raise ValueError("Independent reference or legal/node count mismatch")
            if mask.any():
                error = float(np.max(np.abs(q[mask] - ref[mask])))
                delta = q[mask] - q0[mask]
                if np.any(delta < -1e-8) or np.any(delta > 400 + 1e-8):
                    raise ValueError("Correction accumulated above 400 or below zero")
                max_error, max_delta = max(max_error, error), max(max_delta, float(delta.max()))
                nonterminal += 1
            if board.max() < 12 and not np.array_equal(q, q0):
                raise ValueError("Actual root has not reached 4096")
            after, _, _ = candidates(board)
            virtual += board.max() < 12 and np.any(after >= 12)
            checked += 1
        for j in range(4):
            seed = TECH_START + i * 10 + j
            chance, ties = streams(seed)
            prefix = new_game(initial(chance))
            tick = time.perf_counter()
            while not prefix["over"] and not prefix["reached"] and len(prefix["actions"]) < 12000:
                prefix = run_segment(
                    prefix, weights, chance, ties, False, True, 10.893623104348627, 10000
                )
            b, score = verify_prefix(weights, np.array(prefix["actions"], np.int8), chance, ties)
            if b.tolist() != prefix["board"] or int(score) != prefix["score"]:
                raise ValueError("Technical common prefix parity failed")
            record = {
                "seed": seed,
                "model": i,
                "arrived": prefix["reached"],
                "prefix_steps": len(prefix["actions"]),
                "prefix_parity": True,
            }
            if prefix["reached"]:
                for label in ("A", "B"):
                    g = new_branch(prefix)
                    g["seed"] = seed
                    while not g["over"] and g["start"] + len(g["actions"]) < 12000:
                        g = branch_segment(g, weights, chance, ties, label == "B")
                    record[label] = {"moves": len(g["actions"]), "over": g["over"]}
            record["seconds"] = time.perf_counter() - tick
            technical.append(record)
        if hashlib.sha256(weights.tobytes()).hexdigest() != before:
            raise ValueError("Weights changed in gate")
        check_budget()
    smoke_plan = {
        "models": models,
        "source_sha256": {},
        "seed_start": TECH_START + 500,
        "seed_count": 1,
    }
    smoke_root = RUN / "technical-runner-v3"
    first = run(smoke_plan, smoke_root, max_commits=2)
    if first["complete"]:
        raise ValueError("Technical interruption did not leave a checkpoint")
    resumed = run(smoke_plan, smoke_root)
    old_count = sum(1 for _ in iter_chains(smoke_root / "records"))
    noop = run(smoke_plan, smoke_root)
    new_count = sum(1 for _ in iter_chains(smoke_root / "records"))
    if not resumed["complete"] or noop["commits_this_invocation"] or old_count != new_count:
        raise ValueError("Runner resume repeated completed games")
    out = {
        "boards": checked,
        "nonterminal_boards": nonterminal,
        "virtual4096_boards": int(virtual),
        "max_reference_abs_error": max_error,
        "max_root_q_increment": max_delta,
        "disabled_tree_bitwise_equal": True,
        "legal_mask_and_nodes_identical": True,
        "technical_games": technical,
        "runner_smoke": {"first": first, "resumed": resumed, "completed_noop": noop},
        "elapsed_seconds": time.monotonic() - started,
        "projected_2000_seconds_2x": 2 * 100 * sum(g["seconds"] for g in technical),
        "status": "PASS",
    }
    write_json(ROOT / "gate.json", out)
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
