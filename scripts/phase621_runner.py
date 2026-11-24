"""Append-only paired games; resume exactly committed states, never replay completed games."""

import copy
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import psutil
from numba import njit

from learning_2048_phase6.kernel import candidates
from learning_2048_phase14.kernel import spawn
from learning_2048_phase61.model import load_checkpoint
from scripts.experiment_phase613 import rng_state
from scripts.experiment_phase614 import new_game, run_segment
from scripts.phase613_core import initial, streams
from scripts.phase613r_store import Store, write_exclusive
from scripts.phase621_policy import decision
from scripts.phase621_support import ROOT, RUN, check_budget, digest


@njit(cache=True)
def board_stats(board):
    _, _, legal = candidates(board)
    maximum = int(np.max(board))
    corner = int(
        board[0] == maximum or board[3] == maximum or board[12] == maximum or board[15] == maximum
    )
    return int(np.sum(board == 0)), int(np.sum(legal)), corner, maximum


@njit(cache=True)
def execute(board, action, u_value, u_position):
    after, gains, legal = candidates(board)
    if not legal[action]:
        raise ValueError("Illegal selected action")
    before_spawn_empty = int(np.sum(after[action] == 0))
    next_board = spawn(after[action], u_value, u_position)
    return next_board, int(gains[action]), before_spawn_empty


def q_list(q):
    return [float(v) if np.isfinite(v) else None for v in q]


def root_diagnostic(weights, board, paid, uniform):
    after, gains, legal = candidates(board)
    result = {
        "board": board.tolist(),
        "empty_post_spawn": int(np.sum(board == 0)),
        "legal": legal.tolist(),
        "conditions": {},
    }
    for label in ("A", "B"):
        tick = time.perf_counter_ns()
        action, q, mask, nodes = decision(weights, board, paid, uniform, label == "B")
        inference_ns = time.perf_counter_ns() - tick
        if not np.array_equal(mask, legal):
            raise ValueError("Diagnostic legality mismatch")
        ordered = np.sort(q[legal])
        result["conditions"][label] = {
            "q": q_list(q),
            "inference_ns": inference_ns,
            "action": int(action),
            "gap": float(ordered[-1] - ordered[-2]) if len(ordered) >= 2 else None,
            "ranking": sorted([a for a in range(4) if legal[a]], key=lambda a: (-q[a], a)),
            "selected_empty_before_spawn": int(np.sum(after[action] == 0)) if action >= 0 else None,
            "selected_empty_delta_after_spawn": int(np.sum(after[action] == 0))
            - int(np.sum(board == 0))
            - 1
            if action >= 0
            else None,
            "merge_score": int(gains[action]) if action >= 0 else None,
            "nodes": int(nodes),
        }
    result["changed"] = result["conditions"]["A"]["action"] != result["conditions"]["B"]["action"]
    return result


def new_branch(prefix):
    step = len(prefix["actions"])
    game = new_game(prefix["board"], prefix["score"], prefix["paid"], step)
    empty, legal, corner, _ = board_stats(np.array(game["board"], np.int8))
    game.update(
        over=prefix["over"],
        legal=[legal],
        corner=[corner],
        observed_empty=[empty],
        inference_ns=[],
        same_board_samples=[],
        scores=[],
    )
    return game


def branch_segment(game, weights, chance, ties, condition_b, limit=1000):
    game = copy.deepcopy(game)
    board = np.array(game["board"], np.int8)
    for _ in range(min(limit, 12000 - game["start"] - len(game["actions"]))):
        if game["over"]:
            break
        relative = len(game["actions"])
        step = game["start"] + relative
        tick = time.perf_counter_ns()
        action, _, _, nodes = decision(weights, board, game["paid"], ties[step], condition_b)
        nanoseconds = time.perf_counter_ns() - tick
        # Cross-policy diagnostics run outside the measured action call.
        if relative % 100 == 0:
            sample = root_diagnostic(weights, board, game["paid"], ties[step])
            sample.update(relative_step=relative, absolute_step=step, score=game["score"])
            game["same_board_samples"].append(sample)
        board, gain, _ = execute(board, action, *chance[step + 2])
        empty, legal, corner, rank = board_stats(board)
        game["score"] += gain
        game["paid"] = game["paid"] or rank >= 11
        game["actions"].append(int(action))
        game["ranks"].append(rank)
        game["empty"].append(empty)
        game["observed_empty"].append(empty)
        game["legal"].append(legal)
        game["corner"].append(corner)
        game["scores"].append(game["score"])
        game["inference_ns"].append(nanoseconds)
        game["nodes"] += int(nodes)
        game["over"] = legal == 0
    game["board"] = board.tolist()
    total = game["start"] + len(game["actions"])
    game["end_rng"] = {
        "chance": rng_state(game["seed"], 2 * (total + 2)),
        "ties": rng_state(game["seed"] + 2**40, total),
    }
    game["end_reason"] = "natural" if game["over"] else "limit" if total == 12000 else "checkpoint"
    return game


def verify_inputs(plan):
    for name, expected in plan["source_sha256"].items():
        if digest(Path(name)) != expected:
            raise ValueError(f"Preregistered source changed: {name}")
    for model in plan["models"]:
        if digest(Path(model["path"])) != model["sha256"]:
            raise ValueError("Frozen model changed")


def iter_chains(root):
    previous = None
    for ref, state in Store(root).iter_records():
        index, seq = ref["index"], ref["sequence"]
        if previous is None:
            valid = index == 0 and seq == 0
        elif index == previous[0]:
            valid = seq == previous[1] + 1 and not previous[2]["complete"]
        else:
            valid = index == previous[0] + 1 and seq == 0 and previous[2]["complete"]
        if not valid:
            raise ValueError("Missing, duplicate or unfinished predecessor checkpoint")
        previous = index, seq, state
        yield ref, state


def run(plan, root=RUN / "evaluation", max_commits=None):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    lock = root / "active.lock"
    write_exclusive(lock, json.dumps({"pid": os.getpid(), "wall": time.time()}).encode())
    try:
        verify_inputs(plan)
        weights = [load_checkpoint(m["path"])[0] for m in plan["models"]]
        before = [hashlib.sha256(w.tobytes()).hexdigest() for w in weights]
        for w in weights:
            w.flags.writeable = False
        # Warm both condition signatures without using evaluation or diagnostic boards.
        warm = np.array([12, 1, 0, 0] + [0] * 12, np.int8)
        for w in weights:
            for b in (False, True):
                decision(w, warm, True, 0.25, b)
        last = None
        for ref, state in iter_chains(root / "records"):
            last = ref, state
        n = 0 if last is None else last[0]["index"] + int(last[1]["complete"])
        seq = last[0]["sequence"] + 1 if last and not last[1]["complete"] else 0
        resumed = None if last is None or last[1]["complete"] else last[1]
        store = Store(root / "records")
        commits = 0
        while n < 5 * plan["seed_count"]:
            if check_budget() > 6800:
                return {"complete": False, "next_index": n, "reason": "time reserve"}
            j, i = divmod(n, 5)
            seed = plan["seed_start"] + j
            chance, ties = streams(seed)
            if resumed is not None:
                state, resumed = resumed, None
            elif seq == 0:
                state = {
                    "id": f"{j}/{i}",
                    "seed": seed,
                    "model": i,
                    "model_sha256": plan["models"][i]["sha256"],
                    "stage": "prefix",
                    "prefix": new_game(initial(chance)),
                    "complete": False,
                }
            if (
                state["id"] != f"{j}/{i}"
                or state["seed"] != seed
                or state["model_sha256"] != plan["models"][i]["sha256"]
            ):
                raise ValueError("Resume identity mismatch")
            if "checkpoint_rng" in state:
                cursor = state["checkpoint_rng"]["step"]
                if state["checkpoint_rng"]["chance"] != rng_state(seed, 2 * (cursor + 2)) or state[
                    "checkpoint_rng"
                ]["ties"] != rng_state(seed + 2**40, cursor):
                    raise ValueError("Checkpoint random stream cursor mismatch")
            stage = state["stage"]
            progress_before = (
                stage,
                state["complete"],
                tuple(len(state[key]["actions"]) for key in ("prefix", "A", "B") if key in state),
            )
            if stage == "prefix":
                p = state["prefix"]
                if not p["over"] and len(p["actions"]) < 12000 and not p["reached"]:
                    state["prefix"] = run_segment(
                        p, weights[i], chance, ties, False, True, 10.893623104348627, 10000
                    )
                p = state["prefix"]
                if p["reached"]:
                    t = len(p["actions"])
                    state["arrival"] = {
                        "board": p["board"],
                        "score": p["score"],
                        "step": t,
                        "paid": p["paid"],
                        "chance_rng": rng_state(seed, 2 * (t + 2)),
                        "tie_rng": rng_state(seed + 2**40, t),
                    }
                    state["first_decision"] = (
                        root_diagnostic(
                            weights[i],
                            np.array(p["board"], np.int8),
                            p["paid"],
                            ties[t] if t < 12000 else 0.0,
                        )
                        if t < 12000
                        else None
                    )
                    for label in ("A", "B"):
                        state[label] = new_branch(p)
                        state[label]["seed"] = seed
                        state[label]["end_rng"] = {
                            "chance": rng_state(seed, 2 * (t + 2)),
                            "ties": rng_state(seed + 2**40, t),
                        }
                        state[label]["end_reason"] = (
                            "natural" if p["over"] else "limit" if t == 12000 else "checkpoint"
                        )
                    state["stage"] = "A"
                elif p["over"] or len(p["actions"]) == 12000:
                    state["complete"] = True
            else:
                g = state[stage]
                if not g["over"] and g["start"] + len(g["actions"]) < 12000:
                    state[stage] = branch_segment(g, weights[i], chance, ties, stage == "B")
                g = state[stage]
                if g["over"] or g["start"] + len(g["actions"]) == 12000:
                    if stage == "A":
                        state["stage"] = "B"
                    else:
                        state["complete"] = True
            state["elapsed"] = check_budget()
            progress_after = (
                state["stage"],
                state["complete"],
                tuple(len(state[key]["actions"]) for key in ("prefix", "A", "B") if key in state),
            )
            if progress_after == progress_before:
                raise RuntimeError(
                    "Checkpoint made no progress; stop instead of repeating a segment"
                )
            state["wall"] = time.time()
            state["rss"] = psutil.Process().memory_info().rss
            current = state[state["stage"]]
            cursor = current["start"] + len(current["actions"])
            state["checkpoint_rng"] = {
                "stage": state["stage"],
                "step": cursor,
                "chance": rng_state(seed, 2 * (cursor + 2)),
                "ties": rng_state(seed + 2**40, cursor),
            }
            store.save(n, seq, state)
            commits += 1
            seq += 1
            if state["complete"]:
                n += 1
                seq = 0
                if n % 100 == 0:
                    verify_inputs(plan)
                    if before != [hashlib.sha256(w.tobytes()).hexdigest() for w in weights]:
                        raise ValueError("Frozen weights mutated")
                    print(
                        f"games={n}/{5 * plan['seed_count']} elapsed={check_budget():.1f}",
                        flush=True,
                    )
            if max_commits is not None and commits >= max_commits:
                return {
                    "complete": n == 5 * plan["seed_count"],
                    "next_index": n,
                    "commits_this_invocation": commits,
                }
        verify_inputs(plan)
        return {"complete": True, "games": n, "commits_this_invocation": commits}
    finally:
        lock.unlink()


def main():
    import subprocess

    if subprocess.check_output(["git", "status", "--porcelain"], text=True).strip():
        raise ValueError("Preregistration must be committed and worktree clean")
    plan = json.loads(Path("configs/phase621-plan.json").read_text())
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if not (ROOT / "evaluation-start.json").exists():
        from scripts.phase621_support import write_json

        write_json(
            ROOT / "evaluation-start.json",
            {
                "preregistration_commit": commit,
                "worktree_clean": True,
                "elapsed": check_budget(),
                "plan_sha256": digest(Path("configs/phase621-plan.json")),
            },
        )
    print(run(plan), flush=True)


if __name__ == "__main__":
    main()
