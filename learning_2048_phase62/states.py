"""Capture authentic high-tile game states and verify original continuation exactly."""

import hashlib
import struct

import numpy as np

from learning_2048.env import Game2048Env
from learning_2048.rules import moves_available
from learning_2048_phase6 import kernel
from learning_2048_phase6.interactive import ranks
from learning_2048_phase14 import kernel as original


def trace_step(hasher, board, score, action, terminated):
    hasher.update(
        struct.pack("<16qqb?", *[int(v) for v in board], int(score), int(action), terminated)
    )


def capture(seed, source_index, source_sha, weights, episode):
    env = Game2048Env(terminate_on_win=False)
    board, _ = env.reset(seed=seed)
    actions = episode["actions"]
    snapshot = None
    tail_hash = hashlib.sha256()
    for i, action in enumerate(actions):
        board, _, terminated, _, info = env.step(action)
        if not info["moved"]:
            raise ValueError("Source trajectory contains illegal action")
        if snapshot is not None:
            trace_step(tail_hash, board, env.score, action, terminated)
        if snapshot is None and info["max_tile"] >= 4096:
            if terminated or i + 1 >= len(actions):
                return None
            tie_rng = np.random.default_rng(seed + 2**40)
            tie_rng.random(i + 1)
            snapshot = {
                "schema": "phase62-authentic-state-v1",
                "source_index": source_index,
                "source_model_sha256": source_sha,
                "seed": seed,
                "board": board.tolist(),
                "score": int(env.score),
                "steps": i + 1,
                "reached2048": bool(env.won),
                "reached4096": True,
                "game_over": False,
                "terminated": False,
                "environment_rng_state": env.np_random.bit_generator.state,
                "tie_rng_state": tie_rng.bit_generator.state,
                "history_actions": actions[: i + 1],
                "empty_cells": int(np.count_nonzero(board == 0)),
                "max_tile": int(max(board)),
                "count4096": int(np.count_nonzero(board == 4096)),
            }
    if snapshot is None:
        return None
    if (
        env.score != episode["score"]
        or max(board) != episode["max_tile"]
        or len(actions) != episode["steps"]
    ):
        raise ValueError("Replay differs from source episode")
    snapshot["tail_sha256"] = tail_hash.hexdigest()
    snapshot["final_board"] = board.tolist()
    snapshot["final_score"] = int(env.score)
    snapshot["final_game_over"] = bool(episode["game_over"])
    snapshot["final_truncated"] = bool(episode["truncated"])
    snapshot["total_steps"] = len(actions)
    snapshot["remaining_actions"] = actions[snapshot["steps"] :]
    verify_resume(snapshot, weights, snapshot["remaining_actions"])
    return snapshot


def verify_resume(snapshot, weights, expected_actions):
    env = Game2048Env(terminate_on_win=False)
    env.reset(seed=0)
    env._board = tuple(snapshot["board"])
    env.score = snapshot["score"]
    env.won = snapshot["reached2048"]
    env._ended = False
    env.np_random.bit_generator.state = snapshot["environment_rng_state"]
    tie_rng = np.random.default_rng()
    tie_rng.bit_generator.state = snapshot["tie_rng_state"]
    trace = hashlib.sha256()
    for expected in expected_actions:
        current = ranks(env._board)
        boards, gains, legal = kernel.candidates(current)
        q = kernel.action_values(weights, current, boards, gains, legal, 0, True, True, 0)
        action = int(original.choose(q, legal, tie_rng.random()))
        if action != expected:
            raise ValueError("Restored policy action differs")
        board, _, terminated, _, info = env.step(action)
        if not info["moved"]:
            raise ValueError("Restored policy selected illegal move")
        trace_step(trace, board, env.score, action, terminated)
    if (
        trace.hexdigest() != snapshot["tail_sha256"]
        or list(env._board) != snapshot["final_board"]
        or env.score != snapshot["final_score"]
        or bool(env._ended) != snapshot["final_game_over"]
    ):
        raise ValueError("Restored trajectory differs")
    return True


def validate_state(snapshot):
    board = snapshot["board"]
    if (
        snapshot.get("schema") != "phase62-authentic-state-v1"
        or len(board) != 16
        or any(type(x) is not int or x < 0 or (x and x & (x - 1)) for x in board)
        or max(board) < 4096
        or snapshot.get("terminated")
        or snapshot.get("game_over")
        or not snapshot.get("reached2048")
        or not snapshot.get("reached4096")
        or len(snapshot["history_actions"]) != snapshot["steps"]
        or type(snapshot.get("score")) is not int
        or snapshot["score"] < 0
        or snapshot.get("max_tile") != max(board)
        or snapshot.get("empty_cells") != board.count(0)
        or snapshot.get("count4096") != board.count(4096)
        or not moves_available(tuple(board))
    ):
        raise ValueError("Invalid authentic high-tile state")
    return True
