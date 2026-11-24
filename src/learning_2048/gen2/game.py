"""Game execution and replay using the existing rules and Gymnasium environment."""

import base64
import time

from learning_2048.env import Game2048Env
from learning_2048.rules import move

from .network import Policy

SCHEMA = 1


def event(kind, **fields):
    return {"schema_version": SCHEMA, "type": kind, **fields}


def _spawn_byte(afterstate, board, action):
    changes = [i for i in range(16) if afterstate[i] != board[i]]
    if len(changes) != 1:
        raise ValueError("Expected exactly one spawned tile")
    cell = changes[0]
    if afterstate[cell] != 0 or board[cell] not in (2, 4):
        raise ValueError("Illegal spawn")
    return action | (cell << 2) | ((board[cell] == 4) << 6)


def play(individual, seed, cap, *, frame_sink=None):
    begin = time.perf_counter_ns()
    policy = Policy(individual.genome)
    env = Game2048Env(terminate_on_win=False)
    obs, info = env.reset(seed=seed)
    initial = obs.tolist()
    board = tuple(initial)
    moves = bytearray()
    milestones = []
    maximum = max(board)
    inference_ns = 0
    terminal = False
    for step in range(1, cap + 1):
        choices = [move(board, action) for action in range(4)]
        mask = [choice[2] for choice in choices]
        started = time.perf_counter_ns()
        action = policy.choose(board, mask)
        inference_ns += time.perf_counter_ns() - started
        if action is None:
            raise RuntimeError("Unexpected terminal board before move")
        obs, _, terminal, _, info = env.step(action)
        board = tuple(obs.tolist())
        packed = _spawn_byte(choices[action][0], board, action)
        moves.append(packed)
        if frame_sink is not None:
            frame_sink(_frame(step, packed, board, info["score"]))
        if info["max_tile"] > maximum:
            maximum = info["max_tile"]
            milestones.append(event("tile_reached", step=step, tile=maximum))
        if terminal:
            break
    record = {
        "schema_version": SCHEMA,
        "individual_id": individual.id,
        "generation": individual.generation,
        "seed": seed,
        "start": event("game_start", board=initial),
        "moves_b64": base64.b64encode(moves).decode("ascii"),
        "milestones": milestones,
        "finish": event("game_end", board=list(board)),
        "step_count": len(moves),
        "score": info["score"],
        "max_tile": maximum,
        "end_reason": "natural_game_over" if terminal else "step_cap",
        "spawn_rng_final": env.np_random.bit_generator.state,
    }
    return record, {
        "inference_ns": inference_ns,
        "game_ns": time.perf_counter_ns() - begin,
    }


def _frame(step, packed, board, score):
    return event(
        "board_move",
        step=step,
        action=packed & 3,
        spawn_cell=(packed >> 2) & 15,
        spawn_tile=4 if packed & 64 else 2,
        board=list(board),
        score=score,
    )


def replay(record, cap, *, frame_sink=None):
    """Check the committed actions, RNG and spawn bytes without invoking a policy."""
    env = Game2048Env(terminate_on_win=False)
    obs, info = env.reset(seed=record["seed"])
    if obs.tolist() != record["start"]["board"] or record["schema_version"] != SCHEMA:
        raise ValueError("Replay start mismatch")
    board = tuple(obs.tolist())
    stream = base64.b64decode(record["moves_b64"], validate=True)
    if len(stream) != record["step_count"] or not 1 <= len(stream) <= cap:
        raise ValueError("Replay length mismatch")
    terminal = False
    maximum = max(board)
    milestones = []
    for step, packed in enumerate(stream, 1):
        action = packed & 3
        afterstate, _, valid = move(board, action)
        if terminal or not valid:
            raise ValueError("Replay includes illegal action")
        obs, _, terminal, _, info = env.step(action)
        board = tuple(obs.tolist())
        if _spawn_byte(afterstate, board, action) != packed:
            raise ValueError("Replay spawn mismatch")
        if info["max_tile"] > maximum:
            maximum = info["max_tile"]
            milestones.append(event("tile_reached", step=step, tile=maximum))
        if frame_sink is not None:
            frame_sink(_frame(step, packed, board, info["score"]))
    reason = "natural_game_over" if terminal else "step_cap"
    if (
        list(board) != record["finish"]["board"]
        or info["score"] != record["score"]
        or maximum != record["max_tile"]
        or milestones != record["milestones"]
        or env.np_random.bit_generator.state != record["spawn_rng_final"]
        or reason != record["end_reason"]
        or (not terminal and len(stream) != cap)
    ):
        raise ValueError("Replay final state mismatch")
