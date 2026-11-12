"""Exact-budget afterstate TD from normal or authentic saved 4096 states."""

import numpy as np
from numba import njit

from learning_2048_phase6 import kernel as v1
from learning_2048_phase6.interactive import ranks
from learning_2048_phase14 import kernel as original
from learning_2048_phase14.mechanics import PATTERNS
from learning_2048_phase61 import kernel as v2
from learning_2048_phase62.states import validate_state


@njit(cache=True)
def train_segment(weights, board, chance, ties, version, paid2048, paid4096, alpha, learning):
    score = bonus2048 = 0
    actions = np.empty(len(ties), np.int8)
    # For thresholds 4096/8192/16384: number of afterstates and active tuple slots.
    board_visits = np.zeros(3, np.int64)
    tuple_visits = np.zeros(3, np.int64)
    board_changed = np.zeros(3, np.int64)
    tuple_changed = np.zeros(3, np.int64)
    effective_updates = 0
    td_abs = 0.0
    for step in range(len(ties)):
        boards, gains, legal = v1.candidates(board)
        if version == 1:
            q = v1.action_values(weights, board, boards, gains, legal, 13, paid2048, paid4096, 0)
        else:
            q = v2.action_values(weights, board, boards, gains, legal, 13, paid2048, paid4096, 0)
        action = original.choose(q, legal, ties[step])
        actions[step] = action
        after = boards[action]
        maximum = int(np.max(after))
        if not paid2048 and maximum >= 11:
            bonus2048 += 4096
            paid2048 = True
        if not paid4096 and maximum >= 12:
            paid4096 = True
        score += gains[action]
        pattern_max = np.zeros(len(PATTERNS), np.int8)
        for p in range(len(PATTERNS)):
            for j in range(4):
                pattern_max[p] = max(pattern_max[p], after[PATTERNS[p, j]])
        for k in range(3):
            threshold = 12 + k
            if maximum >= threshold:
                board_visits[k] += 1
            for p in range(len(PATTERNS)):
                if pattern_max[p] >= threshold:
                    tuple_visits[k] += 1
        board = original.spawn(after, chance[step, 0], chance[step, 1])
        nb, ng, nl = v1.candidates(board)
        reached_goal = maximum >= 13
        game_over = not nl.any()
        terminated = reached_goal or game_over
        truncated = step + 1 == len(ties) and not terminated
        if learning:
            if version == 1:
                target = (
                    0.0
                    if terminated
                    else np.max(
                        v1.action_values(weights, board, nb, ng, nl, 13, paid2048, paid4096, 0)
                    )
                )
                current = v1.value(weights, after)
                indices = v1.addresses(after)
            else:
                target = (
                    0.0
                    if terminated
                    else np.max(
                        v2.action_values(weights, board, nb, ng, nl, 13, paid2048, paid4096, 0)
                    )
                )
                current = v2.value(weights, after)
                indices = v2.addresses(after)
            delta = target - current
            if not np.isfinite(delta) or abs(delta) > 1e8:
                raise FloatingPointError("Nonfinite or extreme TD error")
            any_changed = False
            for p in range(len(PATTERNS)):
                previous = weights[p, indices[p]]
                updated = previous + alpha * delta / len(PATTERNS)
                if not np.isfinite(updated) or abs(updated) > 1e7:
                    raise FloatingPointError("Nonfinite or extreme weight")
                weights[p, indices[p]] = updated
                if weights[p, indices[p]] != previous:
                    any_changed = True
                    for k in range(3):
                        if pattern_max[p] >= 12 + k:
                            tuple_changed[k] += 1
            if any_changed:
                effective_updates += 1
                for k in range(3):
                    if maximum >= 12 + k:
                        board_changed[k] += 1
            td_abs += abs(delta)
        if terminated or truncated:
            return (
                score,
                bonus2048,
                step + 1,
                reached_goal,
                game_over,
                truncated,
                board,
                board_visits,
                tuple_visits,
                board_changed,
                tuple_changed,
                effective_updates,
                td_abs,
                actions[: step + 1],
            )
    raise RuntimeError("Unreachable")


def episode(
    weights, seed, *, version, initial_state=None, max_steps=4000, learning=False, alpha=0.1
):
    if version not in (1, 2) or type(seed) is not int or seed < 0:
        raise ValueError("Invalid representation or seed")
    expected = (17, (12 if version == 1 else 16) ** 4)
    if weights.shape != expected or weights.dtype != np.float32:
        raise ValueError("Weight representation mismatch")
    if not 1 <= max_steps <= 4000 or not 0 < alpha <= 0.1:
        raise ValueError("Invalid budget or learning rate")
    if learning and not weights.flags.writeable:
        raise ValueError("Cannot learn on readonly weights")
    if not weights.flags.writeable:
        weights = weights.copy()
    if initial_state is None:
        random = np.random.default_rng(seed)
        all_chance = random.random((max_steps + 2, 2))
        board = np.zeros(16, np.int8)
        board = original.spawn(board, all_chance[0, 0], all_chance[0, 1])
        board = original.spawn(board, all_chance[1, 0], all_chance[1, 1])
        chance = all_chance[2:]
        ties = np.random.default_rng(seed + 2**40).random(max_steps)
        paid2048 = paid4096 = False
        initial_score = 0
    else:
        validate_state(initial_state)
        board = ranks(initial_state["board"])
        random = np.random.default_rng()
        random.bit_generator.state = initial_state["environment_rng_state"]
        chance = random.random((max_steps, 2))
        tie_rng = np.random.default_rng()
        tie_rng.bit_generator.state = initial_state["tie_rng_state"]
        ties = tie_rng.random(max_steps)
        paid2048 = initial_state["reached2048"]
        paid4096 = initial_state["reached4096"]
        initial_score = initial_state["score"]
    result = train_segment(
        weights, board, chance, ties, version, paid2048, paid4096, alpha, learning
    )
    (
        score,
        bonus,
        steps,
        reached,
        over,
        truncated,
        board,
        board_visits,
        tuples,
        board_changed,
        tuple_changed,
        effective_updates,
        td_abs,
        actions,
    ) = result
    return {
        "seed": seed,
        "steps": int(steps),
        "updates": int(steps) if learning else 0,
        "score_gained": int(score),
        "initial_score": int(initial_score),
        "final_score": int(initial_score + score),
        "learning_reward": int(score + bonus),
        "bonus2048": int(bonus),
        "bonus4096": 0,
        "goal_reached": bool(reached),
        "game_over": bool(over),
        "truncated": bool(truncated),
        "max_tile": 1 << int(np.max(board)),
        "final_board": [0 if r == 0 else 1 << int(r) for r in board],
        "board_visits": board_visits.tolist(),
        "tuple_visits": tuples.tolist(),
        "board_effective_updates": board_changed.tolist(),
        "tuple_effective_updates": tuple_changed.tolist(),
        "effective_updates": int(effective_updates),
        "td_abs_sum": float(td_abs),
        "actions": actions.tolist(),
    }
