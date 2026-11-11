"""Greedy evaluation with direct, per-action legality auditing and no update branch."""

import numpy as np
from numba import njit

from learning_2048_phase3d.kernel import values
from learning_2048_phase14 import kernel as old
from learning_2048_phase14.mechanics import line_tables


@njit(cache=True)
def play(weights, packed, rewards, chance, ties, bonus):
    board = np.zeros(16, np.int8)
    board = old.spawn(old.spawn(board, chance[0, 0], chance[0, 1]), chance[1, 0], chance[1, 1])
    actions = np.empty(len(ties), np.int8)
    score = invalid = 0
    first_1024 = -1
    for step in range(len(ties)):
        boards, gains, legal = old.candidates(board, packed, rewards)
        q = values(weights, board, boards, gains, legal, bonus)
        action = old.choose(q, legal, ties[step])
        if action < 0 or action >= 4 or not legal[action]:
            invalid += 1
            raise ValueError("Illegal action selected; stop final evaluation")
        actions[step] = action
        after = boards[action]
        score += gains[action]
        board = old.spawn(after, chance[step + 2, 0], chance[step + 2, 1])
        if first_1024 < 0 and np.max(board) >= 10:
            first_1024 = step + 1
        won = np.max(after) >= 11
        _, _, next_legal = old.candidates(board, packed, rewards)
        terminated = won or not next_legal.any()
        if terminated or step + 1 == len(ties):
            return (
                score,
                int(np.max(board)),
                step + 1,
                terminated,
                won,
                invalid,
                first_1024,
                actions[: step + 1],
            )
    raise RuntimeError("Unreachable")


def episode(policy, seed):
    if type(seed) is not int or seed < 0 or policy.weights.flags.writeable:
        raise ValueError("Nonnegative seed and read-only weights required")
    chance = np.random.default_rng(seed).random((policy.max_steps + 2, 2))
    ties = np.random.default_rng(seed + 2**40).random(policy.max_steps)
    r = play(policy.weights, *line_tables(), chance, ties, policy.inference_bonus)
    score, maximum, length, terminated, won, invalid, first, actions = r
    return {
        "seed": seed,
        "score": score,
        "max_tile": 1 << maximum,
        "length": length,
        "terminated": bool(terminated),
        "won": bool(won),
        "truncated": not bool(terminated),
        "game_over": bool(terminated and not won),
        "invalid_actions": invalid,
        "first_1024_step": None if first < 0 else first,
        "actions": actions.tolist(),
    }
