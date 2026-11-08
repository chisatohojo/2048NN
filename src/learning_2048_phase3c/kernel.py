"""Backward accumulating traces, truncated by age, with unchanged greedy backups."""

import numpy as np
from numba import njit

from learning_2048_phase14 import kernel as old
from learning_2048_phase14.mechanics import PATTERNS


@njit(cache=True)
def trace_update(weights, history, step, target, alpha, decay):
    """Include the current feature and every previous occurrence, newest first."""
    current = history[step % len(history)]
    estimate = 0.0
    for p in range(len(PATTERNS)):
        estimate += weights[p, current[p]]
    delta = target - estimate
    if not np.isfinite(delta):
        raise FloatingPointError("Nonfinite TD error")
    count = min(step + 1, len(history))
    for p in range(len(PATTERNS)):
        for age in range(count):
            address = history[(step - age) % len(history), p]
            weights[p, address] += alpha * delta / len(PATTERNS) * decay[age]
            if not np.isfinite(weights[p, address]):
                raise FloatingPointError("Nonfinite trace weight")
    return delta, count * len(PATTERNS)


@njit(cache=True)
def play(weights, packed, rewards, chance, policy, alpha, lam, horizon):
    board = np.zeros(16, dtype=np.int8)
    board = old.spawn(board, chance[0, 0], chance[0, 1])
    board = old.spawn(board, chance[1, 0], chance[1, 1])
    actions = np.empty(len(policy), dtype=np.int8)
    history = np.empty((horizon, len(PATTERNS)), dtype=np.int64)
    decay = np.array([lam**age for age in range(horizon)])
    score = writes = 0
    td_abs = 0.0
    for step in range(len(policy)):
        boards, gains, legal = old.candidates(board, packed, rewards)
        q = old.action_values(weights, boards, gains, legal)
        action = old.choose(q, legal, policy[step])
        actions[step] = action
        after = boards[action]
        board = old.spawn(after, chance[step + 2, 0], chance[step + 2, 1])
        score += gains[action]
        won = np.max(after) >= 11
        nb, nr, nl = old.candidates(board, packed, rewards)
        terminated = won or not nl.any()
        truncated = step + 1 == len(policy) and not terminated
        target = old.td_target(old.action_values(weights, nb, nr, nl), terminated, truncated)
        if lam == 0.0:
            delta = old.update(weights, after, target, alpha)
            count = len(PATTERNS)
        else:
            history[step % horizon] = old.addresses(after)
            delta, count = trace_update(weights, history, step, target, alpha, decay)
        writes += count
        td_abs += abs(delta)
        if terminated or truncated:
            return (
                score,
                int(np.max(board)),
                step + 1,
                terminated,
                won,
                td_abs,
                actions[: step + 1],
                writes,
            )
    raise RuntimeError("Unreachable")
