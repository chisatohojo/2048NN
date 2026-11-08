"""Same afterstate TD(0), with a first-win reward model and read-only diagnostics."""

import numpy as np
from numba import njit

from learning_2048_phase3d.reward import transition
from learning_2048_phase14 import kernel as old

VALUE_LIMIT = 1e8
WEIGHT_LIMIT = 1e7


@njit(cache=True)
def values(weights, board, boards, gains, legal, bonus, paid=False):
    q = old.action_values(weights, boards, gains, legal)
    before = np.max(board)
    for a in range(4):
        if legal[a]:
            _, extra, _ = transition(gains[a], before, np.max(boards[a]), True, paid, bonus)
            q[a] += extra
            if not np.isfinite(q[a]) or abs(q[a]) > VALUE_LIMIT:
                raise FloatingPointError("Nonfinite or extreme predicted return")
    return q


@njit(cache=True)
def play(weights, packed, rewards, chance, policy, alpha, bonus, learning, diagnostics=False):
    board = np.zeros(16, np.int8)
    board = old.spawn(board, chance[0, 0], chance[0, 1])
    board = old.spawn(board, chance[1, 0], chance[1, 1])
    actions = np.empty(len(policy), np.int8)
    score = total_bonus = events = 0
    paid = False
    td_abs = 0.0
    first_1024 = -1
    opportunities = declined = strict = 0
    max_gap = merge_max = 0.0
    sum_abs_value = max_abs_value = max_abs_q = 0.0
    for step in range(len(policy)):
        boards, gains, legal = old.candidates(board, packed, rewards)
        q = values(weights, board, boards, gains, legal, bonus, paid)
        action = old.choose(q, legal, policy[step])
        actions[step] = action
        after = boards[action]
        if diagnostics:
            best_win = -np.inf
            for a in range(4):
                if legal[a] and np.max(boards[a]) >= 11:
                    best_win = max(best_win, q[a])
            if np.isfinite(best_win):
                opportunities += 1
                if np.max(after) < 11:
                    declined += 1
                    strict += int(q[action] > best_win)
                    max_gap = max(max_gap, q[action] - best_win)
            estimate = 0.0 if np.max(after) >= 11 else old.value(weights, after)
            sum_abs_value += abs(estimate)
            max_abs_value = max(max_abs_value, abs(estimate))
            max_abs_q = max(max_abs_q, abs(q[action]))
            merge_max = max(merge_max, gains[action])
        _, extra, paid = transition(gains[action], np.max(board), np.max(after), True, paid, bonus)
        total_bonus += extra
        events += int(extra != 0)
        score += gains[action]
        board = old.spawn(after, chance[step + 2, 0], chance[step + 2, 1])
        if first_1024 < 0 and np.max(board) >= 10:
            first_1024 = step + 1
        won = np.max(after) >= 11
        nb, nr, nl = old.candidates(board, packed, rewards)
        terminated = won or not nl.any()
        truncated = step + 1 == len(policy) and not terminated
        if learning:
            # A terminal afterstate has zero remaining return; its reward was in the
            # preceding greedy backup, not added again to this terminal value.
            next_q = values(weights, board, nb, nr, nl, bonus, paid)
            target = old.td_target(next_q, terminated, truncated)
            delta = target - old.value(weights, after)
            if not np.isfinite(delta) or abs(delta) > VALUE_LIMIT:
                raise FloatingPointError("Nonfinite or extreme TD error")
            td_abs += abs(old.update(weights, after, target, alpha))
        if terminated or truncated:
            return (
                score,
                int(np.max(board)),
                step + 1,
                terminated,
                won,
                td_abs,
                actions[: step + 1],
                total_bonus,
                events,
                first_1024,
                opportunities,
                declined,
                strict,
                max_gap,
                sum_abs_value,
                max_abs_value,
                max_abs_q,
                merge_max,
            )
    raise RuntimeError("Unreachable")
