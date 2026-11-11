"""Continuation kernels: exact moves, 17 tuples; ranks >= 2048 share old feature slot."""

import numpy as np
from numba import njit

from learning_2048_phase14 import kernel as original
from learning_2048_phase14.mechanics import LINES, PATTERNS, RADIX


@njit(cache=True)
def candidates(board):
    boards = np.zeros((4, 16), dtype=np.int8)
    gains = np.zeros(4, dtype=np.int64)
    legal = np.zeros(4, dtype=np.bool_)
    for action in range(4):
        for line in range(4):
            compact = np.zeros(4, dtype=np.int8)
            n = 0
            for j in range(4):
                v = board[LINES[action, line, j]]
                if v:
                    compact[n] = v
                    n += 1
            out = np.zeros(4, dtype=np.int8)
            i = k = 0
            while i < n:
                value = compact[i]
                if i + 1 < n and value == compact[i + 1]:
                    value += 1
                    gains[action] += 1 << int(value)
                    i += 1
                out[k] = value
                i += 1
                k += 1
            for j in range(4):
                index = LINES[action, line, j]
                boards[action, index] = out[j]
                if out[j] != board[index]:
                    legal[action] = True
    return boards, gains, legal


@njit(cache=True)
def addresses(board):
    result = np.zeros(len(PATTERNS), dtype=np.int64)
    for p in range(len(PATTERNS)):
        multiplier = 1
        for j in range(4):
            rank = int(board[PATTERNS[p, j]])
            result[p] += min(rank, RADIX - 1) * multiplier
            multiplier *= RADIX
    return result


@njit(cache=True)
def value(weights, board):
    indices = addresses(board)
    total = 0.0
    for p in range(len(PATTERNS)):
        total += weights[p, indices[p]]
    return total


@njit(cache=True)
def action_values(weights, board, boards, gains, legal, goal, paid2048, paid4096, bonus4096):
    q = np.full(4, -np.inf)
    for a in range(4):
        if legal[a]:
            after_max = int(np.max(boards[a]))
            extra = 4096 if not paid2048 and after_max >= 11 else 0
            extra += bonus4096 if not paid4096 and after_max >= 12 else 0
            reached = goal > 0 and after_max >= goal
            q[a] = gains[a] + extra + (0.0 if reached else value(weights, boards[a]))
            if not np.isfinite(q[a]) or abs(q[a]) > 1e8:
                raise FloatingPointError("Nonfinite or extreme predicted return")
    return q


@njit(cache=True)
def play(weights, chance, ties, goal, bonus4096, learning, alpha):
    board = np.zeros(16, dtype=np.int8)
    board = original.spawn(board, chance[0, 0], chance[0, 1])
    board = original.spawn(board, chance[1, 0], chance[1, 1])
    actions = np.empty(len(ties), dtype=np.int8)
    score = rewards2048 = rewards4096 = 0
    paid2048 = paid4096 = False
    first2048 = first4096 = first8192 = -1
    empty2048 = empty4096 = -1
    pos2048 = pos4096 = -1
    td_abs = 0.0
    for step in range(len(ties)):
        boards, gains, legal = candidates(board)
        q = action_values(weights, board, boards, gains, legal, goal, paid2048, paid4096, bonus4096)
        action = original.choose(q, legal, ties[step])
        actions[step] = action
        after = boards[action]
        maximum = int(np.max(after))
        if not paid2048 and maximum >= 11:
            rewards2048 += 4096
            paid2048 = True
            first2048 = step + 1
            empty2048 = int(np.sum(after == 0))
            pos2048 = int(np.argmax(after))
        if not paid4096 and maximum >= 12:
            rewards4096 += bonus4096
            paid4096 = True
            first4096 = step + 1
            empty4096 = int(np.sum(after == 0))
            pos4096 = int(np.argmax(after))
        if first8192 < 0 and maximum >= 13:
            first8192 = step + 1
        score += gains[action]
        board = original.spawn(after, chance[step + 2, 0], chance[step + 2, 1])
        nb, ng, nl = candidates(board)
        reached_goal = goal > 0 and maximum >= goal
        game_over = not nl.any()
        terminated = reached_goal or game_over
        truncated = step + 1 == len(ties) and not terminated
        if learning:
            target = (
                0.0
                if terminated
                else np.max(
                    action_values(weights, board, nb, ng, nl, goal, paid2048, paid4096, bonus4096)
                )
            )
            delta = target - value(weights, after)
            if not np.isfinite(delta) or abs(delta) > 1e8:
                raise FloatingPointError("Nonfinite or extreme TD error")
            indices = addresses(after)
            for p in range(len(PATTERNS)):
                updated = weights[p, indices[p]] + alpha * delta / len(PATTERNS)
                if not np.isfinite(updated) or abs(updated) > 1e7:
                    raise FloatingPointError("Nonfinite or extreme weight")
                weights[p, indices[p]] = updated
            td_abs += abs(delta)
        if terminated or truncated:
            return (
                score,
                int(np.max(board)),
                step + 1,
                reached_goal,
                game_over,
                truncated,
                rewards2048,
                rewards4096,
                first2048,
                first4096,
                first8192,
                empty2048,
                empty4096,
                pos2048,
                pos4096,
                td_abs,
                actions[: step + 1],
            )
    raise RuntimeError("Unreachable")
