"""Single-threaded kernels; no JIT RNG, fastmath, symmetry, or hand-written strategy."""

import numpy as np
from numba import njit

from learning_2048_phase14.mechanics import LINES, PATTERNS, RADIX


@njit(cache=True)
def candidates(board, packed, rewards):
    boards = np.empty((4, 16), dtype=np.int8)
    scores = np.zeros(4, dtype=np.int64)
    legal = np.zeros(4, dtype=np.bool_)
    for action in range(4):
        for line in range(4):
            key = 0
            for j in range(4):
                key |= int(board[LINES[action, line, j]]) << (4 * j)
            encoded = packed[key]
            if encoded < 0:
                raise ValueError("Line outside lookup domain")
            scores[action] += rewards[key]
            for j in range(4):
                i = LINES[action, line, j]
                boards[action, i] = (encoded >> (4 * j)) & 15
                if boards[action, i] != board[i]:
                    legal[action] = True
    return boards, scores, legal


@njit(cache=True)
def spawn(board, value_uniform, position_uniform):
    """Exact original x-major enumeration and value-before-position ordering."""
    empty = np.empty(16, dtype=np.int64)
    n = 0
    for c in range(4):
        for r in range(4):
            i = 4 * r + c
            if board[i] == 0:
                empty[n] = i
                n += 1
    result = board.copy()
    if n:
        result[empty[int(position_uniform * n)]] = 1 if value_uniform < 0.9 else 2
    return result


@njit(cache=True)
def addresses(board):
    result = np.zeros(len(PATTERNS), dtype=np.int64)
    for p in range(len(PATTERNS)):
        multiplier = 1
        for j in range(4):
            rank = board[PATTERNS[p, j]]
            if rank < 0 or rank >= RADIX:
                raise ValueError("Tile rank outside N-tuple domain")
            result[p] += int(rank) * multiplier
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
def action_values(weights, boards, scores, legal):
    result = np.full(4, -np.inf)
    for a in range(4):
        if legal[a]:
            won = np.max(boards[a]) >= 11
            result[a] = scores[a] + (0.0 if won else value(weights, boards[a]))
    return result


@njit(cache=True)
def choose(q, legal, uniform, random_policy=False):
    options = np.empty(4, dtype=np.int64)
    n = 0
    maximum = np.max(q)
    for a in range(4):
        if legal[a] and (random_policy or q[a] == maximum):
            options[n] = a
            n += 1
    if n == 0:
        raise ValueError("No legal action")
    return options[int(uniform * n)]


@njit(cache=True)
def td_target(next_q, terminated, truncated=False):
    # Time limits are external to the task and do not zero the bootstrap.
    return 0.0 if terminated else np.max(next_q)


@njit(cache=True)
def update(weights, board, target, alpha):
    delta = target - value(weights, board)
    if not np.isfinite(delta):
        raise FloatingPointError("Nonfinite TD error")
    indices = addresses(board)
    for p in range(len(PATTERNS)):
        weights[p, indices[p]] += alpha * delta / len(PATTERNS)
    return delta


@njit(cache=True)
def play(weights, packed, rewards, chance, policy, alpha, learning, random_policy=False):
    """One game. Caller supplies PCG64 streams; return every action for parity audits."""
    board = np.zeros(16, dtype=np.int8)
    board = spawn(board, chance[0, 0], chance[0, 1])
    board = spawn(board, chance[1, 0], chance[1, 1])
    actions = np.empty(len(policy), dtype=np.int8)
    score = 0
    td_abs = 0.0
    terminated = False
    won = False
    for step in range(len(policy)):
        boards, gains, legal = candidates(board, packed, rewards)
        q = action_values(weights, boards, gains, legal)
        action = choose(q, legal, policy[step], random_policy)
        actions[step] = action
        after = boards[action]
        board = spawn(after, chance[step + 2, 0], chance[step + 2, 1])
        score += gains[action]
        won = np.max(after) >= 11
        nb, nr, nl = candidates(board, packed, rewards)
        terminated = won or not nl.any()
        truncated = step + 1 == len(policy) and not terminated
        if learning:
            next_q = action_values(weights, nb, nr, nl)
            target = td_target(next_q, terminated, truncated)
            td_abs += abs(update(weights, after, target, alpha))
        if terminated or truncated:
            return score, int(np.max(board)), step + 1, terminated, won, td_abs, actions[: step + 1]
    raise RuntimeError("Unreachable")
