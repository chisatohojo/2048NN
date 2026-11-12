"""Exact expectimax: depth counts player moves; chance follows every expanded move."""

import numpy as np
from numba import njit

from learning_2048_phase6.kernel import candidates
from learning_2048_phase14.kernel import choose, spawn
from learning_2048_phase61.kernel import action_values


@njit(cache=True)
def _max_one(weights, board, goal, paid):
    boards, gains, legal = candidates(board)
    if not np.any(legal):
        return 0.0
    return np.max(action_values(weights, board, boards, gains, legal, goal, paid, False, 0))


@njit(cache=True)
def _chance_one(weights, after, goal, paid):
    empty = np.flatnonzero(after == 0)
    if len(empty) == 0:
        return _max_one(weights, after, goal, paid), 1
    expected = 0.0
    count = 0
    for pos in empty:
        for rank, probability in ((1, 0.9), (2, 0.1)):
            board = after.copy()
            board[pos] = rank
            expected += probability / len(empty) * _max_one(weights, board, goal, paid)
            count += 1
    return expected, count


@njit(cache=True)
def _max_two(weights, board, goal, paid):
    boards, gains, legal = candidates(board)
    if not np.any(legal):
        return 0.0, 1
    best = -np.inf
    nodes = 1
    for a in range(4):
        if legal[a]:
            after = boards[a]
            maximum = int(np.max(after))
            reward = gains[a] + (4096 if not paid and maximum >= 11 else 0)
            if goal > 0 and maximum >= goal:
                q = reward
            else:
                future, n = _chance_one(weights, after, goal, paid or maximum >= 11)
                q = reward + future
                nodes += n
            best = max(best, q)
    return best, nodes


@njit(cache=True, nogil=True)
def action_values_depth(weights, board, goal, paid, depth):
    boards, gains, legal = candidates(board)
    if depth == 1:
        return action_values(weights, board, boards, gains, legal, goal, paid, False, 0), legal, 1
    result = np.full(4, -np.inf)
    nodes = 1
    for a in range(4):
        if not legal[a]:
            continue
        after = boards[a]
        maximum = int(np.max(after))
        reward = gains[a] + (4096 if not paid and maximum >= 11 else 0)
        if goal > 0 and maximum >= goal:
            result[a] = reward
            continue
        next_paid = paid or maximum >= 11
        if depth == 2:
            future, n = _chance_one(weights, after, goal, next_paid)
            result[a] = reward + future
            nodes += n
        else:
            empty = np.flatnonzero(after == 0)
            expected = 0.0
            for pos in empty:
                for rank, probability in ((1, 0.9), (2, 0.1)):
                    next_board = after.copy()
                    next_board[pos] = rank
                    future, n = _max_two(weights, next_board, goal, next_paid)
                    expected += probability / len(empty) * future
                    nodes += n
            if len(empty) == 0:
                expected, n = _max_two(weights, after, goal, next_paid)
                nodes += n
            result[a] = reward + expected
    return result, legal, nodes


def decide(weights, board, *, depth=1, goal=None, paid2048=False, tie=0.0):
    """Return legal action, action values and node count; inputs are never mutated."""
    if depth not in (1, 2, 3) or goal not in (None, 2048, 4096, 8192):
        raise ValueError("Unsupported depth or goal")
    if (
        weights.shape != (17, 16**4)
        or weights.dtype != np.float32
        or not np.isfinite(weights).all()
    ):
        raise ValueError("Invalid weights")
    b = np.asarray(board)
    if (
        b.shape != (16,)
        or not np.issubdtype(b.dtype, np.integer)
        or np.any(b < 0)
        or np.any(b > 30)
    ):
        raise ValueError("Invalid rank board")
    if not 0 <= tie < 1:
        raise ValueError("Invalid tie draw")
    if goal is not None and int(np.max(b)) >= goal.bit_length() - 1:
        raise ValueError("Goal already reached")
    q, legal, nodes = action_values_depth(
        weights,
        b.astype(np.int8),
        0 if goal is None else goal.bit_length() - 1,
        bool(paid2048),
        depth,
    )
    if not np.any(legal):
        return None, q, nodes
    if not np.all(np.isfinite(q[legal])) or np.max(np.abs(q[legal])) > 1e8:
        raise FloatingPointError("Nonfinite or extreme value")
    return int(choose(q, legal, tie)), q, int(nodes)


@njit(cache=True)
def play(weights, chance, ties, goal, depth):
    """Run without learning using pre-generated independent game and tie randomness."""
    board = np.zeros(16, np.int8)
    board = spawn(board, chance[0, 0], chance[0, 1])
    board = spawn(board, chance[1, 0], chance[1, 1])
    score = 0
    paid = False
    first2048 = first4096 = first8192 = -1
    total_nodes = 0
    actions = np.empty(len(ties), np.int8)
    for step in range(len(ties)):
        q, legal, nodes = action_values_depth(weights, board, goal, paid, depth)
        if not np.any(legal):
            raise ValueError("Unexpected terminal starting board")
        for a in range(4):
            if legal[a] and (not np.isfinite(q[a]) or abs(q[a]) > 1e8):
                raise FloatingPointError("Nonfinite or extreme action value")
        action = choose(q, legal, ties[step])
        actions[step] = action
        boards, gains, _ = candidates(board)
        after = boards[action]
        maximum = int(np.max(after))
        if maximum >= 11 and not paid:
            paid = True
            first2048 = step + 1
        if maximum >= 12 and first4096 < 0:
            first4096 = step + 1
        if maximum >= 13 and first8192 < 0:
            first8192 = step + 1
        score += gains[action]
        total_nodes += nodes
        board = spawn(after, chance[step + 2, 0], chance[step + 2, 1])
        _, _, next_legal = candidates(board)
        reached = goal > 0 and maximum >= goal
        over = not np.any(next_legal)
        truncated = step + 1 == len(ties) and not reached and not over
        if reached or over or truncated:
            return (
                score,
                int(np.max(board)),
                step + 1,
                reached,
                over,
                truncated,
                first2048,
                first4096,
                first8192,
                total_nodes,
                actions[: step + 1],
            )
    raise RuntimeError("Unreachable")
