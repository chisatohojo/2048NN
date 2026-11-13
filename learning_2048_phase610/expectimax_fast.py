"""Two-ply Expectimax with one mutable chance-board scratch per action."""

import numpy as np
from numba import njit

from learning_2048_phase6.kernel import candidates
from learning_2048_phase14.kernel import choose, spawn
from learning_2048_phase14.mechanics import PATTERNS


@njit(cache=True)
def value_no_indices(weights, board):
    total = 0.0
    for p in range(len(PATTERNS)):
        index = 0
        multiplier = 1
        for j in range(4):
            rank = int(board[PATTERNS[p, j]])
            index += min(rank, 15) * multiplier
            multiplier *= 16
        total += weights[p, index]
    return total


@njit(cache=True)
def max_one_no_indices(weights, board, goal, paid):
    boards, gains, legal = candidates(board)
    if not np.any(legal):
        return 0.0
    best = -np.inf
    for a in range(4):
        if legal[a]:
            maximum = int(np.max(boards[a]))
            extra = 4096 if not paid and maximum >= 11 else 0
            reached = goal > 0 and maximum >= goal
            q = gains[a] + extra + (0.0 if reached else value_no_indices(weights, boards[a]))
            if not np.isfinite(q) or abs(q) > 1e8:
                raise FloatingPointError("Nonfinite or extreme predicted return")
            best = max(best, q)
    return best


@njit(cache=True)
def chance_one(weights, after, goal, paid):
    empty = np.flatnonzero(after == 0)
    if len(empty) == 0:
        return max_one_no_indices(weights, after, goal, paid), 1
    expected = 0.0
    count = 0
    board = after.copy()
    for pos in empty:
        for rank, probability in ((1, 0.9), (2, 0.1)):
            board[pos] = rank
            expected += probability / len(empty) * max_one_no_indices(weights, board, goal, paid)
            count += 1
        board[pos] = 0
    return expected, count


@njit(cache=True, nogil=True)
def action_values2(weights, board, goal, paid):
    boards, gains, legal = candidates(board)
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
        future, n = chance_one(weights, after, goal, paid or maximum >= 11)
        result[a] = reward + future
        nodes += n
    return result, legal, nodes


@njit(cache=True)
def chance_budgeted(weights, after, goal, paid, used, budget):
    empty = np.flatnonzero(after == 0)
    if len(empty) == 0:
        if used >= budget:
            return 0.0, used, False
        return max_one_no_indices(weights, after, goal, paid), used + 1, True
    expected = 0.0
    board = after.copy()
    for pos in empty:
        for rank, probability in ((1, 0.9), (2, 0.1)):
            if used >= budget:
                return 0.0, used, False
            board[pos] = rank
            expected += probability / len(empty) * max_one_no_indices(weights, board, goal, paid)
            used += 1
        board[pos] = 0
    return expected, used, True


@njit(cache=True)
def max_two_budgeted(weights, board, goal, paid, used, budget):
    if used >= budget:
        return 0.0, used, False
    used += 1
    boards, gains, legal = candidates(board)
    if not np.any(legal):
        return 0.0, used, True
    best = -np.inf
    for a in range(4):
        if legal[a]:
            after = boards[a]
            maximum = int(np.max(after))
            reward = gains[a] + (4096 if not paid and maximum >= 11 else 0)
            if goal > 0 and maximum >= goal:
                q = reward
            else:
                future, used, complete = chance_budgeted(
                    weights, after, goal, paid or maximum >= 11, used, budget
                )
                if not complete:
                    return 0.0, used, False
                q = reward + future
            best = max(best, q)
    return best, used, True


@njit(cache=True)
def action_values3_budgeted(weights, board, goal, paid, used, budget):
    if used >= budget:
        return np.full(4, -np.inf), used, False
    used += 1
    boards, gains, legal = candidates(board)
    result = np.full(4, -np.inf)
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
        empty = np.flatnonzero(after == 0)
        expected = 0.0
        scratch = after.copy()
        for pos in empty:
            for rank, probability in ((1, 0.9), (2, 0.1)):
                scratch[pos] = rank
                future, used, complete = max_two_budgeted(
                    weights, scratch, goal, next_paid, used, budget
                )
                if not complete:
                    return result, used, False
                expected += probability / len(empty) * future
            scratch[pos] = 0
        if len(empty) == 0:
            expected, used, complete = max_two_budgeted(
                weights, after, goal, next_paid, used, budget
            )
            if not complete:
                return result, used, False
        result[a] = reward + expected
    return result, used, True


@njit(cache=True)
def selective_values(weights, board, goal, paid, threshold, budget):
    if budget < 129:
        raise ValueError("Budget must cover the worst-case complete two-ply tree")
    q2, legal, nodes = action_values2(weights, board, goal, paid)
    choices = q2[legal]
    if len(choices) < 2:
        return q2, legal, nodes, False, False
    sorted_q = np.sort(choices)
    if sorted_q[-1] - sorted_q[-2] > threshold:
        return q2, legal, nodes, False, False
    q3, used, complete = action_values3_budgeted(weights, board, goal, paid, nodes, budget)
    if not complete or used >= budget:
        return q2, legal, used, True, True
    return q3, legal, used, True, False


@njit(cache=True)
def play2(weights, chance, ties, goal):
    board = np.zeros(16, np.int8)
    board = spawn(board, chance[0, 0], chance[0, 1])
    board = spawn(board, chance[1, 0], chance[1, 1])
    score, paid = 0, False
    actions = np.empty(len(ties), np.int8)
    total_nodes = 0
    for step in range(len(ties)):
        q, legal, nodes = action_values2(weights, board, goal, paid)
        if not np.any(legal):
            raise ValueError("Unexpected terminal starting board")
        action = choose(q, legal, ties[step])
        actions[step] = action
        after, gains, _ = candidates(board)
        maximum = int(np.max(after[action]))
        score += gains[action]
        paid = paid or maximum >= 11
        total_nodes += nodes
        board = spawn(after[action], chance[step + 2, 0], chance[step + 2, 1])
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
                total_nodes,
                actions[: step + 1],
            )
    raise RuntimeError("Unreachable")


@njit(cache=True)
def play_selective(weights, chance, ties, goal, threshold, budget):
    board = np.zeros(16, np.int8)
    board = spawn(board, chance[0, 0], chance[0, 1])
    board = spawn(board, chance[1, 0], chance[1, 1])
    score, paid = 0, False
    actions = np.empty(len(ties), np.int8)
    total_nodes, max_nodes, triggers, aborted = 0, 0, 0, 0
    for step in range(len(ties)):
        q, legal, nodes, triggered, fallback = selective_values(
            weights, board, goal, paid, threshold, budget
        )
        if not np.any(legal) or nodes > budget:
            raise ValueError("Invalid selective search state or node budget")
        action = choose(q, legal, ties[step])
        actions[step] = action
        after, gains, _ = candidates(board)
        maximum = int(np.max(after[action]))
        score += gains[action]
        paid = paid or maximum >= 11
        total_nodes += nodes
        max_nodes = max(max_nodes, nodes)
        triggers += int(triggered)
        aborted += int(fallback)
        board = spawn(after[action], chance[step + 2, 0], chance[step + 2, 1])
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
                total_nodes,
                max_nodes,
                triggers,
                aborted,
                actions[: step + 1],
            )
    raise RuntimeError("Unreachable")
