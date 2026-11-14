"""Frozen-search segment for common 4096 prefix and paired continuations."""

import numpy as np
from numba import njit

from learning_2048_phase6.kernel import candidates
from learning_2048_phase14.kernel import choose, spawn
from learning_2048_phase610.expectimax_fast import action_values2, selective_values


@njit(cache=True)
def advance614(weights, board, score, paid, start, chance, ties, count,
               selective, stop_at_4096, threshold, budget):
    board = board.copy()
    actions = np.empty(count, np.int8)
    ranks = np.empty(count, np.int8)
    empty = np.empty(count, np.int8)
    nodes_total, triggers, fallbacks = 0, 0, 0
    over, reached = False, False
    for j in range(count):
        step = start + j
        if selective:
            q, legal, nodes, trigger, fallback = selective_values(
                weights, board, 0, paid, threshold, budget
            )
            triggers += int(trigger)
            fallbacks += int(fallback)
        else:
            q, legal, nodes = action_values2(weights, board, 0, paid)
        if not np.any(legal) or nodes > budget:
            raise ValueError("Invalid search state")
        action = choose(q, legal, ties[step])
        actions[j] = action
        boards, gains, _ = candidates(board)
        score += gains[action]
        maximum = int(np.max(boards[action]))
        paid = paid or maximum >= 11
        nodes_total += nodes
        board = spawn(boards[action], chance[step + 2, 0], chance[step + 2, 1])
        ranks[j] = np.max(board)
        empty[j] = np.sum(board == 0)
        _, _, next_legal = candidates(board)
        over = not np.any(next_legal)
        reached = stop_at_4096 and maximum >= 12
        if over or reached:
            return (board, score, paid, actions[:j + 1], ranks[:j + 1], empty[:j + 1],
                    nodes_total, triggers, fallbacks, over, reached)
    return (board, score, paid, actions, ranks, empty, nodes_total,
            triggers, fallbacks, over, reached)
