"""Independent, allocation-heavy reference for the fixed leaf-only correction."""

import numpy as np
from numba import njit

from learning_2048_phase6.kernel import candidates
from learning_2048_phase610.expectimax_fast import value_no_indices


@njit(cache=True)
def reference_values(weights, board, paid, condition_b):
    roots, rewards, mask = candidates(board)
    answer = np.full(4, -np.inf)
    nodes = 1
    active = condition_b and np.max(board) >= 12
    for action in range(4):
        if not mask[action]:
            continue
        observed_paid = paid or np.max(roots[action]) >= 11
        positions = np.flatnonzero(roots[action] == 0)
        expected = 0.0
        outcomes = max(1, 2 * len(positions))
        for outcome in range(outcomes):
            chance_board = roots[action].copy()
            probability = 1.0
            if len(positions):
                position = positions[outcome // 2]
                rank = 1 + outcome % 2
                chance_board[position] = rank
                probability = (0.9 if rank == 1 else 0.1) / len(positions)
            nodes += 1
            leaves, gains, legal = candidates(chance_board)
            best = -np.inf
            for second in range(4):
                if legal[second]:
                    # Compute the count explicitly rather than calling the production helper.
                    spaces = 0
                    for cell in leaves[second]:
                        if cell == 0:
                            spaces += 1
                    terminal = False
                    if spaces == 0:
                        _, _, leaf_legal = candidates(leaves[second])
                        terminal = not np.any(leaf_legal)
                    continuation = 0.0 if terminal else value_no_indices(weights, leaves[second])
                    if active and not terminal:
                        continuation += 100 * (4 if spaces >= 4 else spaces)
                    reward = gains[second]
                    if not observed_paid and np.max(leaves[second]) >= 11:
                        reward += 4096
                    best = max(best, reward + continuation)
            if not np.any(legal):
                best = 0.0
            expected += probability * best
        answer[action] = (
            rewards[action] + (4096 if not paid and np.max(roots[action]) >= 11 else 0) + expected
        )
    return answer, mask, nodes
