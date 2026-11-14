"""Afterstate SARSA target and update using frozen two-ply action selection."""

import numpy as np
from numba import njit

from learning_2048_phase6.kernel import candidates
from learning_2048_phase14.kernel import choose, spawn
from learning_2048_phase14.mechanics import PATTERNS
from learning_2048_phase61.kernel import action_values, addresses, value
from learning_2048_phase610.expectimax_fast import action_values2


@njit(cache=True)
def selected_target(weights, board, paid2048, uniform):
    """Select once with two-ply; return its one-step afterstate TD target."""
    boards, gains, legal = candidates(board)
    if not np.any(legal):
        return -1, -1, 0.0, 0.0
    q2, legal2, _ = action_values2(weights, board, 0, paid2048)
    if not np.array_equal(legal, legal2):
        raise ValueError("Legal action mismatch")
    action = choose(q2, legal, uniform)
    q1 = action_values(weights, board, boards, gains, legal, 0, paid2048, False, 0)
    greedy = choose(q1, legal, uniform)
    # The selected one-ply value is reward + V(next afterstate), not q2[action].
    return action, greedy, q1[action], np.max(q1)


@njit(cache=True)
def apply_td(weights, after, target, alpha):
    """Same effective alpha and 17 active V2 tuple weights as existing TD(0)."""
    delta = target - value(weights, after)
    if not np.isfinite(delta) or abs(delta) > 1e8:
        raise FloatingPointError("Nonfinite or extreme TD error")
    indices = addresses(after)
    for p in range(len(PATTERNS)):
        updated = weights[p, indices[p]] + alpha * delta / len(PATTERNS)
        if not np.isfinite(updated) or abs(updated) > 1e7:
            raise FloatingPointError("Nonfinite or extreme weight")
        weights[p, indices[p]] = updated
    return delta, indices


@njit(cache=True)
def learn_segment(weights, board, paid2048, pending_action, chance, ties, start, count, alpha):
    """Execute a segment; preserve the pre-update selected action across checkpoints.

    Each spawn uses chance[step] and tie stream ties[step]. At a segment boundary
    the returned action was already selected before the last update. An external
    time limit bootstraps but does not execute the hypothetical next action.
    """
    board = board.copy()
    actions = np.empty(count, dtype=np.int8)
    errors = np.empty(count, dtype=np.float64)
    features = np.zeros(3, dtype=np.int64)
    rewards = 0
    merge_score = 0
    bonus_sum = 0
    terminal = False
    action = pending_action
    for j in range(count):
        step = start+j
        if action < 0:
            action, _, _, _ = selected_target(weights, board, paid2048, ties[step])
        boards, gains, legal = candidates(board)
        if action < 0 or not legal[action]:
            raise ValueError("Pending action is not legal")
        actions[j] = action
        after = boards[action]
        maximum = int(np.max(after))
        bonus = 4096 if not paid2048 and maximum >= 11 else 0
        rewards += gains[action]+bonus
        merge_score += gains[action]
        bonus_sum += bonus
        paid2048 = paid2048 or maximum >= 11
        board = spawn(after, chance[step, 0], chance[step, 1])
        _, _, next_legal = candidates(board)
        terminal = not np.any(next_legal)
        if terminal:
            next_action, target = -1, 0.0
        else:
            next_action, _, target, _ = selected_target(weights, board, paid2048, ties[step+1])
        errors[j], _ = apply_td(weights, after, target, alpha)
        for p in range(len(PATTERNS)):
            maximum_feature = 0
            for k in range(4):
                maximum_feature = max(maximum_feature, int(after[PATTERNS[p, k]]))
            for k in range(3):
                features[k] += int(maximum_feature >= 12+k)
        action = next_action
        if terminal:
            return (board, paid2048, action, actions[:j+1], errors[:j+1], features,
                    rewards, merge_score, bonus_sum, True)
    return (board, paid2048, action, actions, errors, features,
            rewards, merge_score, bonus_sum, False)
