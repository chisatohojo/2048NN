"""Inference-only teacher traces and legal-masked compact student gameplay."""

import numpy as np
from numba import njit

from learning_2048_phase6.kernel import candidates
from learning_2048_phase14.kernel import choose, spawn
from learning_2048_phase64.expectimax import action_values_depth


@njit(cache=True)
def student_values(board, paid, legal, w1, b1, w2, b2, w3, b3):
    x = np.empty(21, np.float32)
    for i in range(16):
        x[i] = min(int(board[i]), 15) / 15.0
    x[16] = 1.0 if paid else 0.0
    for i in range(4):
        x[17 + i] = 1.0 if legal[i] else 0.0
    a = np.zeros(64, np.float32)
    for j in range(64):
        s = b1[j]
        for k in range(21):
            s += x[k] * w1[j, k]
        a[j] = max(0.0, s)
    b = np.zeros(32, np.float32)
    for j in range(32):
        s = b2[j]
        for k in range(64):
            s += a[k] * w2[j, k]
        b[j] = max(0.0, s)
    q = np.full(4, -np.inf)
    for j in range(4):
        if legal[j]:
            s = b3[j]
            for k in range(32):
                s += b[k] * w3[j, k]
            q[j] = s
    return q


@njit(cache=True)
def collect_teacher(weights, chance, ties):
    cap = len(ties)
    boards_out = np.empty((cap, 16), np.int8)
    after_out = np.empty((cap, 4, 16), np.int8)
    masks = np.empty((cap, 4), np.bool_)
    gains_out = np.empty((cap, 4), np.int32)
    bonus_out = np.empty((cap, 4), np.int32)
    q_out = np.zeros((cap, 4), np.float64)
    paid_out = np.zeros(cap, np.bool_)
    actions = np.empty(cap, np.int8)
    state = np.zeros(16, np.int8)
    state = spawn(state, chance[0, 0], chance[0, 1])
    state = spawn(state, chance[1, 0], chance[1, 1])
    score = 0
    paid = False
    first2048 = first4096 = first8192 = -1
    empty8192 = -1
    nodes_total = 0
    for step in range(cap):
        after, gains, legal = candidates(state)
        q, same, nodes = action_values_depth(weights, state, 0, paid, 2)
        if not np.any(legal) or not np.all(same == legal):
            raise ValueError("Invalid teacher legal mask")
        for a in range(4):
            if legal[a] and (not np.isfinite(q[a]) or abs(q[a]) > 1e8):
                raise FloatingPointError("Invalid teacher value")
        action = choose(q, legal, ties[step])
        boards_out[step] = state
        after_out[step] = after
        masks[step] = legal
        gains_out[step] = gains
        paid_out[step] = paid
        actions[step] = action
        for a in range(4):
            bonus_out[step, a] = 4096 if legal[a] and not paid and np.max(after[a]) >= 11 else 0
            if legal[a]:
                q_out[step, a] = q[a]
        actual = after[action]
        maximum = int(np.max(actual))
        if maximum >= 11 and not paid:
            paid = True
            first2048 = step + 1
        if maximum >= 12 and first4096 < 0:
            first4096 = step + 1
        if maximum >= 13 and first8192 < 0:
            first8192 = step + 1
        score += gains[action]
        nodes_total += nodes
        state = spawn(actual, chance[step + 2, 0], chance[step + 2, 1])
        if first8192 == step + 1:
            empty8192 = int(np.sum(state == 0))
        _, _, nextlegal = candidates(state)
        over = not np.any(nextlegal)
        truncated = step + 1 == cap and not over
        if over or truncated:
            return (
                boards_out[: step + 1],
                after_out[: step + 1],
                masks[: step + 1],
                gains_out[: step + 1],
                bonus_out[: step + 1],
                q_out[: step + 1],
                paid_out[: step + 1],
                actions[: step + 1],
                score,
                int(np.max(state)),
                step + 1,
                over,
                truncated,
                first2048,
                first4096,
                first8192,
                empty8192,
                nodes_total,
            )
    raise RuntimeError("Unreachable")


@njit(cache=True)
def student_game(teacher, params, chance, ties, check_teacher):
    state = np.zeros(16, np.int8)
    state = spawn(state, chance[0, 0], chance[0, 1])
    state = spawn(state, chance[1, 0], chance[1, 1])
    score = 0
    paid = False
    first2048 = first4096 = first8192 = -1
    agrees = 0
    actions = np.empty(len(ties), np.int8)
    for step in range(len(ties)):
        after, gains, legal = candidates(state)
        if not np.any(legal):
            raise ValueError("Invalid terminal state")
        q = student_values(state, paid, legal, *params)
        if not np.all(np.isfinite(q[legal])):
            raise FloatingPointError("Invalid student logits")
        action = choose(q, legal, ties[step])
        actions[step] = action
        if not legal[action]:
            raise ValueError("Illegal student action")
        if check_teacher:
            teacher_q, teacher_legal, _ = action_values_depth(teacher, state, 0, paid, 2)
            if not np.all(teacher_legal == legal):
                raise ValueError("Teacher mask differs")
            agrees += int(choose(teacher_q, legal, ties[step]) == action)
        actual = after[action]
        maximum = int(np.max(actual))
        if maximum >= 11 and not paid:
            paid = True
            first2048 = step + 1
        if maximum >= 12 and first4096 < 0:
            first4096 = step + 1
        if maximum >= 13 and first8192 < 0:
            first8192 = step + 1
        score += gains[action]
        state = spawn(actual, chance[step + 2, 0], chance[step + 2, 1])
        _, _, nextlegal = candidates(state)
        over = not np.any(nextlegal)
        truncated = step + 1 == len(ties) and not over
        if over or truncated:
            return (
                score,
                int(np.max(state)),
                step + 1,
                over,
                truncated,
                first2048,
                first4096,
                first8192,
                agrees,
                actions[: step + 1],
            )
    raise RuntimeError("Unreachable")
