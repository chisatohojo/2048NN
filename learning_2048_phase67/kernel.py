"""Teacher-labelled legal trajectories, with separate student behavior."""

import numpy as np
from numba import njit

from learning_2048_phase6.kernel import candidates
from learning_2048_phase14.kernel import choose, spawn
from learning_2048_phase64.expectimax import action_values_depth
from learning_2048_phase66.kernel import student_values


@njit(cache=True)
def trace_game(teacher, params, mode, chance, ties):
    cap = len(ties)
    boards = np.empty((cap, 16), np.int8)
    paid_all = np.empty(cap, np.bool_)
    masks = np.empty((cap, 4), np.bool_)
    teacher_q = np.zeros((cap, 4), np.float64)
    teacher_actions = np.empty(cap, np.int8)
    chosen = np.empty(cap, np.int8)
    score = 0
    paid = False
    first2048 = first4096 = first8192 = -1
    nodes = 0
    board = np.zeros(16, np.int8)
    board = spawn(board, chance[0, 0], chance[0, 1])
    board = spawn(board, chance[1, 0], chance[1, 1])
    for step in range(cap):
        after, gains, legal = candidates(board)
        tq, tl, n = action_values_depth(teacher, board, 0, paid, 2)
        nodes += n
        if not np.any(legal) or not np.all(legal == tl):
            raise ValueError("Invalid legal mask")
        for a in range(4):
            if legal[a] and (not np.isfinite(tq[a]) or abs(tq[a]) > 1e8):
                raise FloatingPointError("Invalid teacher value")
        teacher_action = choose(tq, legal, ties[step])
        if mode == 1:
            action = teacher_action
        elif mode == 0:
            one, _, _ = action_values_depth(teacher, board, 0, paid, 1)
            action = choose(one, legal, ties[step])
        else:
            student = student_values(board, paid, legal, *params)
            if not np.all(np.isfinite(student[legal])):
                raise FloatingPointError("Invalid student value")
            action = choose(student, legal, ties[step])
        if not legal[action]:
            raise ValueError("Illegal action")
        boards[step] = board
        paid_all[step] = paid
        masks[step] = legal
        teacher_actions[step] = teacher_action
        chosen[step] = action
        for a in range(4):
            if legal[a]:
                teacher_q[step, a] = tq[a]
        maximum = int(np.max(after[action]))
        score += gains[action]
        if maximum >= 11 and not paid:
            paid = True
            first2048 = step + 1
        if maximum >= 12 and first4096 < 0:
            first4096 = step + 1
        if maximum >= 13 and first8192 < 0:
            first8192 = step + 1
        board = spawn(after[action], chance[step + 2, 0], chance[step + 2, 1])
        _, _, nxt = candidates(board)
        over = not np.any(nxt)
        truncated = step + 1 == cap and not over
        if over or truncated:
            return (
                boards[: step + 1],
                paid_all[: step + 1],
                masks[: step + 1],
                teacher_q[: step + 1],
                teacher_actions[: step + 1],
                chosen[: step + 1],
                score,
                int(np.max(board)),
                step + 1,
                over,
                truncated,
                first2048,
                first4096,
                first8192,
                nodes,
            )
    raise RuntimeError("Unreachable")


@njit(cache=True)
def label_saved(boards, paid, masks, teacher_q, teacher_actions, ties, params):
    n = len(boards)
    actions = np.empty(n, np.int8)
    for j in range(n):
        q = student_values(boards[j], paid[j], masks[j], *params)
        actions[j] = choose(q, masks[j], ties[j])
    return actions
