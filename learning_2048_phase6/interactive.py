"""Interactive use of the continuation kernel with the existing immutable policies."""

import numpy as np

from learning_2048_phase6 import kernel
from learning_2048_phase14 import kernel as original

NAMES = ("上", "右", "下", "左")


def ranks(board):
    if len(board) != 16:
        raise ValueError("Expected sixteen tiles")
    result = []
    for raw in board:
        value = int(raw)
        if value < 0 or (value and value & (value - 1)):
            raise ValueError("Invalid tile")
        rank = value.bit_length() - 1 if value else 0
        if rank > 30:
            raise ValueError("Unsupported tile rank")
        result.append(rank)
    return np.asarray(result, dtype=np.int8)


def decision(policy, board, tie, goal, paid2048):
    current = ranks(board)
    boards, gains, legal = kernel.candidates(current)
    target_rank = 0 if goal == 0 else goal.bit_length() - 1
    q = kernel.action_values(
        policy.weights,
        current,
        boards,
        gains,
        legal,
        target_rank,
        paid2048,
        int(max(current)) >= 12,
        0,
    )
    if policy.inference_bonus == 0 and not paid2048:
        for a in range(4):
            if legal[a] and max(boards[a]) >= 11:
                q[a] -= 4096
    action = int(original.choose(q, legal, tie))
    choices = []
    for i in range(4):
        if not legal[i]:
            choices.append({"direction": NAMES[i], "legal": False})
            continue
        after_max = int(max(boards[i]))
        goal_reached = bool(target_rank and after_max >= target_rank)
        estimate = 0.0 if goal_reached else float(kernel.value(policy.weights, boards[i]))
        bonus = policy.inference_bonus if not paid2048 and after_max >= 11 else 0
        gain = int(gains[i])
        total = float(q[i])
        if not np.isclose(total, gain + estimate + bonus, rtol=0, atol=1e-7):
            raise RuntimeError("Inconsistent Q value components")
        choices.append(
            {
                "direction": NAMES[i],
                "legal": True,
                "merge": gain,
                "value": estimate,
                "bonus": bonus,
                "total": total,
            }
        )
    return {"action": action, "direction": NAMES[action], "choices": choices}
