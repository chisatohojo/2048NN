"""Fixed board diagnostics; executes only supplied recorded actions."""

import numpy as np
from numba import njit

from learning_2048_phase6.kernel import candidates
from learning_2048_phase14.kernel import spawn
from learning_2048_phase610.expectimax_fast import action_values2

NAMES = (
    "empty",
    "empty_rate",
    "legal",
    "forced",
    "crowded",
    "adjacent_equal",
    "merge_max",
    "gain_max",
    "high_equal_pairs",
    "high_clear_pairs",
    "high_blocked_fraction",
    "high_equal_distance",
    "high_spread",
    "max_corner",
    "max_corner_distance",
    "max_neighbor_rank",
    "max_neighbor_empty_rate",
    "monotonicity",
    "smoothness",
    "q_gap",
    "q_tie",
    "q_small",
    "selected_action",
    "selected_delta_before_spawn",
    "selected_delta_after_spawn",
)
INDEX = {name: i for i, name in enumerate(NAMES)}


@njit(cache=True)
def structural(board):
    f = np.full(25, np.nan)
    after, gains, legal = candidates(board)
    actions = np.full((4, 4), np.nan)
    empty = np.sum(board == 0)
    f[0], f[1], f[2] = empty, empty / 16, np.sum(legal)
    f[3], f[4] = f[2] == 1, empty <= 2
    f[6], f[7] = 0, 0
    for a in range(4):
        if legal[a]:
            delta = np.sum(after[a] == 0) - empty
            actions[a] = np.array([delta, delta - 1, delta, gains[a]], np.float64)
            f[6], f[7] = max(f[6], delta), max(f[7], gains[a])
    equal = smooth_sum = smooth_n = 0
    ph = nh = pv = nv = 0
    for i in range(16):
        for direction in range(2):
            j = i + (1 if direction == 0 else 4)
            if (direction == 0 and i % 4 == 3) or j >= 16:
                continue
            difference = int(board[j]) - int(board[i])
            if direction == 0:
                ph += max(difference, 0)
                nh += max(-difference, 0)
            else:
                pv += max(difference, 0)
                nv += max(-difference, 0)
            if board[i] and board[j]:
                equal += board[i] == board[j]
                smooth_sum += abs(difference)
                smooth_n += 1
    f[5], f[17] = equal, -min(ph, nh) - min(pv, nv)
    if smooth_n:
        f[18] = smooth_sum / smooth_n
    pairs = clear = spread_sum = spread_n = 0
    shortest = 100
    for i in range(16):
        if board[i] < 10:
            continue
        for j in range(i + 1, 16):
            if board[j] < 10:
                continue
            distance = abs(i // 4 - j // 4) + abs(i % 4 - j % 4)
            spread_sum += distance
            spread_n += 1
            if board[i] != board[j]:
                continue
            pairs += 1
            shortest = min(shortest, distance)
            stride = 0
            if i // 4 == j // 4:
                stride = 1
            elif i % 4 == j % 4:
                stride = 4
            if stride:
                blocked = False
                for k in range(i + stride, j, stride):
                    blocked = blocked or board[k] != 0
                clear += not blocked
    f[8], f[9] = pairs, clear
    if pairs:
        f[10], f[11] = 1 - clear / pairs, shortest
    if spread_n:
        f[12] = spread_sum / spread_n
    maximum = np.max(board)
    corner = 0
    corner_distance = 100
    neighbor_sum = neighbor_n = neighbor_empty = all_neighbors = 0
    for i in range(16):
        if board[i] != maximum:
            continue
        r, c = i // 4, i % 4
        d = min(r, 3 - r) + min(c, 3 - c)
        corner_distance = min(corner_distance, d)
        corner = max(corner, int(d == 0))
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            rr, cc = r + dr, c + dc
            if 0 <= rr < 4 and 0 <= cc < 4:
                rank = int(board[rr * 4 + cc])
                all_neighbors += 1
                neighbor_empty += rank == 0
                if rank:
                    neighbor_n += 1
                    neighbor_sum += rank
    f[13], f[14] = corner, corner_distance
    if neighbor_n:
        f[15] = neighbor_sum / neighbor_n
    if all_neighbors:
        f[16] = neighbor_empty / all_neighbors
    return f, actions


@njit(cache=True)
def replay(board, score, start, actions, chance):
    """No policy calls: replay known actions and capture every post-spawn state."""
    n = len(actions)
    boards = np.empty((n + 1, 16), np.int8)
    scores = np.empty(n + 1, np.int64)
    boards[0], scores[0] = board, score
    for j in range(n):
        after, gains, legal = candidates(boards[j])
        a = actions[j]
        if not 0 <= a < 4 or not legal[a]:
            raise ValueError("Illegal saved action")
        scores[j + 1] = scores[j] + gains[a]
        boards[j + 1] = spawn(after[a], chance[start + j + 2, 0], chance[start + j + 2, 1])
    return boards, scores


@njit(cache=True)
def trajectory_features(weights, boards, recorded_actions, ties, start):
    n = len(boards)
    features = np.empty((n, 25), np.float64)
    moves = np.empty((n, 4, 4), np.float64)
    qs = np.full((n, 4), np.nan)
    nodes = np.zeros(n, np.int64)
    for j in range(n):
        f, action_features = structural(boards[j])
        q, legal, node = action_values2(weights, boards[j], 0, True)
        nodes[j] = node
        if np.any(legal):
            qs[j] = q
        if np.sum(legal) >= 2:
            ordered = np.sort(q[legal])
            gap = ordered[-1] - ordered[-2]
            f[19], f[20], f[21] = gap, gap <= 1e-9, gap <= 10
        if j < len(recorded_actions):
            a = recorded_actions[j]
            # Verify this recorded action and its original tie uniform; select no new action.
            maximum = np.max(q)
            count = 0
            actual_offset = 0
            for k in range(4):
                if legal[k] and q[k] == maximum:
                    count += 1
                    if k < a:
                        actual_offset += 1
            offset = int(ties[start + j] * count)
            if not legal[a] or q[a] != maximum or actual_offset != offset:
                raise ValueError("Recorded action is inconsistent with fixed search/tie stream")
            f[22], f[23], f[24] = a, action_features[a, 0], action_features[a, 1]
        features[j], moves[j] = f, action_features
    return features, moves, qs, nodes
