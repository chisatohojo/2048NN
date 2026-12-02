"""Exact batched two-move TD backup over all legal spawn outcomes."""

import numpy as np
import torch
from numba import njit

from learning_2048.afterstate.search import SCALE, spawn_tree
from learning_2048.afterstate.training import check_values
from learning_2048.afterstate.value import predict
from learning_2048_phase6.kernel import candidates


@njit(cache=True)
def expand(boards):
    # Four root actions, at most 32 spawn outcomes, four leaf moves.
    n = len(boards)
    root = np.full((n, 4), -np.inf)
    leaves = np.empty((n * 512, 16), np.int8)
    rewards = np.empty(n * 512, np.int64)
    ends = np.zeros(n * 128 + 1, np.int64)
    parents = np.empty(n * 128, np.int64)
    probabilities = np.empty(n * 128, np.float64)
    leaf, branch = 0, 0
    for i, board in enumerate(boards):
        after, immediate, mask = candidates(board)
        spawned, actions, weights = spawn_tree(after, mask)
        for a in range(4):
            if mask[a]:
                root[i, a] = immediate[a] / SCALE
        for j in range(len(spawned)):
            child, a, weight = spawned[j], actions[j], weights[j]
            following, gains, legal = candidates(child)
            for b in range(4):
                if legal[b]:
                    leaves[leaf] = following[b]
                    rewards[leaf] = gains[b]
                    leaf += 1
            parents[branch] = i * 4 + a
            probabilities[branch] = weight
            branch += 1
            ends[branch] = leaf
    return (
        root,
        leaves[:leaf],
        rewards[:leaf],
        ends[: branch + 1],
        parents[:branch],
        probabilities[:branch],
    )


@njit(cache=True)
def reduce(root, values, rewards, ends, parents, probabilities):
    flat = root.reshape(-1)
    for branch, parent in enumerate(parents):
        start, end = ends[branch], ends[branch + 1]
        best = 0.0
        if start < end:
            best = -np.inf
            for leaf in range(start, end):
                best = max(best, rewards[leaf] / SCALE + values[leaf])
        flat[parent] += probabilities[branch] * best
    return root


def backup(parameters, boards):
    root, leaves, rewards, ends, parents, probabilities = expand(np.ascontiguousarray(boards))
    values = predict(leaves, parameters) if len(leaves) else np.empty(0, np.float32)
    return reduce(root, values, rewards, ends, parents, probabilities), len(parents), len(leaves)


@torch.no_grad()
def targets(network, boards):
    q, branches, leaves = backup(network.arrays(), boards)
    best = np.max(q, axis=1)
    terminal = np.all(np.isneginf(q), axis=1)
    result = torch.from_numpy(np.where(terminal, 0, best).astype(np.float32))
    check_values(result)
    return result, branches, leaves
