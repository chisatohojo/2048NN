"""Exact per-batch encoded-leaf reuse and allocation-free common-rank expansion."""

from functools import lru_cache

import numpy as np
import torch
from numba import njit, types
from numba.typed import Dict

from learning_2048.afterstate.search import SCALE, spawn_tree
from learning_2048.afterstate.training import check_values
from learning_2048.afterstate.value import predict
from learning_2048_phase6.kernel import candidates
from learning_2048_phase14.mechanics import LINES
from scripts.phase714_td import expand as reference_expand
from scripts.phase714_td import reduce

KEY_TYPE = types.UniTuple(types.int64, 2)


@njit(cache=True)
def build_lines():
    tiles = np.empty(65536, np.int32)
    gains = np.zeros(65536, np.int64)
    compact = np.empty(4, np.int8)
    for key in range(len(tiles)):
        size = 0
        for i in range(4):
            value = (key >> (4 * i)) & 15
            if value:
                compact[size] = value
                size += 1
        src, dst, packed = 0, 0, 0
        while src < size:
            rank = int(compact[src])
            if src + 1 < size and rank == compact[src + 1]:
                rank += 1
                gains[key] += 1 << rank
                src += 1
            packed |= rank << (5 * dst)
            src += 1
            dst += 1
        tiles[key] = packed
    return tiles, gains


@lru_cache(maxsize=1)
def table():
    return build_lines()


@njit(cache=True)
def fill_choices(board, value, reward, mask, packed_lines, line_rewards):
    for rank in board:
        if rank >= 16:
            slow, gains, legal = candidates(board)
            value[:, :] = slow
            reward[:] = gains
            mask[:] = legal
            return
    for action in range(4):
        paid = 0
        changed = False
        for line in range(4):
            key = 0
            for i in range(4):
                key |= int(board[LINES[action, line, i]]) << (4 * i)
            result = packed_lines[key]
            paid += line_rewards[key]
            for i in range(4):
                index = LINES[action, line, i]
                rank = (result >> (5 * i)) & 31
                value[action, index] = rank
                changed = changed or rank != board[index]
        reward[action] = paid
        mask[action] = changed


@njit(cache=True)
def fused_expand(boards, packed_lines, line_rewards):
    n = len(boards)
    root = np.full((n, 4), -np.inf)
    leaves = np.empty((n * 512, 16), np.int8)
    rewards = np.empty(n * 512, np.int64)
    ends = np.zeros(n * 128 + 1, np.int64)
    parents = np.empty(n * 128, np.int64)
    probabilities = np.empty(n * 128, np.float64)
    following = np.empty((4, 16), np.int8)
    gains = np.empty(4, np.int64)
    legal = np.empty(4, np.bool_)
    leaf, branch = 0, 0
    for i, board in enumerate(boards):
        after, immediate, mask = candidates(board)
        spawned, actions, weights = spawn_tree(after, mask)
        for a in range(4):
            if mask[a]:
                root[i, a] = immediate[a] / SCALE
        for j in range(len(spawned)):
            fill_choices(spawned[j], following, gains, legal, packed_lines, line_rewards)
            for b in range(4):
                if legal[b]:
                    leaves[leaf] = following[b]
                    rewards[leaf] = gains[b]
                    leaf += 1
            parents[branch] = i * 4 + actions[j]
            probabilities[branch] = weights[j]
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
def unique_inputs(leaves):
    # The encoder saturates exponents at 17. Two 40-bit words encode every cell exactly.
    # Dictionary hashing may collide, but equality compares both complete words.
    lookup = Dict.empty(KEY_TYPE, types.int64)
    unique = np.empty((len(leaves), 16), np.int8)
    inverse = np.empty(len(leaves), np.int64)
    count = 0
    for i, board in enumerate(leaves):
        lo, hi = 0, 0
        for j in range(8):
            lo |= min(17, int(board[j])) << (5 * j)
            hi |= min(17, int(board[j + 8])) << (5 * j)
        key = lo, hi
        index = lookup.get(key, -1)
        if index < 0:
            index = count
            lookup[key] = count
            unique[count] = board
            count += 1
        inverse[i] = index
    return unique[:count], inverse


def backup(parameters, boards, *, fused=True):
    boards = np.ascontiguousarray(boards)
    parts = fused_expand(boards, *table()) if fused else reference_expand(boards)
    root, leaves, rewards, ends, parents, probabilities = parts
    unique, inverse = unique_inputs(leaves)
    values = predict(unique, parameters) if len(unique) else np.empty(0, np.float32)
    return (
        reduce(root, values[inverse], rewards, ends, parents, probabilities),
        len(parents),
        len(leaves),
    )


@torch.no_grad()
def targets(network, boards):
    q, branches, leaves = backup(network.arrays(), boards)
    best = np.max(q, axis=1)
    terminal = np.all(np.isneginf(q), axis=1)
    result = torch.from_numpy(np.where(terminal, 0, best).astype(np.float32))
    check_values(result)
    return result, branches, leaves
