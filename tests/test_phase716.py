import numpy as np
import pytest
import torch

from learning_2048.afterstate import local_value
from learning_2048.afterstate.search import choose
from learning_2048.afterstate.training import input_features, target_values
from learning_2048.afterstate.value import feature_batch
from learning_2048_phase6.kernel import candidates
from scripts.phase716_learning import LocalLearner, LocalNetwork, local_search, policy


def local_reference(board, arrays):
    w1, b1, w2, b2, w3, b3 = arrays
    onehot = np.eye(18, dtype=np.float32)[np.minimum(board, 17)]
    x = onehot[local_value.PATTERNS].reshape(17, 72)
    features = np.tanh(x @ w1 + b1).reshape(272)
    return float((np.tanh(features @ w2 + b2) @ w3 + b3)[0])


def test_patterns_encoding_shapes_and_fp32_batch():
    assert local_value.PATTERNS.tolist() == [
        [0, 1, 4, 5],
        [1, 2, 5, 6],
        [2, 3, 6, 7],
        [4, 5, 8, 9],
        [5, 6, 9, 10],
        [6, 7, 10, 11],
        [8, 9, 12, 13],
        [9, 10, 13, 14],
        [10, 11, 14, 15],
        [0, 1, 2, 3],
        [4, 5, 6, 7],
        [8, 9, 10, 11],
        [12, 13, 14, 15],
        [0, 4, 8, 12],
        [1, 5, 9, 13],
        [2, 6, 10, 14],
        [3, 7, 11, 15],
    ]
    board = np.array([0, 1, 2, 3, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 62], np.int8)
    boards = np.vstack([board, board[::-1], board % 17, np.minimum(board, 17)])
    assert (feature_batch(boards[[0, 3]])[0] == feature_batch(boards[[0, 3]])[1]).all()
    weights = local_value.initialize(240001)
    arrays = local_value.unpack(weights)
    model = LocalNetwork(weights)
    assert sum(p.numel() for p in model.parameters()) == 18705
    assert arrays[0].shape == (72, 16) and len(arrays) == 6
    assert all(p.dtype == torch.float32 for p in model.parameters())
    features = model.local_features(input_features(boards))
    assert features.shape == (4, 17, 16) and features.dtype == torch.float32
    assert model.weights() == weights == local_value.pack(arrays)
    actual = local_value.predict(boards, arrays)
    assert actual.shape == (4,) and actual.dtype == np.float32
    assert actual[0] == actual[3]
    np.testing.assert_allclose(actual, [local_reference(b, arrays) for b in boards], atol=2e-6)
    np.testing.assert_allclose(actual, model(input_features(boards)).detach().numpy(), atol=2e-6)
    np.testing.assert_allclose(actual[0], local_value.predict(boards[:1], arrays)[0], atol=2e-6)
    tiled = np.full((1, 16), 2, dtype=np.int8)
    first = model.local_features(input_features(tiled)).detach().numpy()[0]
    np.testing.assert_array_equal(first, np.repeat(first[:1], 17, axis=0))


def test_local_td_updates_shared_and_global_layers_with_frozen_target():
    plan = {
        "learning_rate": 0.001,
        "capacity": 8,
        "epsilon": 0.1,
        "batch": 2,
        "update_every": 1,
        "warmup": 2,
        "gradient_bound": 10000,
        "sync_every": 2,
    }
    spec = dict(initialization_seed=240002, exploration_seed=240003, sampling_seed=240004)
    learner = LocalLearner(spec, plan)
    post = np.array([1, 1, 2, 0, 4, 0, 2, 0, 2, 0, 0, 0, 1, 1, 0, 0], np.int8)
    after = post.copy()
    after[4] = 0
    terminal = np.array([1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6, 7, 8], np.int8)
    assert target_values(learner.target, terminal[None]).item() == 0
    assert learner.observe(after, post) is None
    result = learner.observe(after, post)
    assert result["update"] == 1 and result["gradient_l2"] > 0
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in learner.online.parameters())
    assert all(p.grad is None for p in learner.target.parameters())
    assert learner.target.weights() == learner.initial != learner.online.weights()
    assert learner.observe(after, post)["update"] == 2
    assert learner.target.weights() == learner.online.weights()


@pytest.mark.parametrize("depth", [1, 2])
def test_local_search_exact_formula_rng_and_terminal(depth):
    arrays = local_value.unpack(local_value.initialize(240005))
    board = np.array([1, 1, 3, 4, 5, 6, 2, 8, 3, 2, 5, 6, 7, 1, 4, 0], np.int8)
    terminal = np.array([1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6, 7, 8], np.int8)
    after, gains, legal = candidates(board)
    expected = np.full(4, -np.inf)
    expected_nodes, expected_leaves = 1, 0
    for direction in np.flatnonzero(legal):
        child = after[direction]
        expected[direction] = gains[direction] / 1024
        if depth == 1:
            expected[direction] += local_reference(child, arrays)
            expected_leaves += 1
            continue
        empty = np.flatnonzero(child == 0)
        for cell in empty:
            for rank, prob in ((1, 0.9), (2, 0.1)):
                spawned = child.copy()
                spawned[cell] = rank
                expected_nodes += 1
                leaves, rewards, mask = candidates(spawned)
                expected_leaves += int(mask.sum())
                best = max(
                    (
                        rewards[i] / 1024 + local_reference(leaves[i], arrays)
                        for i in np.flatnonzero(mask)
                    ),
                    default=0,
                )
                expected[direction] += prob * best / len(empty)
    q, nodes, leaves = local_search((after, gains, legal), arrays, depth)
    np.testing.assert_allclose(q, expected, atol=2e-6)
    assert (nodes, leaves) == (expected_nodes, expected_leaves)
    rng = np.random.default_rng(240006)
    before = rng.bit_generator.state
    decide = policy("local", arrays, depth)
    assert decide(board, (after, gains, legal), rng) == (choose(expected, legal), nodes, leaves)
    assert decide(terminal, candidates(terminal), rng) == (None, 1, 0)
    assert rng.bit_generator.state == before


def test_local_policy_tie_and_malformed_weights():
    arrays = [np.zeros(shape, np.float32) for shape in local_value.SHAPES]
    board = np.array([0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], np.int8)
    assert policy("local", arrays, 1)(board, candidates(board), None)[0] == 0
    with pytest.raises(ValueError):
        local_value.unpack(bytes(20609 * 4))
    arrays[-1][0] = np.nan
    with pytest.raises(FloatingPointError):
        local_value.predict(board[None], arrays)
