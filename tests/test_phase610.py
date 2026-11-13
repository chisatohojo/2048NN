from pathlib import Path

import numpy as np
import pytest
import torch

from learning_2048_phase14.kernel import choose
from learning_2048_phase61.model import load_checkpoint
from learning_2048_phase64.expectimax import action_values_depth
from learning_2048_phase66.student import arrays
from learning_2048_phase68.kernel import play as old_play
from learning_2048_phase610.kernel import play, values
from scripts.experiment_phase68 import make_model


@pytest.fixture(scope="module")
def weights():
    p = Path("runs/phase63-main/model-0/A/checkpoint-1000000.npz")
    if not p.exists():
        pytest.skip("saved model unavailable")
    return load_checkpoint(p)[0]


def test_zero_residual_and_trajectories(weights):
    params = arrays(make_model(610001))
    chance = np.random.default_rng(99100000000000).random((502, 2))
    ties = np.random.default_rng(99100000000001).random(500)
    base = old_play(weights, params, chance, ties, 1, True)
    for mode in (0, 1):
        result = play(weights, params, chance, ties, mode)
        assert result[0] == base[0] and np.array_equal(result[6], base[6])
    for board, paid in zip(base[4], base[5], strict=True):
        original, legal, _ = action_values_depth(weights, board, 0, paid, 1)
        for bound in (True, False):
            got, mask, delta = values(weights, board, paid, params, bound)
            assert np.array_equal(got, original) and np.array_equal(mask, legal)
            assert np.all(delta == 0)


def test_bound_margin_and_cpu_torch_consistency(weights):
    model = make_model(610002)
    torch.manual_seed(610003)
    torch.nn.init.normal_(model.layers[4].weight, std=0.5)
    params = arrays(model)
    rng = np.random.default_rng(99100000000002)
    checked = 0
    for _ in range(2000):
        board = rng.integers(0, 8, 16, dtype=np.int8)
        paid, tie = bool(rng.integers(2)), float(rng.random())
        base, mask, _ = action_values_depth(weights, board, 0, paid, 1)
        if not mask.any():
            continue
        q, got, delta = values(weights, board, paid, params, True)
        assert np.array_equal(mask, got) and np.max(np.abs(delta[mask])) <= 100
        assert np.ptp(delta[mask]) <= 200
        rank = np.sort(base[mask])
        if len(rank) > 1 and rank[-1] - rank[-2] > 200:
            assert choose(base, mask, tie) == choose(q, mask, tie)
            checked += 1
        with torch.no_grad():
            raw = model(
                torch.from_numpy(board[None]), torch.tensor([paid]), torch.from_numpy(mask[None])
            )
        expected = 100 * torch.tanh(raw[0, mask] * (1024 / 100))
        assert np.allclose(delta[mask], expected.numpy(), atol=2e-4)
    assert checked > 10
