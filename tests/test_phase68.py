from pathlib import Path

import numpy as np
import pytest
import torch

from learning_2048_phase61.model import load_checkpoint
from learning_2048_phase64.expectimax import action_values_depth
from learning_2048_phase64.expectimax import play as original_play
from learning_2048_phase66.student import arrays, load_model, save_model
from learning_2048_phase68.kernel import labels, play, residual_values
from scripts.experiment_phase68 import make_model


@pytest.fixture(scope="module")
def teacher():
    p = Path("runs/phase63-main/model-0/A/checkpoint-1000000.npz")
    if not p.exists():
        pytest.skip("saved model unavailable")
    return load_checkpoint(p)[0]


def test_zero_residual_matches_full_game_and_save(tmp_path, teacher):
    model = make_model(680000)
    params = arrays(model)
    chance = np.random.default_rng(89700000000000).random((302, 2))
    ties = np.random.default_rng(89700000000001).random(300)
    result = play(teacher, params, chance, ties, 0, True)
    reference = original_play(teacher, chance, ties, 0, 1)
    assert result[0] == reference[0] and np.array_equal(result[6], reference[10])
    for board, paid in zip(result[4], result[5], strict=True):
        base, legal, _ = action_values_depth(teacher, board, 0, paid, 1)
        got, actual = residual_values(teacher, board, paid, params)
        assert np.array_equal(legal, actual) and np.array_equal(base, got)
    path = tmp_path / "student.npz"
    save_model(path, model, {"type": "residual"})
    restored, metadata = load_model(path)
    assert metadata["type"] == "residual"
    assert all(np.array_equal(a, b) for a, b in zip(params, restored, strict=True))
    assert np.array_equal(play(teacher, restored, chance, ties, 0, True)[6], result[6])


def test_teacher_labels_are_legal_and_maximal(teacher):
    model = make_model(680001)
    chance = np.random.default_rng(89700000000002).random((102, 2))
    ties = np.random.default_rng(89700000000003).random(100)
    result = play(teacher, arrays(model), chance, ties, 1, True)
    base, q, mask, actions = labels(teacher, result[4], result[5], ties[: result[2]])
    assert np.isfinite(base[mask]).all() and np.isfinite(q[mask]).all()
    assert mask[np.arange(len(actions)), actions].all()
    assert np.array_equal(
        q[np.arange(len(actions)), actions], np.max(np.where(mask, q, -np.inf), axis=1)
    )


def test_fixed_zero_output_and_shared_seed():
    first = make_model(680003)
    second = make_model(680003)
    assert torch.equal(first.layers[4].weight, torch.zeros_like(first.layers[4].weight))
    assert all(
        torch.equal(a, b) for a, b in zip(first.parameters(), second.parameters(), strict=True)
    )


def test_nonzero_cpu_residual_matches_torch(teacher):
    from learning_2048_phase66.kernel import student_values

    model = make_model(680004)
    torch.manual_seed(7)
    torch.nn.init.normal_(model.layers[4].weight, std=0.01)
    board = np.array([1, 0, 2, 3, 1, 0, 0, 2, 0, 1, 2, 3, 4, 1, 0, 2], np.int8)
    base, legal, _ = action_values_depth(teacher, board, 0, False, 1)
    with torch.no_grad():
        out = model(
            torch.from_numpy(board[None]), torch.tensor([False]), torch.from_numpy(legal[None])
        )
    numba = student_values(board, False, legal, *arrays(model))
    assert np.allclose(numba[legal], out.numpy()[0, legal], atol=1e-6)
    residual, _ = residual_values(teacher, board, False, arrays(model))
    assert np.allclose(residual[legal], base[legal] + 1024 * numba[legal])
