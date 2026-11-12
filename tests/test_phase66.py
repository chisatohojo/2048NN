import json
from pathlib import Path

import numpy as np
import pytest
import torch

from learning_2048_phase6.kernel import candidates
from learning_2048_phase61.model import load_checkpoint
from learning_2048_phase64.expectimax import play
from learning_2048_phase66.kernel import collect_teacher, student_game, student_values
from learning_2048_phase66.student import Student, arrays, load_model, save_model, train


def teacher():
    path = Path("runs/phase63-main/model-0/A/checkpoint-1000000.npz")
    if not path.exists():
        pytest.skip("teacher unavailable")
    return load_checkpoint(path)[0]


def test_teacher_trace_reproduces_unchanged_policy():
    w = teacher()
    prior = w.copy()
    seed = 74000000000000
    cap = 200
    chance = np.random.default_rng(seed).random((cap + 2, 2))
    ties = np.random.default_rng(seed + 2**40).random(cap)
    trace = collect_teacher(w, chance, ties)
    reference = play(w, chance, ties, 0, 2)
    assert trace[7].tolist() == reference[10].tolist()
    assert trace[8] == reference[0] and trace[10] == reference[2]
    assert np.array_equal(w, prior)
    for i in range(trace[10]):
        after, gain, legal = candidates(trace[0][i])
        assert np.array_equal(after, trace[1][i])
        assert np.array_equal(gain, trace[3][i]) and np.array_equal(legal, trace[2][i])
        assert legal[trace[7][i]] and np.isfinite(trace[5][i, legal]).all()
        for a in range(4):
            expected = 4096 if legal[a] and not trace[6][i] and max(after[a]) >= 11 else 0
            assert trace[4][i, a] == expected


def test_student_mask_and_numeric_checkpoint(tmp_path):
    from learning_2048_phase66.inference import load_model as load_standalone

    torch.manual_seed(8)
    model = Student()
    board = np.array([0, 1, 2, 3] * 4, dtype=np.int8)
    legal = np.array([True, False, True, False])
    t = (
        model(
            torch.from_numpy(board[None, :]), torch.tensor([True]), torch.from_numpy(legal[None, :])
        )
        .detach()
        .numpy()[0]
    )
    q = student_values(board, True, legal, *arrays(model))
    assert np.allclose(t[legal], q[legal], atol=1e-6)
    assert np.all(np.isneginf(q[~legal]))
    path = tmp_path / "model.npz"
    save_model(path, model, {"version": "student-v1"})
    params, meta = load_model(path)
    independent, independent_meta = load_standalone(path)
    assert independent_meta == meta
    assert all(np.array_equal(a, b) for a, b in zip(params, independent, strict=True))
    assert meta["version"] == "student-v1" and np.array_equal(
        q, student_values(board, True, legal, *params)
    )


def test_student_training_checkpoint_resumes(tmp_path):
    torch.set_num_threads(1)
    rng = np.random.default_rng(7)
    x = torch.from_numpy(rng.integers(0, 8, (160, 16), dtype=np.int8))
    paid = torch.zeros(160, dtype=torch.bool)
    legal = torch.ones((160, 4), dtype=torch.bool)
    labels = torch.from_numpy(rng.integers(0, 4, 160, dtype=np.int64))
    data = (x, paid, legal, labels)
    kw = {
        "seed": 12,
        "batch_size": 32,
        "lr": 0.001,
        "metadata": {"trial": "fixed"},
        "guard": lambda: None,
    }
    first, _ = train(data, data, epochs=2, directory=tmp_path / "a", **kw)
    train(data, data, epochs=1, directory=tmp_path / "b", **kw)
    resumed, _ = train(data, data, epochs=2, directory=tmp_path / "b", **kw)
    assert all(
        torch.equal(a, b) for a, b in zip(first.parameters(), resumed.parameters(), strict=True)
    )


def test_student_game_deterministic_agreement_replay():
    from learning_2048_phase66.inference import rollout

    w = teacher()
    torch.manual_seed(2)
    params = arrays(Student())
    seed = 74000000000100
    cap = 100
    chance = np.random.default_rng(seed).random((cap + 2, 2))
    ties = np.random.default_rng(seed + 2**40).random(cap)
    a = student_game(w, params, chance, ties, False)
    b = student_game(w, params, chance, ties, True)
    assert a[0:8] == b[0:8] and np.array_equal(a[9], b[9]) and 0 <= b[8] <= b[2]
    standalone = rollout(params, seed, cap)
    assert standalone["score"] == a[0] and standalone["actions"] == a[9].tolist()


def test_reserved_seed_domains():
    p = json.loads(Path("configs/phase66-plan.json").read_text(encoding="utf-8"))
    assert (
        p["data"]["train_start"]
        < p["data"]["validation_start"]
        < p["evaluation"]["seed_start"]
        < p["diagnostic"]["seed_start"]
        < p["smoke_seed"]
    )
    assert p["evaluation"]["seed_start"] > 62000000001000
