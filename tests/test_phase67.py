from pathlib import Path

import numpy as np
import pytest
import torch

from learning_2048_phase61.model import load_checkpoint
from learning_2048_phase64.expectimax import play
from learning_2048_phase66.kernel import student_game
from learning_2048_phase66.student import Student, arrays
from learning_2048_phase67.kernel import trace_game


@pytest.fixture(scope="module")
def teacher():
    p = Path("runs/phase63-main/model-0/A/checkpoint-1000000.npz")
    if not p.exists():
        pytest.skip("saved teacher unavailable")
    return load_checkpoint(p)[0]


@pytest.mark.parametrize("mode", [0, 1, 2])
def test_dagger_trace_follows_existing_behavior_and_legal(teacher, mode):
    torch.manual_seed(660001)
    params = arrays(Student())
    seed = 80000000000000
    cap = 300
    chance = np.random.default_rng(seed).random((cap + 2, 2))
    ties = np.random.default_rng(seed + 2**40).random(cap)
    before = teacher.copy()
    r = trace_game(teacher, params, mode, chance, ties)
    if mode < 2:
        expected = play(teacher, chance, ties, 0, mode + 1)
        actions = expected[10]
        score = expected[0]
    else:
        expected = student_game(teacher, params, chance, ties, False)
        actions = expected[9]
        score = expected[0]
    assert np.array_equal(r[5], actions) and r[6] == score and np.array_equal(teacher, before)
    assert r[2][np.arange(r[8]), r[5]].all() and r[2][np.arange(r[8]), r[4]].all()
    gap = np.max(np.where(r[2], r[3], -np.inf), axis=1) - r[3][np.arange(r[8]), r[5]]
    assert np.all(gap >= -1e-8)
    if mode == 1:
        assert np.max(gap) == 0 and np.array_equal(r[4], r[5])


def test_teacher_regret_and_last20_summary():
    from learning_2048_phase67.analysis import summarize

    boards = np.zeros((2, 16), np.int8)
    mask = np.array([[True, True, False, False], [True, True, True, False]])
    q = np.array([[10.0, 30.0, 0.0, 0.0], [2.0, 3.0, 2048.0, 0.0]])
    result = summarize(boards, mask, q, np.array([1, 2]), np.array([0, 2]))
    assert result["steps"] == 2 and result["agreement"] == 1 and result["regret_sum"] == 20
    assert result["groups"]["last20"]["1"]["n"] == 2


def test_dagger_resume_matches_uninterrupted(tmp_path):
    from learning_2048_phase66.student import load_model
    from learning_2048_phase67.analysis import train_round

    torch.set_num_threads(1)
    torch.manual_seed(3)
    model = Student()
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    start = tmp_path / "start.pt"
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict()}, start)
    rng = np.random.default_rng(4)
    n = 32
    board = rng.integers(0, 8, (n, 16), dtype=np.int8)
    paid = np.zeros(n, dtype=np.bool_)
    mask = np.ones((n, 4), dtype=np.bool_)
    actions = rng.integers(0, 4, n, dtype=np.int8)
    files = []
    for k in range(2):
        path = tmp_path / f"data-{k}.npz"
        np.savez_compressed(path, boards=board, paid=paid, mask=mask, actions=actions)
        files.append(path)
    kwargs = {"seed": 17, "metadata": {"fixed": True}}
    train_round(files[:1], files[1:], start, tmp_path / "whole", guard=lambda: None, **kwargs)
    calls = []

    def interrupt():
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("simulated interruption")

    with pytest.raises(RuntimeError):
        train_round(files[:1], files[1:], start, tmp_path / "resume", guard=interrupt, **kwargs)
    train_round(files[:1], files[1:], start, tmp_path / "resume", guard=lambda: None, **kwargs)
    a, _ = load_model(tmp_path / "whole" / "student.npz")
    b, _ = load_model(tmp_path / "resume" / "student.npz")
    assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
