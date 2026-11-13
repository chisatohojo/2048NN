import numpy as np

from scripts.analyze_phase69 import counts, decisions


def test_partition_and_regret_changes():
    truth = np.array([0, 1, 2, 3])
    base = np.array([0, 0, 0, 3])
    changed = np.array([1, 1, 1, 3])
    old_regret = np.array([0.0, 5.0, 10.0, 0.0])
    new_regret = np.array([4.0, 0.0, 8.0, 0.0])
    out = counts(truth, base, changed, old_regret, new_regret)
    assert [
        out[k]
        for k in ("A_correct_to_wrong", "B_wrong_to_correct", "C_both_wrong", "D_both_correct")
    ] == [1, 1, 1, 1]
    assert (out["regret_better"], out["regret_worse"], out["regret_same"]) == (2, 1, 1)


def test_zero_residual_and_ties_preserve_all_alphas():
    board = np.zeros((2, 16), dtype=np.int8)
    paid = np.zeros(2, dtype=np.bool_)
    mask = np.array([[True, True, False, False], [True, False, True, False]])
    base = np.array([[5.0, 5.0, 0, 0], [9.0, 0, 2.0, 0]])
    params = (
        np.zeros((64, 21), np.float32),
        np.zeros(64, np.float32),
        np.zeros((32, 64), np.float32),
        np.zeros(32, np.float32),
        np.zeros((4, 32), np.float32),
        np.zeros(4, np.float32),
    )
    delta, actions = decisions(board, paid, mask, base, np.array([0.75, 0.3]), params)
    assert np.all(delta == 0)
    assert np.all(actions == actions[:, :1])
    assert actions[:, 0].tolist() == [1, 0]
