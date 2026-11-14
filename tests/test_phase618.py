import numpy as np
import pytest

from learning_2048_phase610.expectimax_fast import action_values2, value_no_indices
from scripts.phase618_policy import evaluate, mixed_weights


def test_blend_is_linear_and_endpoints_exact():
    rng = np.random.default_rng(7)
    a = rng.normal(size=(17, 16**4)).astype(np.float32)
    b = rng.normal(size=a.shape).astype(np.float32)
    board = rng.integers(0, 15, size=16, dtype=np.int8)
    for alpha in (0.0, 0.1, 0.25, 1.0):
        w = mixed_weights(a, b, alpha)
        assert not w.flags.writeable
        expected = (1-alpha)*value_no_indices(a, board) + alpha*value_no_indices(b, board)
        assert value_no_indices(w, board) == pytest.approx(expected, abs=1e-11)
    assert np.array_equal(mixed_weights(a, b, 0), a)
    assert np.array_equal(mixed_weights(a, b, 1), b)


def test_virtual_4096_does_not_switch_and_terminal_is_safe():
    a = np.zeros((17, 16**4), np.float32)
    b = np.ones_like(a)*100
    before = np.array([11, 11]+[0]*14, np.int8)
    for alpha in (0., .1, .25, 1.):
        _, q, legal, n = evaluate(a, mixed_weights(a, b, alpha), before, True, .25)
        ref, mask, nodes = action_values2(a, before, 0, True)
        assert np.array_equal(q, ref) and np.array_equal(legal, mask) and n == nodes
    terminal = np.array([1, 2, 1, 2, 2, 1, 2, 1, 1, 2, 1, 2, 2, 1, 2, 1], np.int8)
    assert evaluate(a, mixed_weights(a, b, 1), terminal, True, .25)[0] == -1


def test_invalid_alpha():
    a = np.zeros((17, 16**4), np.float32)
    with pytest.raises(ValueError):
        mixed_weights(a, a, .5)
