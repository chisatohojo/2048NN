"""Check paired outcome accounting and planning-model assumptions."""

import numpy as np
import pytest

from scripts.analyze_phase615 import (
    iid_simulate,
    matrix_from_rows,
    simulate,
    transition_probabilities,
)


def data():
    matrix = np.zeros((400, 5, 4), dtype=np.int64)
    # Same 973 categorical totals as the registered study.
    for n in range(973):
        category = 0 if n < 927 else 1 if n < 953 else 2 if n < 969 else 3
        matrix[n//5, n%5, category] = 1
    return matrix


@pytest.mark.parametrize("target", [0.01, 0.02, 0.03])
def test_assumed_shift_preserves_a_and_expected_discordance(target):
    m = data()
    p = m.sum(axis=(0, 1)).astype(float)
    p /= p.sum()
    t = transition_probabilities(m, target)
    if t["direction"] == "increase":
        x, y = p[2]*t["p10_to_11"], p[0]*t["p00_to_01"]
        after = p + [-y, y, -x, x]
    else:
        x, y = p[1]*t["p01_to_00"], p[3]*t["p11_to_10"]
        after = p + [x, -x, y, -y]
    assert after[2]+after[3] == pytest.approx(p[2]+p[3])
    assert after[1]+after[2] == pytest.approx(p[1]+p[2])
    assert after[1]-after[2] == pytest.approx(target)


def test_simulation_reproducible_and_bounded():
    m = data()
    a = simulate(m, 400, 0.02, 100, np.random.default_rng(17))
    b = simulate(m, 400, 0.02, 100, np.random.default_rng(17))
    assert a == b and 0 <= a["positive_power"] <= a["two_sided_rejection"] <= 1
    assert 0 <= iid_simulate(m, 1000, 0.02, 100, np.random.default_rng(1))["positive_power"] <= 1


def test_reject_incomplete_saved_games():
    with pytest.raises(ValueError, match="400 complete"):
        matrix_from_rows([])
