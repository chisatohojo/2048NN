import numpy as np
import pytest

from scripts.analyze_phase619 import iid_n, scenario


def test_scenario_preserves_discordance_with_empty_both_success():
    matrix = np.zeros((400, 5, 4), np.int64)
    cells = matrix.reshape(-1, 4)
    cells[:953, 0] = 1
    cells[953:979, 1] = 1
    cells[979:997, 2] = 1
    for target in (.008, .01, .02):
        p = scenario(matrix, target)
        counts = cells.sum(axis=0).astype(float)
        if p["direction"] == "increase":
            x, y = counts[2]*p["p10_to_11"], counts[0]*p["p00_to_01"]
            counts += [-y, y, -x, x]
        else:
            x = counts[1]*p["p01_to_10"]
            counts += [0, -x, x, 0]
        assert (counts[1]-counts[2])/997 == pytest.approx(target)
        assert (counts[1]+counts[2])/997 == pytest.approx(44/997)


def test_iid_sample_size_rises_for_higher_power_or_smaller_effect():
    assert iid_n(.044, .008, 1.28155) > iid_n(.044, .008, .84162)
    assert iid_n(.044, .008, .84162) > iid_n(.044, .02, .84162)
