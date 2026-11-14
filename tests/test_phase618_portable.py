import math

import pytest

from scripts.analyze_phase68_portable import StudentT


def test_registered_bonferroni_t_quantile():
    probability = 1 - .05 / 6
    x = StudentT.ppf(probability, 4)
    u = x / math.sqrt(x*x + 4)
    assert .5 + .75*u - .25*u**3 == pytest.approx(probability, abs=1e-14)
