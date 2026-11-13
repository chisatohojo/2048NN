"""Run the registered analysis with an exact df=4 Student-t implementation.

The preregistered analysis imports scipy, which is not in the project venv.
For four degrees of freedom its CDF has a closed form, so provide only the
required ppf without modifying the registered analysis or statistical design.
"""

import math
import sys
import types


class StudentT:
    @staticmethod
    def ppf(probability, df):
        if df != 4 or not 0.5 <= probability < 1:
            raise ValueError("Only the registered positive df=4 quantile is supported")
        lo, hi = 0.0, 10000.0
        for _ in range(100):
            middle = (lo + hi) / 2
            u = middle / math.sqrt(middle * middle + 4)
            cdf = 0.5 + 0.75 * u - 0.25 * u**3
            if cdf < probability:
                lo = middle
            else:
                hi = middle
        return (lo + hi) / 2


def main():
    # Import the experiment dependencies before installing the minimal shim;
    # Numba checks for a real SciPy installation during its own import.
    import scripts.experiment_phase68  # noqa: F401

    scipy = types.ModuleType("scipy")
    stats = types.ModuleType("scipy.stats")
    stats.t = StudentT
    scipy.stats = stats
    sys.modules["scipy"] = scipy
    sys.modules["scipy.stats"] = stats
    from scripts.analyze_phase68 import main as analyze

    analyze()


if __name__ == "__main__":
    main()
