"""Supply the established exact df=4 t quantile without altering frozen analysis."""

import sys
import types

from scripts.analyze_phase68_portable import StudentT


def main():
    # Load Numba before providing the narrow shim; it probes scipy availability.
    import scripts.experiment_phase618  # noqa: F401

    scipy = types.ModuleType("scipy")
    stats = types.ModuleType("scipy.stats")
    stats.t = StudentT
    scipy.stats = stats
    sys.modules["scipy"] = scipy
    sys.modules["scipy.stats"] = stats
    from scripts.analyze_phase618 import main as analyze

    analyze()


if __name__ == "__main__":
    main()
