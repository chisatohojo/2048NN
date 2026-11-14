"""Run the frozen analysis with portable serialization of NumPy scalar types.

The registered analysis is untouched. Its calculated NumPy booleans cannot be
encoded by Python's standard JSON encoder; convert scalar types at output only.
"""

import json

import numpy as np


def scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Unsupported JSON value: {type(value)!r}")


def main():
    original = json.dumps

    def portable(*args, **kwargs):
        kwargs.setdefault("default", scalar)
        return original(*args, **kwargs)

    json.dumps = portable
    from scripts.analyze_phase612 import main as analyze

    analyze()


if __name__ == "__main__":
    main()
