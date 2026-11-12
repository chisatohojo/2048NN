"""Fresh independent RNG branches without changing stored authentic states."""

import copy

import numpy as np

from learning_2048_phase62.states import validate_state


def branch_state(snapshot, seed):
    """Return an authentic state with newly seeded game and tie RNG streams."""
    validate_state(snapshot)
    if type(seed) is not int or seed < 0:
        raise ValueError("Invalid branch seed")
    state = copy.deepcopy(snapshot)
    streams = np.random.SeedSequence([seed, 63003]).spawn(2)
    state["environment_rng_state"] = np.random.default_rng(streams[0]).bit_generator.state
    state["tie_rng_state"] = np.random.default_rng(streams[1]).bit_generator.state
    return state


def choose_start(seed, probability, count):
    if type(seed) is not int or seed < 0 or probability not in (0, 0.1, 0.25) or count <= 0:
        raise ValueError("Invalid curriculum setting")
    rng = np.random.default_rng(np.random.SeedSequence([seed, 63002]))
    return int(rng.integers(count)) if rng.random() < probability else None
