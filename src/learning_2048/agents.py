"""Policy interface and a uniform random baseline; no game mechanics here."""

from typing import Any, Protocol

import numpy as np


class Agent(Protocol):
    def act(self, observation: np.ndarray, info: dict[str, Any]) -> int: ...


class RandomAgent:
    """Uniform over all four actions, including ineffective moves."""

    def __init__(self, seed: int):
        self._rng = np.random.default_rng(seed)

    def act(self, observation: np.ndarray, info: dict[str, Any]) -> int:
        return int(self._rng.integers(4))
