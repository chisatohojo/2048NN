"""Zero-initialized tables, explicit PCG64 streams and exact episode-boundary resume."""

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from learning_2048_phase14 import kernel
from learning_2048_phase14.mechanics import PATTERNS, RADIX, line_tables, ranks


@dataclass(frozen=True)
class Config:
    seed: int = 1_300_000_000
    alpha: float = 0.1  # Effective step for sum of 17 independent active weights.
    max_steps: int = 2000
    symmetry: bool = False

    def __post_init__(self):
        if type(self.seed) is not int or not 1_300_000_000 <= self.seed <= 1_800_000_000:
            raise ValueError("Use the reserved Phase 1.4 training domain")
        if not np.isfinite(self.alpha) or not 0 < self.alpha <= 0.1:
            raise ValueError("alpha must be finite in (0, 0.1]")
        if type(self.max_steps) is not int or not 1 <= self.max_steps <= 2000:
            raise ValueError("Use at most 2000 steps per game")
        if self.symmetry is not False:
            raise ValueError("This study does not use symmetry augmentation or shared weights")


class NTuple:
    def __init__(self, config=None):
        self.config = config if config is not None else Config()
        self.weights = np.zeros((len(PATTERNS), RADIX**4), dtype=np.float32)
        self.games = self.steps = self.updates = 0

    def value(self, board):
        return float(kernel.value(self.weights, ranks(board)))

    def action_values(self, board):
        b, r, legal = kernel.candidates(ranks(board), *line_tables())
        return kernel.action_values(self.weights, b, r, legal)

    def episode(self, seed, *, learning=False, random_policy=False):
        if learning and (seed != self.config.seed + self.games or random_policy):
            raise ValueError("Learning must consume its next reserved episode seed")
        if type(seed) is not int or seed < 0:
            raise ValueError("Invalid seed")
        # Same sequence of two chance draws as Game2048Env. Unused tail is discarded.
        chance = np.random.default_rng(seed).random((self.config.max_steps + 2, 2))
        policy = np.random.default_rng(seed + 2**40).random(self.config.max_steps)
        result = kernel.play(
            self.weights, *line_tables(), chance, policy, self.config.alpha, learning, random_policy
        )
        score, maximum, length, terminated, won, td_abs, actions = result
        if learning:
            self.games += 1
            self.steps += length
            self.updates += length
        return {
            "seed": seed,
            "score": score,
            "max_tile": 1 << maximum,
            "length": length,
            "terminated": bool(terminated),
            "truncated": not bool(terminated),
            "won": bool(won),
            "game_over": bool(terminated and not won),
            "td_abs_mean": td_abs / length,
            "actions": actions.tolist(),
        }

    def save(self, path: Path):
        if not np.isfinite(self.weights).all():
            raise FloatingPointError("Nonfinite weights")
        metadata = {
            "schema": 1,
            "config": asdict(self.config),
            "games": self.games,
            "steps": self.steps,
            "updates": self.updates,
            "radix": RADIX,
            "patterns": PATTERNS.tolist(),
            "dtype": "float32",
            "gamma": 1.0,
            "tie_rule": "uniform_exact_max_pcg64_seed_plus_2pow40",
            "resume": "episode_boundary_seed_plus_games; no hidden RNG",
        }
        with path.open("xb") as handle:
            np.savez_compressed(handle, weights=self.weights, metadata=json.dumps(metadata))
        return hashlib.sha256(path.read_bytes()).hexdigest()

    @classmethod
    def load(cls, path: Path):
        with np.load(path, allow_pickle=False) as data:
            info = json.loads(str(data["metadata"]))
            if (
                info["schema"] != 1
                or info["radix"] != RADIX
                or info["patterns"] != PATTERNS.tolist()
                or info["gamma"] != 1.0
                or info["tie_rule"] != "uniform_exact_max_pcg64_seed_plus_2pow40"
            ):
                raise ValueError("Incompatible N-tuple checkpoint")
            model = cls(Config(**info["config"]))
            weights = data["weights"]
            if (
                weights.shape != model.weights.shape
                or weights.dtype != np.float32
                or not np.isfinite(weights).all()
            ):
                raise ValueError("Invalid weight table")
            model.weights[:] = weights
            for name in ("games", "steps", "updates"):
                count = info[name]
                if type(count) is not int or count < 0:
                    raise ValueError("Invalid progress counter")
                setattr(model, name, count)
            if model.games > 50000 or model.steps != model.updates:
                raise ValueError("Invalid resume progress")
        return model
