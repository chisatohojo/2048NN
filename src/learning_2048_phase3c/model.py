"""Same tables and inference; episode-local history and explicit checkpoint schema."""

import hashlib
import json
from dataclasses import asdict, dataclass

import numpy as np

from learning_2048_phase3c import kernel
from learning_2048_phase14.mechanics import PATTERNS, RADIX, line_tables
from learning_2048_phase14.model import Config as BaseConfig
from learning_2048_phase14.model import NTuple


@dataclass(frozen=True)
class Config(BaseConfig):
    lam: float = 0.5
    horizon: int = 32

    def __post_init__(self):
        super().__post_init__()
        if self.lam not in (0.0, 0.5, 0.8) or self.horizon != 32:
            raise ValueError("Only the fixed lambda candidates and history 32 are supported")


class TraceTuple(NTuple):
    def __init__(self, config=None):
        super().__init__(config if config is not None else Config())
        self.feature_writes = 0

    def episode(self, seed, *, learning=False, random_policy=False):
        if not learning:
            return super().episode(seed, learning=False, random_policy=random_policy)
        if type(seed) is not int or seed != self.config.seed + self.games or random_policy:
            raise ValueError("Consume the next reserved learning seed with greedy control")
        chance = np.random.default_rng(seed).random((self.config.max_steps + 2, 2))
        policy = np.random.default_rng(seed + 2**40).random(self.config.max_steps)
        result = kernel.play(
            self.weights,
            *line_tables(),
            chance,
            policy,
            self.config.alpha,
            self.config.lam,
            self.config.horizon,
        )
        score, maximum, length, terminated, won, td_abs, actions, writes = result
        self.games += 1
        self.steps += length
        self.updates += length
        self.feature_writes += writes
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
            "feature_writes": writes,
        }

    def save(self, path):
        if not np.isfinite(self.weights).all():
            raise FloatingPointError("Nonfinite weights")
        info = {
            "schema": "phase3c-age-truncated-accumulating-v1",
            "config": asdict(self.config),
            "games": self.games,
            "steps": self.steps,
            "updates": self.updates,
            "feature_writes": self.feature_writes,
            "patterns": PATTERNS.tolist(),
            "radix": RADIX,
            "gamma": 1.0,
            "tie_rule": "uniform_exact_max_pcg64_seed_plus_2pow40",
            "resume": "episode_boundary_only; trace cleared; seed_plus_games",
        }
        with path.open("xb") as stream:
            np.savez_compressed(stream, weights=self.weights, metadata=json.dumps(info))
        return hashlib.sha256(path.read_bytes()).hexdigest()

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            info = json.loads(str(data["metadata"]))
            if (
                info["schema"] != "phase3c-age-truncated-accumulating-v1"
                or info["patterns"] != PATTERNS.tolist()
                or info["radix"] != RADIX
                or info["gamma"] != 1.0
                or info["tie_rule"] != "uniform_exact_max_pcg64_seed_plus_2pow40"
                or info["resume"] != "episode_boundary_only; trace cleared; seed_plus_games"
            ):
                raise ValueError("Incompatible trace checkpoint")
            model = cls(Config(**info["config"]))
            weights = data["weights"]
            if weights.shape != model.weights.shape or weights.dtype != np.float32:
                raise ValueError("Invalid table shape/dtype")
            if not np.isfinite(weights).all():
                raise FloatingPointError("Nonfinite saved weights")
            model.weights[:] = weights
            for field in ("games", "steps", "updates", "feature_writes"):
                count = info[field]
                if type(count) is not int or count < 0:
                    raise ValueError("Invalid progress")
                setattr(model, field, count)
            if model.games > 50000 or model.steps != model.updates:
                raise ValueError("Invalid episode-boundary progress")
        return model
