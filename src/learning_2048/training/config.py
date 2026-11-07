"""Validated, serializable experiment settings and disjoint environment seed domains."""

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

FINAL_SEEDS = tuple(range(100))
VALIDATION_SEEDS = tuple(range(10000, 10020))
TRAIN_SEED_MIN = 10_000_000
TRAIN_SEED_MAX = 2**32 - 1


@dataclass(frozen=True)
class TrainConfig:
    total_timesteps: int = 20000
    seed: int = 20_000_000
    eval_freq: int = 5000
    buffer_size: int = 20000
    learning_starts: int = 1000
    batch_size: int = 64
    learning_rate: float = 0.0003
    gamma: float = 0.99
    train_freq: int = 4
    target_update_interval: int = 1000
    exploration_fraction: float = 0.5
    exploration_final_eps: float = 0.1
    reward_scale: float = 0.01
    invalid_penalty: float = -0.1
    max_episode_steps: int = 2000
    max_invalid_streak: int = 32
    torch_threads: int = 2
    hidden_sizes: tuple[int, ...] = (128, 128)

    def __post_init__(self):
        integer_fields = (
            "total_timesteps",
            "seed",
            "eval_freq",
            "buffer_size",
            "learning_starts",
            "batch_size",
            "train_freq",
            "target_update_interval",
            "max_episode_steps",
            "max_invalid_streak",
            "torch_threads",
        )
        for name in integer_fields:
            value = getattr(self, name)
            if type(value) is not int or value < (0 if name == "learning_starts" else 1):
                raise ValueError(f"{name} must be a valid integer")
        if not TRAIN_SEED_MIN <= self.seed <= TRAIN_SEED_MAX:
            raise ValueError("Training seed must be in the reserved training domain")
        if self.buffer_size > 100000 or self.batch_size > self.buffer_size:
            raise ValueError("Replay buffer limit is 100000; batch must fit inside it")
        if self.torch_threads > 4:
            raise ValueError("Use at most four PyTorch CPU threads")
        if self.total_timesteps <= self.learning_starts:
            raise ValueError("Training horizon must exceed learning_starts")
        if self.total_timesteps % self.train_freq or self.eval_freq % self.train_freq:
            raise ValueError("Horizon and evaluation frequency must align with train_freq")
        if self.eval_freq <= self.learning_starts:
            raise ValueError("Evaluation frequency must exceed learning_starts")
        for name in (
            "learning_rate",
            "gamma",
            "exploration_fraction",
            "exploration_final_eps",
            "reward_scale",
            "invalid_penalty",
        ):
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        if self.learning_rate <= 0 or self.reward_scale <= 0 or self.invalid_penalty > 0:
            raise ValueError("Use positive learning/reward scale and nonpositive invalid penalty")
        if not 0 < self.gamma <= 1 or not 0 < self.exploration_fraction <= 1:
            raise ValueError("gamma and exploration_fraction must be in (0, 1]")
        if not 0 <= self.exploration_final_eps <= 1:
            raise ValueError("exploration_final_eps must be in [0, 1]")
        object.__setattr__(self, "hidden_sizes", tuple(self.hidden_sizes))
        if (
            not self.hidden_sizes
            or any(type(n) is not int or not 1 <= n <= 512 for n in self.hidden_sizes)
            or len(self.hidden_sizes) > 3
        ):
            raise ValueError("Use one to three hidden layers, each between 1 and 512 units")

    def to_dict(self):
        result = asdict(self)
        result["hidden_sizes"] = list(self.hidden_sizes)
        return result

    @classmethod
    def load(cls, path: Path):
        return cls(**json.loads(path.read_text(encoding="utf-8")))
