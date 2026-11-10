"""Paired learners consume identical fixed inputs; only update reward differs."""

import hashlib
import json
from dataclasses import asdict, dataclass

import numpy as np
from numba import njit

from learning_2048_phase3d.kernel import VALUE_LIMIT, WEIGHT_LIMIT
from learning_2048_phase14 import kernel as old
from learning_2048_phase14.mechanics import PATTERNS, RADIX
from learning_2048_phase14.model import NTuple


@njit(cache=True)
def consume(weights, afters, gains, first, length, terminated, alpha, bonus):
    total = maximum = 0.0
    for t in range(length):
        target = 0.0
        if not (terminated and t + 1 == length):
            terminal_next = np.max(afters[t + 1]) >= 11
            target = gains[t + 1] + bonus * int(first[t + 1])
            if not terminal_next:
                target += old.value(weights, afters[t + 1])
        delta = target - old.value(weights, afters[t])
        if not np.isfinite(delta) or abs(delta) > VALUE_LIMIT or abs(target) > VALUE_LIMIT:
            raise FloatingPointError("Nonfinite or extreme fixed-policy TD return")
        total += abs(old.update(weights, afters[t], target, alpha))
        maximum = max(maximum, abs(delta))
    return total / length, maximum


@dataclass(frozen=True)
class Config:
    seed: int
    bonus: int
    alpha: float = 0.1
    max_steps: int = 2000
    symmetry: bool = False

    def __post_init__(self):
        if type(self.seed) is not int or not 2300000000 <= self.seed <= 2400000000:
            raise ValueError("Use the fixed-experience training seed domain")
        if type(self.bonus) is not int or self.bonus not in (0, 4096):
            raise ValueError("Only update bonuses 0/4096 are registered")
        if self.alpha != 0.1 or self.max_steps != 2000 or self.symmetry is not False:
            raise ValueError("Do not change registered learner hyperparameters")


class FixedTuple(NTuple):
    def __init__(self, config):
        super().__init__(config)
        self.input_chain = "00" * 32
        self.game_score_sum = self.learning_reward_sum = self.bonus_sum = self.bonus_events = 0

    def episode(self, *args, **kwargs):
        raise TypeError("This learner only consumes frozen experience; use InferencePolicy")

    def ingest(self, experience):
        e = experience
        if e.seed != self.config.seed + self.games or self.games >= 50000:
            raise ValueError("Consume the next fixed game in order, at most 50k")
        if any(a.flags.writeable for a in (e.states, e.afters, e.actions, e.gains, e.first_wins)):
            raise ValueError("Experience must be immutable")
        # Each learner independently hashes precisely the input it consumes.
        chain = hashlib.sha256(bytes.fromhex(self.input_chain) + e.payload()).hexdigest()
        td_mean, td_max = consume(
            self.weights,
            e.afters,
            e.gains,
            e.first_wins,
            e.length,
            e.terminated,
            self.config.alpha,
            self.config.bonus,
        )
        self.games += 1
        self.steps += e.length
        self.updates += e.length
        self.input_chain = chain
        score = int(e.gains[: e.length].sum())
        events = int(e.first_wins[: e.length].sum())
        extra = self.config.bonus * events
        self.game_score_sum += score
        self.bonus_events += events
        self.bonus_sum += extra
        self.learning_reward_sum += score + extra
        return {"td_abs_mean": td_mean, "td_abs_max": td_max, "input_chain": chain}

    def state(self):
        return {k: v for k, v in self.__dict__.items() if k not in ("config", "weights")}

    def check(self):
        if not np.isfinite(self.weights).all() or np.max(np.abs(self.weights)) > WEIGHT_LIMIT:
            raise FloatingPointError("Nonfinite or extreme fixed-experience weights")
        if (
            self.steps != self.updates
            or self.games > 50000
            or self.learning_reward_sum != self.game_score_sum + self.bonus_sum
            or self.bonus_sum != self.config.bonus * self.bonus_events
            or self.bonus_events > self.games
            or len(bytes.fromhex(self.input_chain)) != 32
        ):
            raise ValueError("Invalid fixed-experience ledger")

    def save(self, path):
        self.check()
        metadata = {
            "schema": "phase3f-fixed-experience-v1",
            "config": asdict(self.config),
            "state": self.state(),
            "patterns": PATTERNS.tolist(),
            "radix": RADIX,
            "gamma": 1.0,
            "bootstrap": "frozen_teacher_sampled_next_action",
            "resume": "episode_boundary_seed_plus_games",
        }
        with path.open("xb") as f:
            np.savez_compressed(f, weights=self.weights, metadata=json.dumps(metadata))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            info = json.loads(str(data["metadata"]))
            if (
                info["schema"] != "phase3f-fixed-experience-v1"
                or info["patterns"] != PATTERNS.tolist()
                or info["radix"] != RADIX
                or info["gamma"] != 1.0
                or info["bootstrap"] != "frozen_teacher_sampled_next_action"
                or info["resume"] != "episode_boundary_seed_plus_games"
            ):
                raise ValueError("Incompatible fixed-experience checkpoint")
            model = cls(Config(**info["config"]))
            w = data["weights"]
            if w.shape != model.weights.shape or w.dtype != np.float32:
                raise ValueError("Invalid fixed-experience table")
            if set(info["state"]) != set(model.state()):
                raise ValueError("Missing fixed-experience state")
            for k, v in info["state"].items():
                if k != "input_chain" and (type(v) is not int or v < 0):
                    raise ValueError("Invalid progress state")
                setattr(model, k, v)
            model.weights[:] = w
            model.check()
        return model
