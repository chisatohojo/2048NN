"""Self-contained bonus-aware policy; no reward input is needed for inference."""

import hashlib
import json
from dataclasses import asdict, dataclass

import numpy as np

from learning_2048_phase3d import kernel
from learning_2048_phase14 import kernel as old
from learning_2048_phase14.mechanics import PATTERNS, RADIX, line_tables, ranks
from learning_2048_phase14.model import Config as BaseConfig
from learning_2048_phase14.model import NTuple


@dataclass(frozen=True)
class Config(BaseConfig):
    bonus: int = 4096

    def __post_init__(self):
        super().__post_init__()
        if type(self.bonus) is not int or self.bonus not in (0, 4096):
            raise ValueError("Only the fixed 0/4096 reward conditions are supported")


def rollout(model, seed, *, bonus=0, learning=False, diagnostics=True):
    config = model.config
    chance = np.random.default_rng(seed).random((config.max_steps + 2, 2))
    policy = np.random.default_rng(seed + 2**40).random(config.max_steps)
    result = kernel.play(
        model.weights, *line_tables(), chance, policy, config.alpha, bonus, learning, diagnostics
    )
    (
        score,
        maximum,
        length,
        terminated,
        won,
        td_abs,
        actions,
        extra,
        events,
        first,
        opportunities,
        declined,
        strict,
        gap,
        sum_value,
        max_value,
        max_q,
        merge_max,
    ) = result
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
        "learning_reward": score + extra,
        "bonus_reward": extra,
        "bonus_events": events,
        "first_1024_step": None if first < 0 else first,
        "win_opportunity_steps": opportunities,
        "declined_win_steps": declined,
        "strict_declines": strict,
        "max_decline_q_gap": gap,
        "sum_abs_afterstate_value": sum_value,
        "max_abs_afterstate_value": max_value,
        "max_abs_selected_q": max_q,
        "max_merge_reward": merge_max,
    }


class BonusTuple(NTuple):
    def __init__(self, config=None):
        super().__init__(config if config is not None else Config())
        self.learning_reward_sum = self.game_score_sum = self.bonus_sum = self.bonus_events = 0

    def action_values(self, board):
        board = ranks(board)
        boards, gains, legal = old.candidates(board, *line_tables())
        return kernel.values(self.weights, board, boards, gains, legal, self.config.bonus)

    def episode(self, seed, *, learning=False, random_policy=False, diagnostics=False):
        if type(seed) is not int or seed < 0 or random_policy:
            raise ValueError("Valid seeded greedy episodes only")
        if learning and (seed != self.config.seed + self.games or self.games >= 50000):
            raise ValueError("Consume next reserved game, at most 50k")
        record = rollout(
            self, seed, bonus=self.config.bonus, learning=learning, diagnostics=diagnostics
        )
        if learning:
            self.games += 1
            self.steps += record["length"]
            self.updates += record["length"]
            self.learning_reward_sum += record["learning_reward"]
            self.game_score_sum += record["score"]
            self.bonus_sum += record["bonus_reward"]
            self.bonus_events += record["bonus_events"]
        return record

    def save(self, path):
        if (
            not np.isfinite(self.weights).all()
            or np.max(np.abs(self.weights)) > kernel.WEIGHT_LIMIT
        ):
            raise FloatingPointError("Nonfinite or extreme weights")
        info = {
            "schema": "phase3d-first-win4096-v1",
            "config": asdict(self.config),
            "patterns": PATTERNS.tolist(),
            "radix": RADIX,
            "gamma": 1.0,
            "tie_rule": "uniform_exact_max_pcg64_seed_plus_2pow40",
            "resume": "episode_boundary_seed_plus_games; paid resets; stop first win",
            "state": {
                k: getattr(self, k)
                for k in (
                    "games",
                    "steps",
                    "updates",
                    "learning_reward_sum",
                    "game_score_sum",
                    "bonus_sum",
                    "bonus_events",
                )
            },
        }
        with path.open("xb") as stream:
            np.savez_compressed(stream, weights=self.weights, metadata=json.dumps(info))
        return hashlib.sha256(path.read_bytes()).hexdigest()

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            info = json.loads(str(data["metadata"]))
            if (
                info["schema"] != "phase3d-first-win4096-v1"
                or info["patterns"] != PATTERNS.tolist()
                or info["radix"] != RADIX
                or info["gamma"] != 1.0
                or info["tie_rule"] != "uniform_exact_max_pcg64_seed_plus_2pow40"
                or info["resume"] != "episode_boundary_seed_plus_games; paid resets; stop first win"
            ):
                raise ValueError("Incompatible bonus checkpoint")
            model = cls(Config(**info["config"]))
            w = data["weights"]
            if w.shape != model.weights.shape or w.dtype != np.float32:
                raise ValueError("Invalid table representation")
            if not np.isfinite(w).all() or np.max(np.abs(w)) > kernel.WEIGHT_LIMIT:
                raise FloatingPointError("Nonfinite or extreme saved weights")
            model.weights[:] = w
            if set(info["state"]) != {
                "games",
                "steps",
                "updates",
                "learning_reward_sum",
                "game_score_sum",
                "bonus_sum",
                "bonus_events",
            }:
                raise ValueError("Missing progress state")
            for key, value in info["state"].items():
                if key not in model.__dict__ or type(value) is not int or value < 0:
                    raise ValueError("Invalid progress state")
                setattr(model, key, value)
            if (
                model.games > 50000
                or model.steps != model.updates
                or model.learning_reward_sum != model.game_score_sum + model.bonus_sum
                or model.bonus_sum != model.config.bonus * model.bonus_events
                or model.bonus_events > model.games
            ):
                raise ValueError("Inconsistent bonus progress")
        return model


def load_policy(path):
    """Legacy files keep their original class and policy; no fabricated reward ledger."""
    with np.load(path, allow_pickle=False) as data:
        schema = json.loads(str(data["metadata"]))["schema"]
    if schema == "phase3d-first-win4096-v1":
        return BonusTuple.load(path)
    if schema == 1:
        from learning_2048_phase3a.model import load_extended

        side = path.with_name(path.name.replace("game-", "checkpoint-")).with_suffix(".json")
        if side.exists() and json.loads(side.read_text()).get("format") == "phase3a-extension-v1":
            return load_extended(path)
        return NTuple.load(path)
    raise ValueError("Unsupported policy schema")
