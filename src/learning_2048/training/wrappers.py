"""Training adaptation only: observation, reward accounting, limits and episode seeds."""

from copy import deepcopy

import gymnasium as gym
import numpy as np
from gymnasium.error import ResetNeeded

from learning_2048.env import Game2048Env
from learning_2048.training.config import TRAIN_SEED_MAX, TrainConfig
from learning_2048.training.observation import EXPONENT_SCALE, MAX_EXPONENT, encode_board


class LearningWrapper(gym.Wrapper):
    def __init__(self, config: TrainConfig, *, training: bool = False):
        super().__init__(Game2048Env())
        self.config = config
        self.training = training
        self.observation_space = gym.spaces.Box(
            0, MAX_EXPONENT / EXPONENT_SCALE, shape=(16,), dtype=np.float32
        )
        self.episode_index = 0
        self.episode_seed = None
        self.steps = self.invalid_streak = self.invalid_moves = 0
        self.raw_return = self.learning_return = 0.0
        self.needs_reset = True

    def reset(self, *, seed=None, options=None):
        if self.training:
            if seed is not None and seed != self.config.seed + self.episode_index:
                raise ValueError("Training reset cannot override the reserved episode seed stream")
            seed = self.config.seed + self.episode_index
            if seed > TRAIN_SEED_MAX:
                raise ValueError("Training seed stream exhausted")
        elif seed is None:
            raise ValueError("Evaluation reset requires an explicit seed")
        obs, info = self.env.reset(seed=seed, options=options)
        self.episode_seed = seed
        self.episode_index += 1
        self.steps = self.invalid_streak = self.invalid_moves = 0
        self.raw_return = self.learning_return = 0.0
        self.needs_reset = False
        return encode_board(obs), {**info, "episode_seed": seed}

    def step(self, action):
        if self.needs_reset:
            raise ResetNeeded("Reset required after termination or truncation")
        obs, raw_reward, terminated, truncated, info = self.env.step(action)
        self.steps += 1
        self.invalid_moves += not info["moved"]
        self.invalid_streak = 0 if info["moved"] else self.invalid_streak + 1
        reward = raw_reward * self.config.reward_scale
        if not info["moved"]:
            reward += self.config.invalid_penalty
        self.raw_return += raw_reward
        self.learning_return += reward
        reason = None
        if not terminated:
            if self.invalid_streak >= self.config.max_invalid_streak:
                truncated, reason = True, "invalid_streak"
            elif self.steps >= self.config.max_episode_steps:
                truncated, reason = True, "step_limit"
        self.needs_reset = terminated or truncated
        info = {
            **info,
            "raw_reward": raw_reward,
            "learning_reward": reward,
            "episode_seed": self.episode_seed,
            "truncation_reason": reason,
        }
        if self.needs_reset:
            info["episode_metrics"] = {
                "seed": self.episode_seed,
                "score": info["score"],
                "max_tile": info["max_tile"],
                "won": info["won"],
                "length": self.steps,
                "invalid_moves": self.invalid_moves,
                "raw_return": self.raw_return,
                "learning_return": self.learning_return,
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "truncation_reason": reason,
            }
        return encode_board(obs), float(reward), terminated, truncated, info

    def snapshot(self):
        base = self.unwrapped
        return deepcopy(
            {
                "wrapper": {
                    name: getattr(self, name)
                    for name in (
                        "episode_index",
                        "episode_seed",
                        "steps",
                        "invalid_streak",
                        "invalid_moves",
                        "raw_return",
                        "learning_return",
                        "needs_reset",
                    )
                },
                "base": {
                    "board": base._board,
                    "score": base.score,
                    "won": base.won,
                    "ended": base._ended,
                    "rng": base.np_random.bit_generator.state,
                },
                "action_rng": self.action_space.np_random.bit_generator.state,
            }
        )

    def restore(self, state):
        state = deepcopy(state)
        for name, value in state["wrapper"].items():
            setattr(self, name, value)
        base = self.unwrapped
        base._board = tuple(state["base"]["board"])
        base.score, base.won, base._ended = (
            state["base"][key] for key in ("score", "won", "ended")
        )
        base.np_random.bit_generator.state = state["base"]["rng"]
        self.action_space.np_random.bit_generator.state = state["action_rng"]
