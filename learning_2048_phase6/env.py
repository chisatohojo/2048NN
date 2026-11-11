"""Gymnasium adapter for configurable stop targets, without changing game mechanics."""

import gymnasium as gym

from learning_2048.env import Game2048Env


class GoalEnv(gym.Wrapper):
    def __init__(self, goal=2048, max_steps=4000):
        if goal is not None and (type(goal) is not int or goal < 2048 or goal & (goal - 1)):
            raise ValueError("Goal must be a power of two >= 2048 or None")
        if type(max_steps) is not int or not 1 <= max_steps <= 100000:
            raise ValueError("Invalid step limit")
        super().__init__(Game2048Env(terminate_on_win=goal == 2048))
        self.goal, self.max_steps, self.steps = goal, max_steps, 0
        self.reached_2048 = False
        self.finished = False

    def reset(self, **kwargs):
        board, info = self.env.reset(**kwargs)
        self.steps = 0
        self.reached_2048 = self.finished = False
        return board, {**info, "reached_2048": False, "reason": None}

    def step(self, action):
        if self.finished:
            from gymnasium.error import ResetNeeded

            raise ResetNeeded("Reset before stepping a finished episode")
        board, reward, ended, _, info = self.env.step(action)
        self.steps += 1
        self.reached_2048 |= info["won"]
        target = self.goal is not None and info["max_tile"] >= self.goal
        terminated = bool(ended or target)
        truncated = self.steps >= self.max_steps and not terminated
        self.finished = terminated or truncated
        reason = "goal" if target else "game_over" if ended else "limit" if truncated else None
        return (
            board,
            reward,
            terminated,
            truncated,
            {
                **info,
                "reached_2048": self.reached_2048,
                "reason": reason,
            },
        )
