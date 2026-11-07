"""Gymnasium adapter for the original 2048 rules (no policy or reward shaping)."""

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from gymnasium.error import ResetNeeded

from learning_2048.rules import Board, move, moves_available


class Game2048Env(gym.Env[np.ndarray, int]):
    metadata = {"render_modes": ["ansi"], "render_fps": 4}

    def __init__(self, render_mode: str | None = None, *, terminate_on_win: bool = True):
        if render_mode not in (None, "ansi"):
            raise ValueError("render_mode must be None or 'ansi'")
        self.render_mode = render_mode
        self.terminate_on_win = terminate_on_win
        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Box(
            low=0, high=np.iinfo(np.int64).max, shape=(16,), dtype=np.int64
        )
        self._board: Board = (0,) * 16
        self.score = 0
        self.won = False
        self._ended = True

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if options:
            raise ValueError("No reset options are supported")
        super().reset(seed=seed)
        self._board = (0,) * 16
        self.score = 0
        self.won = False
        self._ended = False
        self._spawn_tile()
        self._spawn_tile()
        return self._observation(), self._info(False)

    def _spawn_tile(self) -> None:
        # Original enumerates cells in x-major order and draws value before position.
        empty = [r * 4 + c for c in range(4) for r in range(4) if not self._board[r * 4 + c]]
        if empty:
            value = 2 if self.np_random.random() < 0.9 else 4
            index = empty[int(self.np_random.random() * len(empty))]
            board = list(self._board)
            board[index] = value
            self._board = tuple(board)

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self._ended:
            raise ResetNeeded("Call reset() before stepping a new or terminated episode")
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action!r}")
        self._board, reward, moved = move(self._board, int(action))
        self.score += reward
        if moved:
            self.won = self.won or 2048 in self._board
            self._spawn_tile()
        self._ended = not moves_available(self._board) or (self.terminate_on_win and self.won)
        return self._observation(), float(reward), self._ended, False, self._info(moved)

    def _observation(self) -> np.ndarray:
        return np.array(self._board, dtype=np.int64)

    def _info(self, moved: bool) -> dict[str, Any]:
        return {
            "score": self.score,
            "max_tile": max(self._board),
            "won": self.won,
            "moved": moved,
            "game_over": not moves_available(self._board),
        }

    def render(self) -> str | None:
        if self.render_mode == "ansi":
            return "\n".join(
                " ".join(f"{v:6d}" for v in self._board[r * 4 : r * 4 + 4]) for r in range(4)
            )
        return None
