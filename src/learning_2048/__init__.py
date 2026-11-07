"""2048 research components; importing this package registers the Gymnasium environment."""

from gymnasium.envs.registration import register

from learning_2048.env import Game2048Env

register(id="Learning2048-v0", entry_point="learning_2048.env:Game2048Env")

__all__ = ["Game2048Env"]
