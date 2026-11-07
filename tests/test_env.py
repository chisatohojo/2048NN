from copy import deepcopy

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.error import ResetNeeded
from gymnasium.utils.env_checker import check_env
from test_rules import DEAD_BOARD

import learning_2048  # noqa: F401 - registers environment
from learning_2048.env import Game2048Env
from learning_2048.rules import Action, move


def set_board(env, board):
    env.reset(seed=0)
    env._board = tuple(board)


def test_gymnasium_contract_and_registration():
    with gym.make("Learning2048-v0") as checked:
        check_env(checked.unwrapped)
    with gym.make("Learning2048-v0", render_mode="ansi") as env:
        observation, info = env.reset(seed=42)
        assert observation.shape == (16,)
        assert observation.dtype == np.int64
        assert env.observation_space.contains(observation)
        assert info["score"] == 0
        assert isinstance(env.render(), str)
        observation[:] = 2048
        assert env.unwrapped._board != tuple(observation)


def test_reset_starts_with_two_tiles():
    for seed in range(100):
        obs, info = Game2048Env().reset(seed=seed)
        assert np.count_nonzero(obs) == 2
        assert set(obs) <= {0, 2, 4}
        assert info == {
            "score": 0,
            "max_tile": int(max(obs)),
            "won": False,
            "moved": False,
            "game_over": False,
        }


def test_invalid_move_consumes_no_randomness_and_adds_no_tile():
    env = Game2048Env()
    set_board(env, (2,) + (0,) * 15)
    state = deepcopy(env.np_random.bit_generator.state)
    obs, reward, terminated, truncated, info = env.step(Action.LEFT)
    assert tuple(obs) == (2,) + (0,) * 15
    assert reward == 0 and not info["moved"]
    assert not terminated and not truncated
    assert env.np_random.bit_generator.state == state
    assert info["score"] == 0


def test_valid_move_adds_exactly_one_tile_and_reward_is_merge_score():
    env = Game2048Env()
    board = (2, 2, 4, 4) + (0,) * 12
    set_board(env, board)
    expected, _, _ = move(board, Action.LEFT)
    obs, reward, _, _, info = env.step(Action.LEFT)
    changed = [i for i, (a, b) in enumerate(zip(expected, obs, strict=True)) if a != b]
    assert len(changed) == 1
    index = changed[0]
    assert expected[index] == 0 and obs[index] in (2, 4)
    assert reward == info["score"] == 12


class ScriptedRandom:
    def __init__(self, values):
        self.values = iter(values)

    def random(self):
        return next(self.values)


@pytest.mark.parametrize(
    ("value_draw", "expected"), [(0.0, 2), (0.899999, 2), (0.9, 4), (0.999, 4)]
)
def test_spawn_probability_boundary_and_original_cell_order(value_draw, expected):
    env = Game2048Env()
    env._np_random = ScriptedRandom([value_draw, 0.25])
    env._spawn_tile()
    assert env._board[1] == expected  # 5th empty cell: x=1,y=0 in x-major enumeration
    assert sum(env._board) == expected


def test_spawn_distribution():
    env = Game2048Env()
    env.reset(seed=2026)
    twos = 0
    positions = np.zeros(16, dtype=int)
    for _ in range(16000):
        env._board = (0,) * 16
        env._spawn_tile()
        index = next(i for i, value in enumerate(env._board) if value)
        positions[index] += 1
        twos += env._board[index] == 2
    assert 0.88 < twos / 16000 < 0.92
    assert all(850 < count < 1150 for count in positions)


def test_full_board_spawning_is_noop_without_rng_draws():
    env = Game2048Env()
    env._board = DEAD_BOARD
    env._np_random = ScriptedRandom([])
    env._spawn_tile()
    assert env._board == DEAD_BOARD


def test_termination_checked_after_spawning():
    env = Game2048Env()
    # Slide the first row left, then spawn 4 in the last empty cell: no moves remain.
    board = (0, 2, 4, 2) + DEAD_BOARD[4:]
    set_board(env, board)
    env._np_random = ScriptedRandom([0.99, 0.0])
    obs, _, terminated, truncated, info = env.step(Action.LEFT)
    assert tuple(obs) == DEAD_BOARD
    assert terminated and info["game_over"] and not truncated
    with pytest.raises(ResetNeeded):
        env.step(Action.LEFT)


@pytest.mark.parametrize("terminate_on_win", [True, False])
def test_2048_win_and_continuation(terminate_on_win):
    env = Game2048Env(terminate_on_win=terminate_on_win)
    set_board(env, (1024, 1024) + (0,) * 14)
    obs, reward, terminated, truncated, info = env.step(Action.LEFT)
    assert obs[0] == 2048 and reward == 2048 and info["won"]
    assert terminated == terminate_on_win
    assert not truncated and not info["game_over"]
    if not terminate_on_win:
        assert env.step(Action.RIGHT)[4]["won"]


def test_seed_reproducibility_for_complete_action_stream():
    a, b = Game2048Env(), Game2048Env()
    np.testing.assert_array_equal(a.reset(seed=123)[0], b.reset(seed=123)[0])
    rng = np.random.default_rng(77)
    for _ in range(1000):
        action = int(rng.integers(4))
        result_a, result_b = a.step(action), b.step(action)
        np.testing.assert_array_equal(result_a[0], result_b[0])
        assert result_a[1:] == result_b[1:]
        if result_a[2]:
            break
    else:
        pytest.fail("Expected random episode to finish")


@pytest.mark.parametrize("action", [-1, 4, 1.5, "left", None])
def test_rejects_invalid_actions_without_mutation(action):
    env = Game2048Env()
    env.reset(seed=2)
    board = env._board
    with pytest.raises(ValueError):
        env.step(action)
    assert env._board == board


def test_lifecycle_and_time_limit():
    env = Game2048Env()
    with pytest.raises(ResetNeeded):
        env.step(0)
    wrapped = gym.wrappers.TimeLimit(env, max_episode_steps=1)
    wrapped.reset(seed=42)
    assert wrapped.step(0)[3]
    with pytest.raises(ValueError):
        env.reset(options={"unsupported": True})
    with pytest.raises(ValueError):
        Game2048Env(render_mode="human")
