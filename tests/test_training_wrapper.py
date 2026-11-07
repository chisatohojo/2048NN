from dataclasses import replace

import numpy as np
import pytest
from gymnasium.error import ResetNeeded

from learning_2048.training.config import FINAL_SEEDS, VALIDATION_SEEDS, TrainConfig
from learning_2048.training.observation import decode_board, encode_board
from learning_2048.training.wrappers import LearningWrapper


def test_exact_encoding_all_representable_exponents():
    for exponent in range(1, 63):
        raw = np.array([0, 2, 4, 2048, 1 << exponent] + [0] * 11, dtype=np.int64)
        encoded = encode_board(raw)
        assert encoded.dtype == np.float32
        assert encoded[0] == 0 and encoded[1] == 1 / 16 and encoded[3] == 11 / 16
        np.testing.assert_array_equal(decode_board(encoded), raw)


@pytest.mark.parametrize(
    "board",
    [
        np.zeros(15, dtype=int),
        np.zeros((4, 4), dtype=int),
        [1] * 16,
        [-2] * 16,
        [3] * 16,
        [2.0] * 16,
        [True] * 16,
        np.full(16, 2**63, dtype=np.uint64),
        [float("nan")] * 16,
    ],
)
def test_reject_invalid_boards(board):
    with pytest.raises(ValueError):
        encode_board(board)


@pytest.mark.parametrize(
    "obs",
    [
        [0.1] * 16,
        [float("nan")] * 16,
        [float("inf")] * 16,
        [-0.0625] * 16,
        [4.0] * 16,
        [0.0] * 15,
        [0] * 16,
    ],
)
def test_reject_invalid_encoded_observations(obs):
    with pytest.raises(ValueError):
        decode_board(obs)


def test_reward_and_consecutive_noop_truncation_preserve_raw_game():
    cfg = TrainConfig(max_invalid_streak=2, reward_scale=0.5, invalid_penalty=-0.25)
    env = LearningWrapper(cfg)
    env.reset(seed=10000)
    env.unwrapped._board = (2, 2) + (0,) * 14
    _, reward, terminated, truncated, info = env.step(3)
    assert reward == 2 and info["raw_reward"] == 4 and info["score"] == 4
    # Inject a valid simple state to exercise no-op accounting without spawning.
    env.unwrapped._board = (4,) + (0,) * 15
    state = env.unwrapped.np_random.bit_generator.state
    _, reward, terminated, truncated, _ = env.step(3)
    assert reward == -0.25 and not terminated and not truncated
    _, reward, terminated, truncated, info = env.step(3)
    assert not terminated and truncated and reward == -0.25
    assert info["truncation_reason"] == "invalid_streak"
    assert info["score"] == 4 and info["episode_metrics"]["raw_return"] == 4
    assert info["episode_metrics"]["learning_return"] == 1.5
    assert env.unwrapped._board == (4,) + (0,) * 15
    assert env.unwrapped.np_random.bit_generator.state == state
    assert not env.unwrapped._ended
    with pytest.raises(ResetNeeded):
        env.step(3)


def test_limits_and_natural_terminal_are_distinct():
    env = LearningWrapper(TrainConfig(max_episode_steps=1))
    env.reset(seed=10000)
    assert env.step(0)[3]
    env.reset(seed=10000)
    env.unwrapped._board = (1024, 1024) + (0,) * 14
    _, _, terminated, truncated, info = env.step(3)
    assert terminated and not truncated and info["won"]
    assert info["truncation_reason"] is None


@pytest.mark.parametrize("action", [-1, 4, 1.5, None, "left"])
def test_wrapper_rejects_out_of_space_actions_without_advancing(action):
    env = LearningWrapper(TrainConfig())
    env.reset(seed=10000)
    board = env.unwrapped._board
    with pytest.raises(ValueError):
        env.step(action)
    assert env.steps == 0 and env.unwrapped._board == board


def test_training_seed_stream_is_disjoint_and_cannot_be_overridden():
    config = TrainConfig()
    env = LearningWrapper(config, training=True)
    seeds = [env.reset()[1]["episode_seed"] for _ in range(100)]
    assert seeds == list(range(config.seed, config.seed + 100))
    assert not set(seeds).intersection(FINAL_SEEDS + VALIDATION_SEEDS)
    with pytest.raises(ValueError):
        env.reset(seed=0)
    with pytest.raises(ValueError):
        replace(config, seed=FINAL_SEEDS[0])
    with pytest.raises(ValueError):
        replace(config, seed=VALIDATION_SEEDS[0])


@pytest.mark.parametrize(
    "override",
    [
        {"reward_scale": float("nan")},
        {"invalid_penalty": 1},
        {"max_invalid_streak": 0},
        {"total_timesteps": 1},
        {"torch_threads": 64},
        {"buffer_size": 10000000},
        {"seed": True},
        {"eval_freq": 1001},
    ],
)
def test_bad_configs_rejected(override):
    with pytest.raises(ValueError):
        TrainConfig(**override)


def test_wrapper_snapshot_round_trip_includes_rng_and_episode_progress():
    env = LearningWrapper(TrainConfig(), training=True)
    env.reset()
    env.step(1)
    snapshot = env.snapshot()
    expected = env.step(2)
    restored = LearningWrapper(TrainConfig(), training=True)
    restored.restore(snapshot)
    actual = restored.step(2)
    np.testing.assert_array_equal(actual[0], expected[0])
    assert actual[1:] == expected[1:]
