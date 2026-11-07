from dataclasses import replace

import numpy as np
import pytest
import torch
from test_rules import DEAD_BOARD

from learning_2048.env import Game2048Env
from learning_2048.training.config import TrainConfig
from learning_2048.training.observation import encode_board
from learning_2048.training.runtime import configure_cpu
from learning_2048.training.wrappers import LearningWrapper
from learning_2048_phase11.agent import (
    ExperimentConfig,
    MaskedDQN,
    Replay,
    masked_action,
    td_targets,
)
from learning_2048_phase11.legal import legal_actions, observation_mask


def config():
    return ExperimentConfig(
        TrainConfig(
            seed=30_000_000,
            total_timesteps=64,
            eval_freq=32,
            learning_starts=8,
            batch_size=8,
            buffer_size=128,
            hidden_sizes=(16,),
            torch_threads=1,
        )
    )


def test_legal_mask_matches_actual_game_in_all_directions_without_rng_consumption():
    rng = np.random.default_rng(71)
    for board in rng.choice([0, 2, 4, 8, 16], size=(200, 16)):
        mask = legal_actions(board)
        for action in range(4):
            env = Game2048Env()
            env.reset(seed=73)
            env._board = tuple(int(v) for v in board)
            assert bool(mask[action]) == env.step(action)[4]["moved"]
    assert not legal_actions(DEAD_BOARD).any()
    assert legal_actions((2,) + (0,) * 15).tolist() == [False, True, True, False]


def test_epsilon_and_greedy_exclude_illegal_actions_even_when_q_is_larger():
    rng = np.random.default_rng(123)
    q, mask = np.array([999, 1, 2, 999]), np.array([False, True, True, False])
    assert masked_action(q, mask, rng) == 2
    actions = [masked_action(q, mask, rng, epsilon=1.0) for _ in range(10000)]
    assert set(actions) == {1, 2}
    assert 4800 < actions.count(1) < 5200
    with pytest.raises(ValueError):
        masked_action(q, np.zeros(4, dtype=bool), rng)


def test_td_target_masks_next_actions_and_distinguishes_termination_from_truncation():
    rewards = torch.tensor([1.0, 1.0, 1.0])
    terminated = torch.tensor([False, False, True])  # Second transition is a timeout.
    q = torch.tensor([[3.0, 999, 5, 999]] * 3)
    masks = torch.tensor([[True, False, True, False], [True, False, True, False], [False] * 4])
    actual = td_targets(rewards, terminated, q, masks, 0.9)
    torch.testing.assert_close(actual, torch.tensor([5.5, 5.5, 1.0]))
    with pytest.raises(ValueError):
        td_targets(rewards, torch.zeros(3, dtype=bool), q, masks, 0.9)


def test_replay_keeps_actual_next_state_masks_and_both_end_flags():
    replay = Replay(4, 123)
    obs = encode_board((2,) + (0,) * 15)
    next_obs = encode_board((0, 0, 0, 2) + (0,) * 12)
    replay.add(obs, 1, 0.0, next_obs, False, True)
    np.testing.assert_array_equal(replay.arrays["next_observations"][0], next_obs)
    np.testing.assert_array_equal(replay.arrays["next_masks"][0], observation_mask(next_obs))
    assert replay.arrays["truncated"][0] and not replay.arrays["terminated"][0]
    with pytest.raises(ValueError):
        replay.add(obs, 0, 0.0, next_obs, False, False)
    # Wrapping preserves the most recent transitions and RNG restoration.
    for i in range(7):
        replay.add(obs, 1, float(i), next_obs, False, False)
    assert replay.size == 4 and replay.position == 0
    assert sorted(replay.arrays["rewards"].tolist()) == [3, 4, 5, 6]


def advance(model, env, obs, steps):
    for _ in range(steps):
        action = model.act(obs)
        next_obs, reward, terminated, truncated, info = env.step(action)
        assert info["moved"]
        model.observe(obs, action, reward, next_obs, terminated, truncated)
        obs = env.reset()[0] if terminated or truncated else next_obs
    return obs


def test_masked_save_resume_matches_uninterrupted_weights_replay_and_predictions(tmp_path):
    configure_cpu(1)
    cfg = config()
    a = MaskedDQN(cfg)
    env_a = LearningWrapper(cfg.train, training=True)
    obs = advance(a, env_a, env_a.reset()[0], 32)
    a.save(tmp_path / "half.pt", env_a, obs)
    advance(a, env_a, obs, 32)
    b, state = MaskedDQN.load(tmp_path / "half.pt", resume=True)
    env_b = LearningWrapper(cfg.train, training=True)
    env_b.restore(state["environment"])
    advance(b, env_b, state["observation"], 32)
    for name, value in a.online.state_dict().items():
        assert torch.equal(value, b.online.state_dict()[name])
    assert env_a.snapshot() == env_b.snapshot()
    for key, values in a.replay.arrays.items():
        np.testing.assert_array_equal(values, b.replay.arrays[key])
    b.save(tmp_path / "done.pt")
    loaded, _ = MaskedDQN.load(tmp_path / "done.pt")
    observation = encode_board((2,) + (0,) * 15)
    np.testing.assert_array_equal(a.q_values(observation), loaded.q_values(observation))
    assert a.act(observation, deterministic=True) == loaded.act(observation, deterministic=True)
    with pytest.raises(FileExistsError):
        b.save(tmp_path / "done.pt")


def test_new_validation_and_budget_are_separate_from_historical_final_seeds():
    cfg = config()
    assert not set(cfg.validation_seeds).intersection(range(100))
    with pytest.raises(ValueError):
        ExperimentConfig(cfg.train, (0, 1))
    with pytest.raises(ValueError):
        ExperimentConfig(replace(cfg.train, total_timesteps=100004))


def test_masked_target_is_frozen_between_copy_boundaries_and_copied_before_update():
    configure_cpu(1)
    cfg = config()
    cfg = ExperimentConfig(replace(cfg.train, target_update_interval=16))
    model = MaskedDQN(cfg)
    env = LearningWrapper(cfg.train, training=True)
    initial = {key: value.clone() for key, value in model.target.state_dict().items()}
    obs = advance(model, env, env.reset()[0], 15)
    assert all(torch.equal(value, initial[key]) for key, value in model.target.state_dict().items())
    before = {key: value.clone() for key, value in model.online.state_dict().items()}
    assert any(not torch.equal(value, initial[key]) for key, value in before.items())
    advance(model, env, obs, 1)
    assert all(torch.equal(value, before[key]) for key, value in model.target.state_dict().items())
