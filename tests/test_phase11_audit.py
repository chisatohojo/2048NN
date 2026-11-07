"""Behavioral audit of the unmodified pinned SB3 DQN and the Phase 1 adapter."""

import numpy as np
import pytest
import torch
from stable_baselines3 import DQN
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.logger import configure

from learning_2048.env import Game2048Env
from learning_2048.training.config import TrainConfig
from learning_2048.training.observation import decode_board, encode_board
from learning_2048.training.runtime import configure_cpu
from learning_2048.training.wrappers import LearningWrapper


def model():
    configure_cpu(1)
    result = DQN(
        "MlpPolicy",
        LearningWrapper(TrainConfig(), training=True),
        learning_rate=0.0,
        buffer_size=8,
        policy_kwargs={"net_arch": []},
        device="cpu",
    )
    result.set_logger(configure(format_strings=[]))
    return result


def test_old_observation_action_indices_and_saved_inference_are_consistent(tmp_path):
    policy = model()
    env = LearningWrapper(TrainConfig())
    obs, _ = env.reset(seed=10000)
    np.testing.assert_array_equal(decode_board(obs), env.unwrapped._board)
    np.testing.assert_array_equal(encode_board(decode_board(obs)), obs)
    with torch.no_grad():
        policy.q_net.q_net[0].weight.zero_()
        policy.q_net.q_net[0].bias.copy_(torch.tensor([0.0, 1.0, 2.0, 3.0]))
    before = policy.q_net(torch.as_tensor(obs).unsqueeze(0)).detach()
    policy.save(tmp_path / "model.zip")
    restored = DQN.load(tmp_path / "model.zip", device="cpu")
    assert torch.equal(before, restored.q_net(torch.as_tensor(obs).unsqueeze(0)))
    assert int(policy.predict(obs, deterministic=True)[0]) == 3
    assert int(restored.predict(obs, deterministic=True)[0]) == 3
    # A single center tile goes up, right, down, left according to the declared index.
    for action, destination in enumerate((1, 7, 13, 4)):
        raw = Game2048Env()
        raw.reset(seed=1)
        raw._board = (0,) * 5 + (2,) + (0,) * 10
        raw._spawn_tile = lambda: None
        assert raw.step(action)[0][destination] == 2


def test_old_epsilon_explores_all_directions_and_greedy_uses_q(monkeypatch):
    policy = model()
    obs = encode_board((2,) + (0,) * 15)
    with torch.no_grad():
        policy.q_net.q_net[0].weight.zero_()
        policy.q_net.q_net[0].bias.copy_(torch.tensor([0.0, 1.0, 2.0, 3.0]))
    policy.exploration_rate = 1.0
    policy.action_space.seed(123)
    actions = [int(policy.predict(obs, deterministic=False)[0]) for _ in range(4000)]
    assert set(actions) == {0, 1, 2, 3}
    assert all(850 < actions.count(i) < 1150 for i in range(4))
    assert int(policy.predict(obs, deterministic=True)[0]) == 3
    policy._current_progress_remaining = 0.75
    policy._on_step()
    assert 0 <= policy.exploration_rate <= 1


def test_old_replay_and_td_target_use_true_terminal_flags_and_actual_next_obs(monkeypatch):
    policy = model()
    policy.set_logger(configure(format_strings=[]))
    replay = ReplayBuffer(8, policy.observation_space, policy.action_space, device="cpu")
    obs = encode_board((2,) + (0,) * 15)[None]
    next_obs = encode_board((0, 0, 0, 2) + (0,) * 12)[None]
    for timeout in (False, True):
        replay.add(
            obs,
            next_obs,
            np.array([1]),
            np.array([1.0]),
            np.array([True]),
            [{"TimeLimit.truncated": timeout}],
        )
    batch = replay._get_samples(np.array([0, 1]))
    np.testing.assert_array_equal(batch.next_observations.numpy(), np.repeat(next_obs, 2, axis=0))
    assert batch.dones.flatten().tolist() == [1.0, 0.0]
    with torch.no_grad():
        policy.q_net.q_net[0].weight.zero_()
        policy.q_net.q_net[0].bias.zero_()
        policy.q_net_target.q_net[0].weight.zero_()
        policy.q_net_target.q_net[0].bias.copy_(torch.tensor([10.0, 20.0, 30.0, 40.0]))
    policy.replay_buffer = replay
    monkeypatch.setattr(replay, "sample", lambda *args, **kwargs: batch)
    policy.train(1, batch_size=2)
    expected_loss = (0.5 + (1 + policy.gamma * 40 - 0.5)) / 2
    assert policy.logger.name_to_value["train/loss"] == pytest.approx(expected_loss)
    # Target remains frozen until its specified environment-step interval.
    policy._n_calls = policy.target_update_interval - 1
    policy._on_step()
    for actual, expected in zip(
        policy.q_net_target.parameters(), policy.q_net.parameters(), strict=True
    ):
        assert torch.equal(actual, expected)
