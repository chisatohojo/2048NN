"""Three mutually exclusive conditions with canonical replay and explicit input metadata."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from learning_2048.training.config import TrainConfig
from learning_2048.training.observation import decode_board, encode_board
from learning_2048.training.runtime import restore_rng
from learning_2048_phase11.agent import MaskedDQN
from learning_2048_phase11.legal import observation_mask

CONDITIONS = ("baseline", "log2", "double")


def encode(board, representation):
    if representation not in ("baseline", "log2"):
        raise ValueError("Unknown observation representation")
    return encode_board(board) * (16 if representation == "log2" else 1)


def decode(observation, representation):
    if representation not in ("baseline", "log2"):
        raise ValueError("Unknown observation representation")
    return decode_board(np.asarray(observation) / (16 if representation == "log2" else 1))


@dataclass(frozen=True)
class StudyConfig:
    train: TrainConfig
    condition: str

    def __post_init__(self):
        if self.condition not in CONDITIONS:
            raise ValueError(
                "Only baseline, log2, or double; combining log2 and Double is forbidden"
            )
        if (
            not 700_000_000 <= self.train.seed <= 1_200_000_000
            or self.train.total_timesteps > 100000
        ):
            raise ValueError("Use reserved Phase 1.3 training seeds and at most 100000 steps")

    @property
    def scale(self):
        return 16 if self.condition == "log2" else 1

    def to_dict(self):
        return {
            "train": self.train.to_dict(),
            "condition": self.condition,
            "public_input": "canonical_log2_div16",
            "network_input_scale": self.scale,
            "algorithm": "double_dqn" if self.condition == "double" else "dqn",
        }

    @classmethod
    def from_dict(cls, data):
        if "condition" not in data:
            raise ValueError("Not a Phase 1.3 checkpoint; use its original loader")
        cfg = cls(TrainConfig(**data["train"]), data["condition"])
        if cfg.to_dict() != data:
            raise ValueError("Checkpoint observation/algorithm metadata mismatch")
        return cfg


def targets(rewards, terminated, target_q, masks, gamma, *, online_q=None):
    if masks.dtype != torch.bool or target_q.shape != masks.shape:
        raise ValueError("Expected matching Q arrays and boolean legal masks")
    ended = terminated.bool()
    if ((~masks.any(1)) & (~ended)).any():
        raise ValueError("A nonterminal next state must have a legal action")
    if online_q is None:
        future = target_q.masked_fill(~masks, -torch.inf).max(1).values
    else:
        if online_q.shape != target_q.shape:
            raise ValueError("Online and target Q shapes differ")
        action = online_q.masked_fill(~masks, -torch.inf).argmax(1)
        future = target_q.gather(1, action[:, None]).squeeze(1)
    # Terminal empty masks do not produce -inf * 0 or NaN.
    future = torch.where(ended, torch.zeros_like(future), future)
    return rewards + gamma * future


class StudyDQN(MaskedDQN):
    def q_values(self, observation):
        # Public API always accepts the old canonical encoding; adapter is saved explicitly.
        observation_mask(observation)
        with torch.no_grad():
            return self.online(
                torch.as_tensor(observation).unsqueeze(0) * self.config.scale
            ).numpy()[0]

    def update(self):
        cfg = self.config.train
        data = self.replay.sample(cfg.batch_size)
        next_input = data["next_observations"] * self.config.scale
        with torch.no_grad():
            target_q = self.target(next_input)
            online_q = self.online(next_input) if self.config.condition == "double" else None
            desired = targets(
                data["rewards"],
                data["terminated"],
                target_q,
                data["next_masks"],
                cfg.gamma,
                online_q=online_q,
            )
        all_q = self.online(data["observations"] * self.config.scale)
        if not torch.isfinite(all_q).all() or not torch.isfinite(target_q).all():
            raise FloatingPointError("Nonfinite Q values")
        current = all_q.gather(1, data["actions"][:, None]).squeeze(1)
        td = desired - current
        loss = torch.nn.functional.smooth_l1_loss(current, desired)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite learning loss")
        self.optimizer.zero_grad()
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.online.parameters(), 10.0, error_if_nonfinite=True
        )
        after_norm = torch.stack(
            [p.grad.detach().norm() for p in self.online.parameters() if p.grad is not None]
        ).norm()
        self.optimizer.step()
        self.updates += 1
        return {
            "loss": loss.item(),
            "td_mean": td.detach().mean().item(),
            "td_std": td.detach().std(unbiased=False).item(),
            "td_abs_max": td.detach().abs().max().item(),
            "q_mean": all_q.detach().mean().item(),
            "q_min": all_q.detach().min().item(),
            "q_max": all_q.detach().max().item(),
            "target_mean": desired.mean().item(),
            "gradient_norm_before_clip": grad_norm.item(),
            "gradient_norm_after_clip": after_norm.item(),
            "nonfinite": False,
        }

    @classmethod
    def load_checkpoint(cls, path: Path, *, expected_condition=None, resume=False):
        state = torch.load(path, map_location="cpu", weights_only=False)
        if state["schema_version"] != 1:
            raise ValueError("Unsupported checkpoint schema")
        cfg = StudyConfig.from_dict(state["config"])
        if expected_condition is not None and cfg.condition != expected_condition:
            raise ValueError("Checkpoint condition/representation mismatch")
        model = cls(cfg)
        model.online.load_state_dict(state["online"])
        model.target.load_state_dict(state["target"])
        model.steps, model.updates = state["steps"], state["updates"]
        model.best_score, model.best_path = state["best_score"], state["best_path"]
        if resume:
            model.optimizer.load_state_dict(state["optimizer"])
            model.replay.restore(state["replay"])
            model.rng.bit_generator.state = state["rng"]
            restore_rng(state["global_rng"])
        return model, state
