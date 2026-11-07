"""Small independent masked vanilla DQN; no SB3 internals are patched."""

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from learning_2048.training.config import TrainConfig
from learning_2048.training.runtime import restore_rng, rng_state
from learning_2048_phase11.legal import observation_mask


@dataclass(frozen=True)
class ExperimentConfig:
    train: TrainConfig
    validation_seeds: tuple[int, ...] = tuple(range(20000, 20020))

    def __post_init__(self):
        if (
            not self.validation_seeds
            or len(set(self.validation_seeds)) != len(self.validation_seeds)
            or any(type(s) is not int or not 20000 <= s < 30000 for s in self.validation_seeds)
        ):
            raise ValueError("Validation seeds must be unique and inside [20000, 30000)")
        if self.train.seed < 30_000_000:
            raise ValueError("Phase 1.1 training uses reserved seeds starting at 30000000")
        if self.train.total_timesteps > 100000:
            raise ValueError("Phase 1.1 run budget is at most 100000 steps")

    def to_dict(self):
        return {"train": self.train.to_dict(), "validation_seeds": list(self.validation_seeds)}

    @classmethod
    def from_dict(cls, data):
        return cls(TrainConfig(**data["train"]), tuple(data["validation_seeds"]))


def masked_action(q_values, mask, rng, epsilon=0.0):
    q_values, mask = np.asarray(q_values), np.asarray(mask)
    if (
        q_values.shape != (4,)
        or not np.isfinite(q_values).all()
        or mask.shape != (4,)
        or mask.dtype != bool
        or not mask.any()
        or not 0 <= epsilon <= 1
    ):
        raise ValueError("Expected finite Q values, a nonempty boolean mask and valid epsilon")
    if epsilon > 0 and rng.random() < epsilon:
        return int(rng.choice(np.flatnonzero(mask)))
    return int(np.argmax(np.where(mask, q_values, -np.inf)))


def td_targets(rewards, terminated, next_q, next_masks, gamma):
    """Truncation keeps bootstrap; true termination suppresses it. No illegal maxima."""
    if next_masks.dtype != torch.bool or next_q.shape != next_masks.shape:
        raise ValueError("Next Q and boolean masks must have equal shapes")
    if ((~next_masks.any(1)) & (~terminated.bool())).any():
        raise ValueError("A nonterminal next state must permit an action")
    maximum = next_q.masked_fill(~next_masks, -torch.inf).max(1).values
    maximum = torch.where(terminated.bool(), torch.zeros_like(maximum), maximum)
    return rewards + gamma * maximum


class Replay:
    def __init__(self, capacity, seed):
        self.capacity, self.size, self.position = capacity, 0, 0
        self.rng = np.random.default_rng(seed)
        self.arrays = {
            "observations": np.zeros((capacity, 16), dtype=np.float32),
            "next_observations": np.zeros((capacity, 16), dtype=np.float32),
            "actions": np.zeros(capacity, dtype=np.int64),
            "rewards": np.zeros(capacity, dtype=np.float32),
            "terminated": np.zeros(capacity, dtype=bool),
            "truncated": np.zeros(capacity, dtype=bool),
            "next_masks": np.zeros((capacity, 4), dtype=bool),
        }

    def add(self, obs, action, reward, next_obs, terminated, truncated):
        current_mask, next_mask = observation_mask(obs), observation_mask(next_obs)
        if type(action) is not int or not 0 <= action < 4 or not current_mask[action]:
            raise ValueError("Masked replay cannot store an illegal action")
        if not np.isfinite(reward) or (not terminated and not next_mask.any()):
            raise ValueError("Invalid transition reward or nonterminal next state")
        values = (obs, next_obs, action, reward, terminated, truncated, next_mask)
        for array, value in zip(self.arrays.values(), values, strict=True):
            array[self.position] = value
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, size):
        if not self.size:
            raise ValueError("Cannot sample an empty replay")
        indices = self.rng.integers(self.size, size=size)
        return {key: torch.as_tensor(value[indices]) for key, value in self.arrays.items()}

    def state(self):
        return {
            "arrays": self.arrays,
            "size": self.size,
            "position": self.position,
            "rng": self.rng.bit_generator.state,
        }

    def restore(self, state):
        self.arrays = state["arrays"]
        self.size, self.position = state["size"], state["position"]
        self.rng.bit_generator.state = state["rng"]


class MaskedDQN:
    def __init__(self, config: ExperimentConfig):
        self.config = config
        cfg = config.train
        torch.manual_seed(cfg.seed)
        sizes = (16, *cfg.hidden_sizes, 4)
        layers = []
        for i in range(len(sizes) - 1):
            layers.append(nn.Linear(sizes[i], sizes[i + 1]))
            if i < len(sizes) - 2:
                layers.append(nn.ReLU())
        self.online = nn.Sequential(*layers)
        self.target = deepcopy(self.online).requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=cfg.learning_rate)
        self.rng = np.random.default_rng(cfg.seed)
        self.replay = Replay(cfg.buffer_size, cfg.seed + 1)
        self.steps = self.updates = 0
        self.best_score = None
        self.best_path = None

    def q_values(self, observation):
        observation_mask(observation)  # Inference validates the exact same encoding as training.
        with torch.no_grad():
            return self.online(torch.as_tensor(observation).unsqueeze(0)).numpy()[0]

    def epsilon(self):
        cfg = self.config.train
        fraction = min(self.steps / (cfg.total_timesteps * cfg.exploration_fraction), 1.0)
        return 1.0 + fraction * (cfg.exploration_final_eps - 1.0)

    def act(self, obs, *, deterministic=False):
        epsilon = (
            0.0
            if deterministic
            else (1.0 if self.steps < self.config.train.learning_starts else self.epsilon())
        )
        return masked_action(self.q_values(obs), observation_mask(obs), self.rng, epsilon)

    def update(self):
        cfg = self.config.train
        data = self.replay.sample(cfg.batch_size)
        with torch.no_grad():
            targets = td_targets(
                data["rewards"],
                data["terminated"],
                self.target(data["next_observations"]),
                data["next_masks"],
                cfg.gamma,
            )
        current = self.online(data["observations"]).gather(1, data["actions"][:, None]).squeeze(1)
        loss = nn.functional.smooth_l1_loss(current, targets)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite DQN loss")
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
        self.optimizer.step()
        self.updates += 1
        return {
            "loss": loss.item(),
            "td_mean": (targets - current).detach().mean().item(),
            "q_mean": current.detach().mean().item(),
            "target_mean": targets.mean().item(),
        }

    def observe(self, obs, action, reward, next_obs, terminated, truncated):
        self.replay.add(obs, action, reward, next_obs, terminated, truncated)
        self.steps += 1
        cfg = self.config.train
        # Same target-copy-before-gradient order as SB3's environment-step callback.
        if self.steps % cfg.target_update_interval == 0:
            self.target.load_state_dict(self.online.state_dict())
        if self.steps > cfg.learning_starts and self.steps % cfg.train_freq == 0:
            return self.update()
        return None

    def save(self, path: Path, env=None, observation=None):
        if path.exists():
            raise FileExistsError(path)
        state = {
            "schema_version": 1,
            "config": self.config.to_dict(),
            "online": self.online.state_dict(),
            "target": self.target.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "steps": self.steps,
            "updates": self.updates,
            "rng": self.rng.bit_generator.state,
            "global_rng": rng_state(),
            "replay": self.replay.state(),
            "best_score": self.best_score,
            "best_path": self.best_path,
            "environment": env.snapshot() if env is not None else None,
            "observation": observation,
        }
        with path.open("xb") as handle:
            torch.save(state, handle)

    @classmethod
    def load(cls, path: Path, *, resume=False):
        # Local trusted artifacts contain Python/NumPy RNG and replay state.
        state = torch.load(path, map_location="cpu", weights_only=False)
        if state["schema_version"] != 1:
            raise ValueError("Unsupported masked checkpoint schema")
        model = cls(ExperimentConfig.from_dict(state["config"]))
        model.online.load_state_dict(state["online"])
        model.target.load_state_dict(state["target"])
        model.steps, model.updates = state["steps"], state["updates"]
        model.best_score, model.best_path = state["best_score"], state["best_path"]
        if resume:
            model.optimizer.load_state_dict(state["optimizer"])
            model.rng.bit_generator.state = state["rng"]
            model.replay.restore(state["replay"])
            restore_rng(state["global_rng"])
        return model, state
