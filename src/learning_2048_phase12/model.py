"""Identical masked DQN for learned and frozen arms; only optimizer updates differ."""

import hashlib
from pathlib import Path

import torch

from learning_2048.training.runtime import restore_rng
from learning_2048_phase11.agent import MaskedDQN, td_targets
from learning_2048_phase12.protocol import ControlledConfig


def weight_hash(model):
    digest = hashlib.sha256()
    for name, value in sorted(model.online.state_dict().items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


class ControlledDQN(MaskedDQN):
    def update(self):
        if not self.config.frozen:
            return super().update()
        # Same replay sampling and TD calculation; backward/optimizer.step are disabled.
        data = self.replay.sample(self.config.train.batch_size)
        with torch.no_grad():
            targets = td_targets(
                data["rewards"],
                data["terminated"],
                self.target(data["next_observations"]),
                data["next_masks"],
                self.config.train.gamma,
            )
            current = (
                self.online(data["observations"]).gather(1, data["actions"][:, None]).squeeze(1)
            )
            loss = torch.nn.functional.smooth_l1_loss(current, targets)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite loss in frozen control")
        return {
            "loss": loss.item(),
            "td_mean": (targets - current).mean().item(),
            "q_mean": current.mean().item(),
            "target_mean": targets.mean().item(),
        }

    @classmethod
    def load_checkpoint(cls, path: Path, *, resume=False):
        state = torch.load(path, map_location="cpu", weights_only=False)
        if state["schema_version"] != 1:
            raise ValueError("Unsupported controlled checkpoint")
        model = cls(ControlledConfig.from_dict(state["config"]))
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
