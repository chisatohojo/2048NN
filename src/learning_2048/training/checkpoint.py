"""Immutable post-update checkpoint bundles, verified before deserialization."""

import hashlib
import json
import os
import pickle
from copy import deepcopy
from pathlib import Path

from stable_baselines3 import DQN
from stable_baselines3.common.vec_env import DummyVecEnv

from learning_2048.training.config import TrainConfig
from learning_2048.training.runtime import provenance, restore_rng, rng_state, write_json
from learning_2048.training.wrappers import LearningWrapper


class CheckpointDQN(DQN):
    """Vanilla SB3 DQN with a hook after replay insertion AND gradient updates."""

    checkpoint_hook = None

    def train(self, gradient_steps, batch_size=100):
        super().train(gradient_steps, batch_size)
        if self.checkpoint_hook is not None:
            self.checkpoint_hook()

    def _excluded_save_params(self):
        return [*super()._excluded_save_params(), "checkpoint_hook"]


def point_to(run: Path, name: str, checkpoint: Path):
    target = run / f"{name}.json"
    temporary = run / f".{name}.json.tmp"
    write_json(temporary, {"checkpoint": os.path.relpath(checkpoint, run)})
    temporary.replace(target)


def resolve_checkpoint(path: Path) -> Path:
    if path.suffix == ".json":
        target = json.loads(path.read_text(encoding="utf-8"))["checkpoint"]
        path = path.parent / target
    return path.resolve()


def save_checkpoint(model, config: TrainConfig, run: Path, selection):
    checkpoint = run / "checkpoints" / f"step-{model.num_timesteps:09d}"
    checkpoint.mkdir(parents=True, exist_ok=False)
    model.save(checkpoint / "model.zip")
    model.save_replay_buffer(checkpoint / "replay.pkl")
    vec = model.get_env()
    state = {
        "rng": rng_state(),
        "wrapper": vec.envs[0].snapshot(),
        "vec": {
            key: deepcopy(getattr(vec, key))
            for key in (
                "buf_obs",
                "buf_dones",
                "buf_rews",
                "buf_infos",
                "reset_infos",
                "_seeds",
                "_options",
            )
        },
        "last_obs": deepcopy(model._last_obs),
        "last_episode_starts": deepcopy(model._last_episode_starts),
        "selection": deepcopy(selection),
    }
    with (checkpoint / "state.pkl").open("xb") as handle:
        pickle.dump(state, handle, protocol=pickle.HIGHEST_PROTOCOL)
    write_json(checkpoint / "config.json", config.to_dict())
    write_json(
        checkpoint / "manifest.json",
        {
            "schema_version": 1,
            "timesteps": model.num_timesteps,
            "runtime": provenance(),
            "files": {
                name: hashlib.sha256((checkpoint / name).read_bytes()).hexdigest()
                for name in ("model.zip", "replay.pkl", "state.pkl", "config.json")
            },
        },
    )
    return checkpoint


def inspect_checkpoint(path: Path):
    checkpoint = resolve_checkpoint(path)
    manifest = json.loads((checkpoint / "manifest.json").read_text(encoding="utf-8"))
    if manifest["schema_version"] != 1:
        raise ValueError("Unsupported checkpoint schema")
    for name in ("model.zip", "replay.pkl", "state.pkl", "config.json"):
        if hashlib.sha256((checkpoint / name).read_bytes()).hexdigest() != manifest["files"][name]:
            raise ValueError(f"Checkpoint integrity mismatch: {name}")
    return checkpoint, manifest, TrainConfig.load(checkpoint / "config.json")


def load_checkpoint(path: Path, *, resume: bool = False):
    checkpoint, manifest, config = inspect_checkpoint(path)
    if resume:
        current = provenance()
        for key in ("python", "packages", "source_sha256"):
            if manifest["runtime"][key] != current[key]:
                raise ValueError(f"Resume requires matching {key}")
        vec = DummyVecEnv([lambda: LearningWrapper(config, training=True)])
    else:
        vec = None
    model = CheckpointDQN.load(checkpoint / "model.zip", env=vec, device="cpu", force_reset=False)
    state = None
    if resume:
        model.load_replay_buffer(checkpoint / "replay.pkl")
        with (checkpoint / "state.pkl").open("rb") as handle:
            state = pickle.load(handle)
        vec.envs[0].restore(state["wrapper"])
        # SB3 load deserializes a separate action-space object and reseeds it.
        # Reconnect it to the restored environment's RNG, as in a fresh run.
        model.action_space = vec.action_space
        for key, value in state["vec"].items():
            setattr(vec, key, value)
        model._last_obs = state["last_obs"]
        model._last_episode_starts = state["last_episode_starts"]
        restore_rng(state["rng"])
    return model, config, state
