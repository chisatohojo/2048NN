"""Bounded training runs, validation-based selection and failure-preserving logs."""

import json
import traceback
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import psutil
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

from learning_2048.training.checkpoint import (
    CheckpointDQN,
    load_checkpoint,
    point_to,
    resolve_checkpoint,
    save_checkpoint,
)
from learning_2048.training.config import TrainConfig
from learning_2048.training.evaluation import evaluate_policy
from learning_2048.training.runtime import append_json, configure_cpu, provenance, write_json
from learning_2048.training.wrappers import LearningWrapper


class PlannedPause(Exception):
    """Stop only at a complete post-update checkpoint, preserving the planned horizon."""


class EpisodeLog(BaseCallback):
    def __init__(self, path: Path):
        super().__init__()
        self.path = path
        self.episodes = self.wins = 0

    def _on_step(self):
        for info in self.locals["infos"]:
            if "episode_metrics" in info:
                self.episodes += 1
                self.wins += info["episode_metrics"]["won"]
                append_json(
                    self.path,
                    {
                        "timesteps": self.num_timesteps,
                        **info["episode_metrics"],
                        "achievement_2048_rate_so_far": self.wins / self.episodes,
                    },
                )
        return True


def train_run(
    config: TrainConfig, output: Path, *, resume: Path | None = None, stop_at: int | None = None
):
    if output.exists():
        raise FileExistsError(f"Run directory already exists: {output}")
    if stop_at is not None and (
        stop_at <= config.learning_starts
        or stop_at >= config.total_timesteps
        or stop_at % config.train_freq
    ):
        raise ValueError("stop_at must be an aligned update boundary inside the learning horizon")
    configure_cpu(config.torch_threads)
    output.mkdir(parents=True)
    started = perf_counter()
    write_json(output / "config.json", config.to_dict())
    write_json(output / "runtime.json", provenance())
    append_json(
        output / "events.jsonl", {"event": "started", "resume": str(resume) if resume else None}
    )
    model = None
    try:
        selection = {"best_score": None, "best_checkpoint": None, "last_eval_step": 0}
        if resume is None:
            vec = DummyVecEnv([lambda: LearningWrapper(config, training=True)])
            model = CheckpointDQN(
                "MlpPolicy",
                vec,
                seed=config.seed,
                device="cpu",
                verbose=0,
                learning_rate=config.learning_rate,
                buffer_size=config.buffer_size,
                learning_starts=config.learning_starts,
                batch_size=config.batch_size,
                gamma=config.gamma,
                train_freq=config.train_freq,
                gradient_steps=1,
                target_update_interval=config.target_update_interval,
                exploration_fraction=config.exploration_fraction,
                exploration_final_eps=config.exploration_final_eps,
                policy_kwargs={"net_arch": list(config.hidden_sizes)},
            )
        else:
            model, saved_config, state = load_checkpoint(resume, resume=True)
            if (
                replace(saved_config, total_timesteps=config.total_timesteps) != config
                or config.total_timesteps < saved_config.total_timesteps
            ):
                raise ValueError("Resume config can only extend the saved training horizon")
            if config.total_timesteps != saved_config.total_timesteps:
                append_json(
                    output / "events.jsonl",
                    {
                        "event": "horizon_extended",
                        "from": saved_config.total_timesteps,
                        "to": config.total_timesteps,
                    },
                )
            selection = state["selection"]
            if model.num_timesteps >= config.total_timesteps:
                raise ValueError(
                    "Checkpoint already reached its planned horizon; use a new experiment"
                )
            if stop_at is not None and stop_at <= model.num_timesteps:
                raise ValueError("stop_at must be after the restored timestep")
            parent_best = selection["best_checkpoint"]
            if parent_best:
                point_to(output, "best", Path(parent_best))

        def checkpoint_and_validate():
            step = model.num_timesteps
            due = step % config.eval_freq == 0 or step == config.total_timesteps or step == stop_at
            if not due:
                return
            evaluation = evaluate_policy(model, config, split="validation")
            append_json(
                output / "validation.jsonl",
                {
                    "timesteps": step,
                    "gradient_updates": model._n_updates,
                    "exploration_rate": model.exploration_rate,
                    "train_loss": model.logger.name_to_value.get("train/loss"),
                    **evaluation,
                },
            )
            score = evaluation["summary"]["mean_score"]
            improved = selection["best_score"] is None or score > selection["best_score"]
            checkpoint_path = output / "checkpoints" / f"step-{step:09d}"
            if improved:
                selection["best_score"] = score
                selection["best_checkpoint"] = str(checkpoint_path.resolve())
            selection["last_eval_step"] = step
            checkpoint = save_checkpoint(model, config, output, selection)
            point_to(output, "latest", checkpoint)
            if improved:
                point_to(output, "best", checkpoint)
            append_json(
                output / "events.jsonl",
                {
                    "event": "checkpoint",
                    "timesteps": step,
                    "mean_score": score,
                    "is_best": improved,
                },
            )
            print(
                f"step={step} validation_mean_score={score:.2f} best={selection['best_score']:.2f}",
                flush=True,
            )
            if stop_at is not None and step >= stop_at:
                raise PlannedPause

        model.checkpoint_hook = checkpoint_and_validate
        initial_step = model.num_timesteps
        status = "completed"
        try:
            model.learn(
                total_timesteps=config.total_timesteps - initial_step,
                callback=EpisodeLog(output / "episodes.jsonl"),
                reset_num_timesteps=resume is None,
                log_interval=None,
            )
        except PlannedPause:
            status = "paused"
        info = psutil.Process().memory_info()
        episodes_path = output / "episodes.jsonl"
        episodes = (
            [json.loads(line) for line in episodes_path.read_text(encoding="utf-8").splitlines()]
            if episodes_path.exists()
            else []
        )
        training_metrics = (
            {
                "completed_episodes": len(episodes),
                "mean_score": sum(e["score"] for e in episodes) / len(episodes),
                "max_tile": max(e["max_tile"] for e in episodes),
                "achievement_2048_rate": sum(e["won"] for e in episodes) / len(episodes),
                "mean_length": sum(e["length"] for e in episodes) / len(episodes),
                "mean_learning_return": sum(e["learning_return"] for e in episodes) / len(episodes),
                "truncated_episodes": sum(e["truncated"] for e in episodes),
            }
            if episodes_path.exists() and episodes
            else {"completed_episodes": 0}
        )
        result = {
            "status": status,
            "timesteps": model.num_timesteps,
            "invocation_steps": model.num_timesteps - initial_step,
            "elapsed_seconds": perf_counter() - started,
            "process_peak_memory_bytes": getattr(info, "peak_wset", info.rss),
            "memory_metric": "peak_wset" if hasattr(info, "peak_wset") else "current_rss",
            "torch_threads": config.torch_threads,
            "torch_interop_threads": 1,
            "best_validation_mean_score": selection["best_score"],
            "latest_checkpoint": str(resolve_checkpoint(output / "latest.json")),
            "best_checkpoint": str(resolve_checkpoint(output / "best.json")),
            "training_metrics": training_metrics,
        }
        write_json(output / "summary.json", result)
        append_json(output / "events.jsonl", {"event": status, **result})
        print(json.dumps(result, indent=2), flush=True)
        return result
    except BaseException:
        append_json(
            output / "events.jsonl",
            {
                "event": "failed",
                "traceback": traceback.format_exc(),
                "elapsed_seconds": perf_counter() - started,
            },
        )
        raise
    finally:
        if model is not None and model.get_env() is not None:
            model.get_env().close()
