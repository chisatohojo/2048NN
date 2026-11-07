"""Bounded masked training with independent validation and append-only experiment logs."""

import hashlib
import json
import traceback
from pathlib import Path
from time import perf_counter

import psutil

from learning_2048.training.runtime import append_json, configure_cpu, provenance, write_json
from learning_2048.training.wrappers import LearningWrapper
from learning_2048_phase11.agent import ExperimentConfig, MaskedDQN
from learning_2048_phase11.diagnostics import rollout


def research_provenance():
    root = Path(__file__).parent
    return {
        "phase1": provenance(),
        "research_source_sha256": {
            p.name: hashlib.sha256(p.read_text(encoding="utf-8").encode()).hexdigest()
            for p in sorted(root.glob("*.py"))
        },
    }


def train_masked(config: ExperimentConfig, output: Path):
    if output.exists():
        raise FileExistsError(output)
    configure_cpu(config.train.torch_threads)
    output.mkdir(parents=True)
    started = perf_counter()
    write_json(output / "config.json", config.to_dict())
    write_json(output / "runtime.json", research_provenance())
    append_json(output / "events.jsonl", {"event": "started"})
    env = LearningWrapper(config.train, training=True)
    try:
        model = MaskedDQN(config)
        observation, _ = env.reset()
        counts = [0] * 4
        latest_validation = None
        while model.steps < config.train.total_timesteps:
            action = model.act(observation)
            counts[action] += 1
            next_obs, reward, terminated, truncated, info = env.step(action)
            if not info["moved"]:
                raise AssertionError("A masked training action did not move the board")
            update = model.observe(observation, action, reward, next_obs, terminated, truncated)
            if update is not None:
                append_json(
                    output / "updates.jsonl",
                    {
                        "step": model.steps,
                        "epsilon": model.epsilon(),
                        "raw_reward": info["raw_reward"],
                        "learning_reward": reward,
                        **update,
                    },
                )
            observation = next_obs
            if terminated or truncated:
                append_json(
                    output / "episodes.jsonl",
                    {
                        "step": model.steps,
                        **info["episode_metrics"],
                        "effective_moves": env.steps - env.invalid_moves,
                        "action_counts": counts,
                    },
                )
                observation, _ = env.reset()
                counts = [0] * 4
            if (
                model.steps % config.train.eval_freq == 0
                or model.steps == config.train.total_timesteps
            ):
                latest_validation = rollout(
                    model, config.train, list(config.validation_seeds), mode="masked"
                )
                append_json(output / "validation.jsonl", {"step": model.steps, **latest_validation})
                score = latest_validation["summary"]["mean_score"]
                improved = model.best_score is None or score > model.best_score
                checkpoint = output / f"step-{model.steps:09d}.pt"
                if improved:
                    model.best_score = score
                    model.best_path = checkpoint.name
                model.save(checkpoint, env, observation)
                pointer = {
                    "model": checkpoint.name,
                    "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                }
                # Pointers are small replaceable references; checkpoint files remain immutable.
                for name in ["latest", "best"] if improved else ["latest"]:
                    temporary = output / f".{name}.tmp"
                    write_json(temporary, pointer)
                    temporary.replace(output / f"{name}.json")
                append_json(
                    output / "events.jsonl",
                    {"event": "checkpoint", "step": model.steps, "score": score, "best": improved},
                )
                print(
                    f"masked seed={config.train.seed} step={model.steps} validation={score:.2f}",
                    flush=True,
                )
        memory = psutil.Process().memory_info()
        summary = {
            "steps": model.steps,
            "updates": model.updates,
            "best_score": model.best_score,
            "best_path": model.best_path,
            "elapsed_seconds": perf_counter() - started,
            "peak_memory_bytes": getattr(memory, "peak_wset", memory.rss),
            "latest_validation": latest_validation["summary"],
        }
        write_json(output / "summary.json", summary)
        append_json(output / "events.jsonl", {"event": "completed", **summary})
        return summary
    except BaseException:
        append_json(
            output / "events.jsonl", {"event": "failed", "traceback": traceback.format_exc()}
        )
        raise
    finally:
        env.close()


def load_selected(pointer: Path):
    data = json.loads(pointer.read_text(encoding="utf-8"))
    path = pointer.parent / data["model"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != data["sha256"]:
        raise ValueError("Masked model integrity mismatch")
    return MaskedDQN.load(path)[0]
