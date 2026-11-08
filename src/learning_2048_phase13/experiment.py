"""Three one-factor conditions with shared initialization and bounded sequential CPU execution."""

import hashlib
import json
import traceback
from pathlib import Path
from time import perf_counter

import numpy as np

from learning_2048.training.config import TrainConfig
from learning_2048.training.runtime import append_json, configure_cpu, write_json
from learning_2048.training.wrappers import LearningWrapper
from learning_2048_phase11.diagnostics import rollout
from learning_2048_phase12.model import weight_hash
from learning_2048_phase12.protocol import ResourceGuard
from learning_2048_phase12.statistics import episode_metrics
from learning_2048_phase13.model import CONDITIONS, StudyConfig, StudyDQN
from learning_2048_phase13.protocol import provenance


def run_group(train: TrainConfig, seeds, checkpoints, output: Path, *, limits=None):
    if output.exists():
        raise FileExistsError(output)
    if checkpoints[0] != 0 or checkpoints[-1] != train.total_timesteps:
        raise ValueError("Evaluation schedule must include initial and final states")
    configure_cpu(train.torch_threads)
    output.mkdir(parents=True)
    guard = ResourceGuard(**(limits or {"seconds": 600}))
    started = perf_counter()
    write_json(
        output / "protocol.json",
        {
            "train": train.to_dict(),
            "seeds": list(seeds),
            "checkpoints": checkpoints,
            "runtime": provenance(),
        },
    )
    envs = {}
    try:
        models = {condition: StudyDQN(StudyConfig(train, condition)) for condition in CONDITIONS}
        initial = models["baseline"].online.state_dict()
        for model in models.values():
            model.online.load_state_dict(initial)
            model.target.load_state_dict(initial)
        hashes = {condition: weight_hash(m) for condition, m in models.items()}
        if len(set(hashes.values())) != 1:
            raise AssertionError("Initial weights differ between conditions")
        write_json(output / "initialization.json", hashes)
        observations, seconds = {}, {name: 0.0 for name in CONDITIONS}
        for name in CONDITIONS:
            envs[name] = LearningWrapper(train, training=True)
            observations[name] = envs[name].reset()[0]
        best = {name: {"step": 0, "score": -np.inf} for name in CONDITIONS}
        history = []

        def evaluate_at(step):
            records = {}
            for name in CONDITIONS:
                guard.check()
                model = models[name]
                before = weight_hash(model)
                records[name] = rollout(model, train, list(seeds), mode="masked")
                records[name]["metrics"] = episode_metrics(records[name])
                records[name]["training_steps"] = model.steps
                records[name]["optimizer_updates"] = model.updates
                if weight_hash(model) != before:
                    raise AssertionError("Evaluation changed model weights")
                if records[name]["summary"]["invalid_moves"]:
                    raise AssertionError("Illegal action selected")
                score = records[name]["metrics"]["mean_score"]
                if score > best[name]["score"]:
                    best[name] = {"step": step, "score": score}
                path = output / f"{name}-{step:09d}.pt"
                model.save(path, envs[name], observations[name])
                write_json(
                    path.with_suffix(".json"),
                    {
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "condition": name,
                        "weights_sha256": before,
                        "steps": step,
                        "updates": model.updates,
                    },
                )
                guard.check()
            if step == 0 and records["baseline"]["episodes"] != records["double"]["episodes"]:
                raise AssertionError("Baseline and Double must have identical initial policy")
            write_json(output / f"validation-{step:09d}.json", records)
            values = {name: record["metrics"]["mean_score"] for name, record in records.items()}
            history.append({"step": step, "means": values})
            append_json(output / "events.jsonl", {"event": "evaluation", **history[-1]})
            print(
                f"seed={train.seed} step={step} "
                + " ".join(f"{k}={v:.2f}" for k, v in values.items()),
                flush=True,
            )

        evaluate_at(0)
        for step in range(1, train.total_timesteps + 1):
            for name, model in models.items():
                tick = perf_counter()
                env, obs = envs[name], observations[name]
                action = model.act(obs)
                next_obs, reward, terminated, truncated, info = env.step(action)
                if not info["moved"]:
                    raise AssertionError("Masked training selected an ineffective action")
                update = model.observe(obs, action, reward, next_obs, terminated, truncated)
                observations[name] = next_obs
                if update is not None:
                    append_json(
                        output / f"{name}-updates.jsonl",
                        {
                            "step": step,
                            "updates": model.updates,
                            "epsilon": model.epsilon(),
                            **update,
                        },
                    )
                if terminated or truncated:
                    append_json(
                        output / f"{name}-episodes.jsonl", {"step": step, **info["episode_metrics"]}
                    )
                    observations[name] = env.reset()[0]
                seconds[name] += perf_counter() - tick
            if step % 100 == 0:
                guard.check()
            if step == train.learning_starts:
                reference = models["baseline"].replay.arrays
                for name in ("log2", "double"):
                    for key, value in reference.items():
                        np.testing.assert_array_equal(value, models[name].replay.arrays[key])
                append_json(
                    output / "events.jsonl", {"event": "warmup_replay_identical", "step": step}
                )
            if step in checkpoints:
                evaluate_at(step)
            elif step % 5000 == 0:
                print(f"seed={train.seed} progress={step}/{train.total_timesteps}", flush=True)
        result = {
            "seed": train.seed,
            "steps_per_condition": train.total_timesteps,
            "updates": {name: m.updates for name, m in models.items()},
            "initial_weights": hashes,
            "best": best,
            "history": history,
            "interaction_update_seconds": seconds,
            "wall_seconds": perf_counter() - started,
            "peak_rss_bytes": guard.peak,
        }
        write_json(output / "summary.json", result)
        append_json(output / "events.jsonl", {"event": "completed", **result})
        return result
    except BaseException:
        append_json(
            output / "events.jsonl",
            {
                "event": "aborted",
                "traceback": traceback.format_exc(),
                "wall_seconds": perf_counter() - started,
            },
        )
        raise
    finally:
        for env in envs.values():
            env.close()


def load_verified(path: Path, *, expected_condition=None):
    record = json.loads(path.with_suffix(".json").read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
        raise ValueError("Checkpoint integrity mismatch")
    model, state = StudyDQN.load_checkpoint(path, expected_condition=expected_condition)
    if weight_hash(model) != record["weights_sha256"]:
        raise ValueError("Checkpoint weights mismatch")
    return model, state
