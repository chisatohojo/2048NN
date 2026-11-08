"""Paired B/C/D exposure with fixed evaluations, safety limits and immutable checkpoints."""

import hashlib
import json
import traceback
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

from learning_2048.training.config import TrainConfig
from learning_2048.training.runtime import append_json, configure_cpu, write_json
from learning_2048.training.wrappers import LearningWrapper
from learning_2048_phase11.diagnostics import rollout
from learning_2048_phase12.model import ControlledDQN, weight_hash
from learning_2048_phase12.protocol import ControlledConfig, ResourceGuard, provenance
from learning_2048_phase12.statistics import episode_metrics


def paired_run(train: TrainConfig, validation_seeds, checkpoints, output: Path, *, limits=None):
    if output.exists():
        raise FileExistsError(output)
    if checkpoints[0] != 0 or checkpoints[-1] != train.total_timesteps:
        raise ValueError("Checkpoints must cover initialization through the fixed horizon")
    configure_cpu(train.torch_threads)
    output.mkdir(parents=True)
    started = perf_counter()
    guard = ResourceGuard(**(limits or {}))
    write_json(
        output / "protocol.json",
        {
            "train": train.to_dict(),
            "checkpoints": checkpoints,
            "validation_seeds": list(validation_seeds),
            "runtime": provenance(),
        },
    )
    envs = {}
    try:
        cfg = ControlledConfig(train, tuple(validation_seeds))
        models = {
            "C": ControlledDQN(cfg),
            "D": ControlledDQN(replace(cfg, frozen=True)),
            "B": ControlledDQN(replace(cfg, frozen=True)),
        }
        initial_state = models["C"].online.state_dict()
        for key in ("B", "D"):
            models[key].online.load_state_dict(initial_state)
            models[key].target.load_state_dict(initial_state)
        initial_hash = weight_hash(models["C"])
        if len({weight_hash(m) for m in models.values()}) != 1:
            raise AssertionError("All arms must start from exactly identical weights")
        write_json(
            output / "initialization.json",
            {
                "online_sha256": initial_hash,
                "all_three_initial_weights_identical": True,
                "seed": train.seed,
            },
        )
        observations = {}
        arm_seconds = {"C": 0.0, "D": 0.0}
        for role in ("C", "D"):
            envs[role] = LearningWrapper(train, training=True)
            observations[role] = envs[role].reset()[0]
        evaluations = []
        best_step, best_score = 0, -np.inf

        def evaluate_at(step):
            nonlocal best_step, best_score
            records = {}
            for role in ("A", "B", "C", "D"):
                guard.check()
                model = None if role == "A" else models[role]
                before = weight_hash(model) if model is not None else None
                records[role] = rollout(
                    model,
                    train,
                    list(validation_seeds),
                    mode="legal_random" if role == "A" else "masked",
                )
                records[role]["metrics"] = episode_metrics(records[role])
                if model is not None and weight_hash(model) != before:
                    raise AssertionError("Evaluation changed network weights")
                guard.check()
            if records["B"]["episodes"] != records["D"]["episodes"]:
                raise AssertionError(
                    "Frozen exposure must give exactly the untrained greedy policy"
                )
            if any(records[r]["summary"]["invalid_moves"] for r in records):
                raise AssertionError("An evaluation policy selected an ineffective action")
            score = records["C"]["metrics"]["mean_score"]
            if score > best_score:
                best_score, best_step = score, step
            for role in ("C", "D"):
                checkpoint = output / f"{role}-{step:09d}.pt"
                models[role].save(checkpoint, envs[role], observations[role])
                write_json(
                    checkpoint.with_suffix(".json"),
                    {
                        "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                        "weights_sha256": weight_hash(models[role]),
                        "step": step,
                        "frozen": models[role].config.frozen,
                        "optimizer_updates": models[role].updates,
                    },
                )
            write_json(output / f"validation-{step:09d}.json", records)
            evaluations.append(
                {
                    "step": step,
                    "mean_scores": {
                        role: record["metrics"]["mean_score"] for role, record in records.items()
                    },
                }
            )
            append_json(output / "events.jsonl", {"event": "evaluation", **evaluations[-1]})
            print(
                f"seed={train.seed} step={step} B={records['B']['metrics']['mean_score']:.2f} "
                f"C={score:.2f} D={records['D']['metrics']['mean_score']:.2f}",
                flush=True,
            )

        evaluate_at(0)
        for step in range(1, train.total_timesteps + 1):
            for role in ("C", "D"):
                tick = perf_counter()
                model, env = models[role], envs[role]
                obs = observations[role]
                action = model.act(obs)
                next_obs, reward, terminated, truncated, info = env.step(action)
                if not info["moved"]:
                    raise AssertionError("Masked training/control selected an ineffective action")
                update = model.observe(obs, action, reward, next_obs, terminated, truncated)
                observations[role] = next_obs
                if terminated or truncated:
                    append_json(
                        output / f"{role}-episodes.jsonl", {"step": step, **info["episode_metrics"]}
                    )
                    observations[role] = env.reset()[0]
                if update is not None:
                    append_json(
                        output / f"{role}-updates.jsonl",
                        {
                            "step": step,
                            "epsilon": model.epsilon(),
                            "optimizer_updates": model.updates,
                            **update,
                        },
                    )
                arm_seconds[role] += perf_counter() - tick
            if step % 100 == 0:
                guard.check()
                if weight_hash(models["D"]) != initial_hash:
                    raise AssertionError("Disabled-update control changed weights")
            if step in checkpoints:
                evaluate_at(step)
            elif step % 5000 == 0:
                print(f"seed={train.seed} progress={step}/{train.total_timesteps}", flush=True)
        if models["D"].updates != 0 or models["D"].optimizer.state:
            raise AssertionError("Frozen optimizer must have no update state")
        result = {
            "seed": train.seed,
            "steps_per_arm": train.total_timesteps,
            "C_optimizer_updates": models["C"].updates,
            "D_optimizer_updates": models["D"].updates,
            "initial_weight_sha256": initial_hash,
            "D_final_weight_sha256": weight_hash(models["D"]),
            "C_final_weight_sha256": weight_hash(models["C"]),
            "validation_selected_step": best_step,
            "validation_selected_score": best_score,
            "evaluations": evaluations,
            "interaction_update_seconds": arm_seconds,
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


def load_verified(path: Path):
    record = json.loads(path.with_suffix(".json").read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
        raise ValueError("Checkpoint integrity mismatch")
    model, state = ControlledDQN.load_checkpoint(path)
    if weight_hash(model) != record["weights_sha256"]:
        raise ValueError("Checkpoint weight hash mismatch")
    return model, state
