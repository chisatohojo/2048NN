"""Bounded training and common-seed evaluation, with immutable checkpoint selection."""

import json
import tempfile
import traceback
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np

from learning_2048_phase14.model import Config, NTuple
from learning_2048_phase14.protocol import Guard, provenance, sha, write_json


def evaluate(model, seeds, *, random_policy=False):
    before = model.weights.copy()
    episodes = []
    for seed in seeds:
        record = model.episode(seed, random_policy=random_policy)
        actions = record.pop("actions")
        record["action_counts"] = np.bincount(actions, minlength=4).tolist()
        episodes.append(record)
    if not np.array_equal(before, model.weights):
        raise AssertionError("Evaluation modified weights")
    return episodes


def snapshot(model, folder, seeds):
    game = model.games
    model_path = folder / f"game-{game:06d}.npz"
    checksum = model.save(model_path)
    episodes = evaluate(model, seeds)
    record = {
        "games": game,
        "steps": model.steps,
        "updates": model.updates,
        "model_sha256": checksum,
        "model_bytes": model_path.stat().st_size,
        "raw_weight_bytes": model.weights.nbytes,
        "episodes": episodes,
    }
    write_json(folder / f"checkpoint-{game:06d}.json", record)
    scores = [e["score"] for e in episodes]
    print(
        f"seed={model.config.seed} games={game} mean={np.mean(scores):.2f} "
        f"win={np.mean([e['won'] for e in episodes]):.1%}",
        flush=True,
    )
    return record


def load_verified(path):
    record = json.loads(
        path.with_name(path.name.replace("game-", "checkpoint-")).with_suffix(".json").read_text()
    )
    if record["model_sha256"] != sha(path):
        raise ValueError("Checkpoint checksum differs")
    model = NTuple.load(path)
    if (
        model.games != record["games"]
        or model.steps != record["steps"]
        or model.updates != record["updates"]
    ):
        raise ValueError("Checkpoint progress differs")
    return model


def smoke(root, plan):
    folder = root / "smoke"
    folder.mkdir()
    # Compile before measuring throughput; compilation is recorded separately.
    tick = perf_counter()
    NTuple().episode(plan["smoke_evaluation_seeds"][0])
    compile_seconds = perf_counter() - tick
    model = NTuple(Config(seed=plan["smoke_seed"]))
    started = perf_counter()
    steps = 0
    for _ in range(50):
        steps += model.episode(model.config.seed + model.games, learning=True)["length"]
    path = folder / "halfway.npz"
    model.save(path)
    clone = NTuple.load(path)
    for _ in range(50):
        a = model.episode(model.config.seed + model.games, learning=True)
        b = clone.episode(clone.config.seed + clone.games, learning=True)
        if a != b:
            raise AssertionError("Resumed game trace differs")
        steps += a["length"]
    np.testing.assert_array_equal(model.weights, clone.weights)
    seconds = perf_counter() - started
    result = {
        "passed": True,
        "games": 100,
        "duplicate_resume_games": 50,
        "compile_and_table_seconds": compile_seconds,
        "wall_seconds": seconds,
        "measured_game_executions_per_second": 150 / seconds,
        "steps_in_primary_100_games": steps,
        "bit_exact_resume": True,
        "config": asdict(model.config),
        "runtime": provenance(),
        "estimate_seconds_250k_at_smoke_rate": 250000 * seconds / 150,
        "note": "Early short games understate cost; use 10k stage rate for extension estimate",
    }
    write_json(root / "smoke-gate.json", result)
    print(json.dumps(result, indent=2), flush=True)


def train_seed(root, plan, seed, until):
    folder = root / f"seed-{seed}"
    folder.mkdir(exist_ok=True)
    paths = sorted(folder.glob("game-*.npz"))
    model = load_verified(paths[-1]) if paths else NTuple(Config(seed=seed))
    if model.config != Config(seed=seed):
        raise ValueError("Resume settings differ")
    start = model.games
    if start >= until:
        raise ValueError("Requested endpoint already exists; do not overwrite")
    seeds = list(range(plan["validation_seeds"][0], plan["validation_seeds"][1] + 1))
    guard = Guard(plan)
    started = perf_counter()
    training_seconds = 0.0
    start_steps = model.steps
    # Unique attempts preserve partial failure logs; model checkpoints are never overwritten.
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        delete=False,
        dir=folder,
        prefix=f"episodes-from-{start:06d}-",
        suffix=".jsonl",
    ) as log:
        try:
            if start == 0 and not paths:
                snapshot(model, folder, seeds)
            for game in range(start + 1, until + 1):
                tick = perf_counter()
                record = model.episode(model.config.seed + model.games, learning=True)
                training_seconds += perf_counter() - tick
                record.pop("actions")
                record["training_game"] = game
                log.write(json.dumps(record, allow_nan=False) + "\n")
                if game % 100 == 0:
                    log.flush()
                    guard.check()
                    if not np.isfinite(model.weights).all():
                        raise FloatingPointError("Nonfinite weights")
                if game in plan["checkpoints"]:
                    snapshot(model, folder, seeds)
                elif game % 1000 == 0:
                    print(f"seed={seed} progress={game}/{until}", flush=True)
            record = {
                "seed": seed,
                "start_games": start,
                "end_games": model.games,
                "games": model.games - start,
                "steps": model.steps - start_steps,
                "updates": model.steps - start_steps,
                "training_seconds": training_seconds,
                "wall_seconds": perf_counter() - started,
                "peak_rss_bytes": guard.peak,
                "episode_log": Path(log.name).as_posix(),
                "runtime": provenance(),
            }
            write_json(folder / f"segment-{start:06d}-{until:06d}.json", record)
            return record
        except BaseException:
            log.write(json.dumps({"event": "aborted", "traceback": traceback.format_exc()}) + "\n")
            log.flush()
            raise


def references(root, plan):
    folder = root / "references"
    folder.mkdir()
    seeds = list(range(plan["validation_seeds"][0], plan["validation_seeds"][1] + 1))
    model = NTuple()
    write_json(folder / "legal-random.json", evaluate(model, seeds, random_policy=True))
    write_json(folder / "zero-network.json", evaluate(model, seeds))
    from learning_2048.training.runtime import configure_cpu
    from learning_2048_phase11.diagnostics import rollout
    from learning_2048_phase13.experiment import load_verified as load_dqn

    configure_cpu(2)
    for seed in [700000000, 800000000, 900000000, 1000000000, 1100000000]:
        path = Path(f"runs/phase13/seed-{seed}/baseline-000100000.pt")
        before = sha(path)
        policy, _ = load_dqn(path, expected_condition="baseline")
        result = rollout(policy, policy.config.train, seeds, mode="masked")
        if sha(path) != before:
            raise AssertionError("Old DQN artifact changed")
        write_json(
            folder / f"dqn-{seed}.json",
            {"model": path.as_posix(), "sha256": before, "result": result},
        )
