"""Exactly 500k new learning executions; the ten-game gate is the actual first segment."""

import json
import tempfile
import traceback
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np

from learning_2048_phase3a.experiment import save_record, snapshot, weight_hash
from learning_2048_phase3a.model import load_extended
from learning_2048_phase14.model import Config, NTuple
from learning_2048_phase14.protocol import Guard, sha, write_json


def segment(model, folder, end, plan, *, evaluation):
    start = model.games
    if (start, end) not in ((0, 10), (10, 50000), (0, 50000), (50000, 100000)):
        raise ValueError("Only the registered learning segments are allowed")
    path = folder / f"game-{end:06d}.npz"
    if path.exists():
        raise FileExistsError(path)
    parent = sha(folder / f"game-{start:06d}.npz") if start else weight_hash(model)
    guard = Guard(plan)
    started = perf_counter()
    train_seconds = 0.0
    initial_steps = model.steps
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        delete=False,
        dir=folder,
        prefix=f"episodes-{start:06d}-{end:06d}-",
        suffix=".jsonl",
    ) as log:
        try:
            for game in range(start + 1, end + 1):
                tick = perf_counter()
                record = model.episode(model.config.seed + model.games, learning=True)
                train_seconds += perf_counter() - tick
                record.pop("actions")
                record["training_game"] = game
                log.write(json.dumps(record, allow_nan=False) + "\n")
                if game % 100 == 0 or game == end:
                    log.flush()
                    guard.check()
                    if not np.isfinite(model.weights).all():
                        raise FloatingPointError("Nonfinite weights")
                if game % 10000 == 0:
                    print(f"seed={model.config.seed} progress={game}/{end}", flush=True)
            if evaluation:
                seeds = list(range(plan["validation_seeds"][0], plan["validation_seeds"][1] + 1))
                snapshot(model, folder, seeds, parent)
            else:
                save_record(model, path, parent_sha256=parent)
            guard.check()
            write_json(
                folder / f"segment-{start:06d}-{end:06d}.json",
                {
                    "seed": model.config.seed,
                    "start_games": start,
                    "end_games": end,
                    "games": end - start,
                    "steps": model.steps - initial_steps,
                    "training_seconds": train_seconds,
                    "wall_seconds": perf_counter() - started,
                    "peak_rss_bytes": guard.peak,
                    "log": Path(log.name).as_posix(),
                },
            )
        except BaseException:
            log.write(
                json.dumps(
                    {
                        "event": "aborted",
                        "traceback": traceback.format_exc(),
                        "completed_games": model.games,
                        "training_seconds": train_seconds,
                    }
                )
                + "\n"
            )
            log.flush()
            raise


def smoke(root, plan):
    seed = plan["new_training_seeds"][0]
    folder = root / f"seed-{seed}"
    folder.mkdir()
    model = NTuple(Config(seed=seed))
    zero_hash = weight_hash(model)
    write_json(
        folder / "initialization.json",
        {
            "zero_weights": not model.weights.any(),
            "weight_sha256": zero_hash,
            "config": asdict(model.config),
        },
    )
    segment(model, folder, 10, plan, evaluation=False)
    restored = load_extended(folder / "game-000010.npz")
    np.testing.assert_array_equal(model.weights, restored.weights)
    if (model.config, model.games, model.steps, model.updates) != (
        restored.config,
        restored.games,
        restored.steps,
        restored.updates,
    ):
        raise AssertionError("Learning state did not round-trip")
    write_json(
        root / "smoke-gate.json",
        {
            "passed": True,
            "counted_learning_games": 10,
            "seed": seed,
            "weight_sha256": weight_hash(restored),
            "next_game_seed": seed + restored.games,
            "next_policy_seed": seed + restored.games + 2**40,
            "state_roundtrip_identical": True,
            "note": "No duplicate learning control: these ten games are continued by main training",
        },
    )
    print("Ten-game smoke passed; included in the 500000-game budget", flush=True)


def train(root, plan):
    gate = json.loads((root / "smoke-gate.json").read_text())
    if not gate["passed"] or gate["counted_learning_games"] != 10:
        raise ValueError("Matching successful first-ten-game gate required")
    # Do not replay partial attempts: that could exceed the learning-execution budget.
    successful = {
        Path(json.loads(p.read_text())["log"]).resolve() for p in root.glob("seed-*/segment-*.json")
    }
    attempts = {p.resolve() for p in root.glob("seed-*/episodes-*.jsonl")}
    if attempts - successful:
        raise ValueError(
            "Partial/failed learning attempt retained; do not automatically replay beyond budget"
        )
    for index, seed in enumerate(plan["new_training_seeds"]):
        folder = root / f"seed-{seed}"
        folder.mkdir(exist_ok=True)
        if index == 0:
            model = load_extended(folder / "game-000010.npz")
            if weight_hash(model) != gate["weight_sha256"] or model.config.seed != gate["seed"]:
                raise ValueError("Smoke state changed")
        else:
            model = NTuple(Config(seed=seed))
            initial = folder / "initialization.json"
            if not initial.exists():
                write_json(
                    initial,
                    {
                        "zero_weights": not model.weights.any(),
                        "weight_sha256": weight_hash(model),
                        "config": asdict(model.config),
                    },
                )
        for end in (50000, 100000):
            path = folder / f"game-{end:06d}.npz"
            if path.exists():
                model = load_extended(path)
                start = 10 if index == 0 and end == 50000 else end - 50000
                if not (folder / f"segment-{start:06d}-{end:06d}.json").exists():
                    raise ValueError(
                        "Incomplete checkpoint bookkeeping; preserve artifacts and stop"
                    )
                continue
            if model.config != Config(seed=seed):
                raise ValueError("Training hyperparameters changed")
            used = sum(
                json.loads(p.read_text())["games"] for p in root.glob("seed-*/segment-*.json")
            )
            if used + end - model.games > plan["maximum_learning_executions"]:
                raise ValueError("Learning execution budget exhausted")
            segment(model, folder, end, plan, evaluation=True)
            model = load_extended(path)
