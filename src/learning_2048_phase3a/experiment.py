"""Continue the same NTuple object/methods, save new paths, validate episode-boundary resume."""

import hashlib
import json
import shutil
import tempfile
import traceback
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np

from learning_2048_phase3a.model import load_extended
from learning_2048_phase14.experiment import evaluate, load_verified
from learning_2048_phase14.model import Config
from learning_2048_phase14.protocol import Guard, sha, write_json


def weight_hash(model):
    return hashlib.sha256(model.weights.tobytes()).hexdigest()


def source_model(registration, seed):
    record = registration["sources"][str(seed)]
    path = Path(record["model"])
    if sha(path) != record["model_sha256"]:
        raise ValueError("Source model changed")
    model = load_verified(path)
    if model.games != 50000 or asdict(model.config) != record["expected_config"]:
        raise ValueError("Source progress/config differs")
    if model.config != Config(seed=seed):
        raise ValueError("Only the original hyperparameters are allowed")
    return model


def save_record(model, path, *, parent_sha256, episodes=None):
    checksum = model.save(path)
    record = {
        "format": "phase3a-extension-v1",
        "games": model.games,
        "steps": model.steps,
        "updates": model.updates,
        "model_sha256": checksum,
        "parent_sha256": parent_sha256,
        "weight_sha256": weight_hash(model),
        "config": asdict(model.config),
        "model_bytes": path.stat().st_size,
        "raw_weight_bytes": model.weights.nbytes,
    }
    if episodes is not None:
        record["episodes"] = episodes
    write_json(
        path.with_name(path.name.replace("game-", "checkpoint-")).with_suffix(".json"), record
    )
    return record


def smoke(root, plan, registration):
    folder = root / "smoke"
    folder.mkdir()
    results = {}
    started = perf_counter()
    for seed in plan["training_seeds"]:
        continuous, split = source_model(registration, seed), source_model(registration, seed)
        before = weight_hash(continuous)
        expected = []
        for i in range(plan["smoke_games_per_seed"]):
            if i == 5:
                path = folder / f"game-{seed}.npz"
                # Gate filenames identify the seed; progress is validated from metadata.
                save_record(
                    split, path, parent_sha256=registration["sources"][str(seed)]["model_sha256"]
                )
                split = load_extended(path)
            a = continuous.episode(seed + continuous.games, learning=True)
            b = split.episode(seed + split.games, learning=True)
            if a != b or weight_hash(continuous) != weight_hash(split):
                raise AssertionError("Resume differs from uninterrupted Phase 1.4 episodes")
            np.testing.assert_array_equal(continuous.weights, split.weights)
            if (
                continuous.config != split.config
                or continuous.steps != split.steps
                or continuous.updates != split.updates
                or continuous.games != split.games
            ):
                raise AssertionError("Restored learning state differs")
            expected.append(hashlib.sha256(json.dumps(a, sort_keys=True).encode()).hexdigest())
        results[str(seed)] = {
            "initial_weight_sha256": before,
            "final_weight_sha256": weight_hash(split),
            "final_games": split.games,
            "next_episode_seed": seed + split.games,
            "alpha": split.config.alpha,
            "episode_sha256": expected,
            "bit_exact_weights_actions_and_counters": True,
        }
    record = {
        "passed": True,
        "seeds": results,
        "wall_seconds": perf_counter() - started,
        "unique_training_games": 50,
        "executions_including_continuous_control": 100,
        "note": "Only a restore gate; main training restarts from preserved 50k sources",
    }
    write_json(root / "smoke-gate.json", record)
    print(
        json.dumps(
            {
                "resume_gate_passed": True,
                "seeds": len(results),
                "wall_seconds": record["wall_seconds"],
            }
        ),
        flush=True,
    )


def snapshot(model, folder, seeds, parent_sha):
    counters = (model.games, model.steps, model.updates)
    episodes = evaluate(model, seeds)
    if counters != (model.games, model.steps, model.updates):
        raise AssertionError("Validation changed model progress")
    path = folder / f"game-{model.games:06d}.npz"
    record = save_record(model, path, parent_sha256=parent_sha, episodes=episodes)
    print(
        f"seed={model.config.seed} games={model.games} "
        f"mean={np.mean([e['score'] for e in episodes]):.2f} "
        f"win={np.mean([e['won'] for e in episodes]):.1%}",
        flush=True,
    )
    return record


def ensure_baseline(root, plan, registration, seed, seeds):
    folder = root / f"seed-{seed}"
    folder.mkdir(exist_ok=True)
    path = folder / "game-050000.npz"
    source = registration["sources"][str(seed)]
    if path.exists():
        model = load_extended(path)
        if sha(path) != source["model_sha256"]:
            raise ValueError("50k baseline copy differs from original")
        return model
    source_model(registration, seed)  # Check old format/config before making an exact copy.
    with Path(source["model"]).open("rb") as old, path.open("xb") as new:
        shutil.copyfileobj(old, new)
    model = source_model(registration, seed)
    episodes = evaluate(model, seeds)
    write_json(
        folder / "checkpoint-050000.json",
        {
            "format": "phase3a-extension-v1",
            "games": model.games,
            "steps": model.steps,
            "updates": model.updates,
            "model_sha256": sha(path),
            "parent_sha256": source["model_sha256"],
            "weight_sha256": weight_hash(model),
            "config": asdict(model.config),
            "episodes": episodes,
            "model_bytes": path.stat().st_size,
            "raw_weight_bytes": model.weights.nbytes,
        },
    )
    print(
        f"seed={seed} games=50000 mean={np.mean([e['score'] for e in episodes]):.2f} "
        f"win={np.mean([e['won'] for e in episodes]):.1%}",
        flush=True,
    )
    return model


def train_segment(model, folder, end, seeds, plan, expected_first_episodes):
    start = model.games
    if (start, end) not in ((50000, 75000), (75000, 100000)):
        raise ValueError("Only fixed 25k continuation segments are permitted")
    target = folder / f"game-{end:06d}.npz"
    if target.exists():
        raise FileExistsError(target)
    parent = sha(folder / f"game-{start:06d}.npz")
    guard = Guard(plan)
    started = perf_counter()
    initial_steps = model.steps
    train_seconds = 0.0
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        delete=False,
        dir=folder,
        prefix=f"episodes-{start}-{end}-",
        suffix=".jsonl",
    ) as log:
        try:
            for game in range(start + 1, end + 1):
                tick = perf_counter()
                record = model.episode(model.config.seed + model.games, learning=True)
                train_seconds += perf_counter() - tick
                if game <= 50010:
                    checksum = hashlib.sha256(
                        json.dumps(record, sort_keys=True).encode()
                    ).hexdigest()
                    if checksum != expected_first_episodes[game - 50001]:
                        raise AssertionError("Main training differs from the restore gate")
                record.pop("actions")
                record["training_game"] = game
                log.write(json.dumps(record, allow_nan=False) + "\n")
                if game % 100 == 0:
                    log.flush()
                    guard.check()
                    if not np.isfinite(model.weights).all():
                        raise FloatingPointError("Nonfinite N-tuple weights")
                if game % 5000 == 0:
                    print(f"seed={model.config.seed} progress={game}/{end}", flush=True)
            snapshot(model, folder, seeds, parent)
            guard.check()
            write_json(
                folder / f"segment-{start:06d}-{end:06d}.json",
                {
                    "seed": model.config.seed,
                    "start_games": start,
                    "end_games": end,
                    "games": end - start,
                    "steps": model.steps - initial_steps,
                    "updates": model.steps - initial_steps,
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
                        "wall_seconds": perf_counter() - started,
                    }
                )
                + "\n"
            )
            log.flush()
            raise


def train(root, plan, registration):
    gate = json.loads((root / "smoke-gate.json").read_text())
    if not gate["passed"] or set(gate["seeds"]) != set(map(str, plan["training_seeds"])):
        raise ValueError("A successful five-seed resume gate is required")
    seeds = list(range(plan["validation_seeds"][0], plan["validation_seeds"][1] + 1))
    for seed in plan["training_seeds"]:
        ensure_baseline(root, plan, registration, seed, seeds)
        folder = root / f"seed-{seed}"
        for end in (75000, 100000):
            target = folder / f"game-{end:06d}.npz"
            if target.exists():
                load_extended(target)  # Completed seeds/segments can be skipped during restart.
                if not (folder / f"segment-{end - 25000:06d}-{end:06d}.json").exists():
                    raise ValueError(
                        "Incomplete segment bookkeeping; preserve files and use a fresh run"
                    )
                continue
            model = load_extended(folder / f"game-{end - 25000:06d}.npz")
            train_segment(
                model, folder, end, seeds, plan, gate["seeds"][str(seed)]["episode_sha256"]
            )
