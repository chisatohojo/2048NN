"""Resource-gated smoke, five-seed pilot and fixed remaining-five replication."""

import json
import traceback
from dataclasses import asdict
from time import perf_counter

import numpy as np

from learning_2048_phase3c.model import Config, TraceTuple
from learning_2048_phase14.experiment import evaluate
from learning_2048_phase14.protocol import Guard, sha, write_json


def counters(model):
    return [model.games, model.steps, model.updates, model.feature_writes]


def smoke(root, plan):
    folder = root / "smoke"
    folder.mkdir()
    results = {}
    for lam in (0.0, *plan["lambdas"]):
        model = TraceTuple(Config(seed=plan["smoke_seed"], lam=lam))
        guard = Guard(plan)
        durations, steps, writes, first_length = [], 0, 0, 0
        for i in range(plan["smoke_games"]):
            tick = perf_counter()
            record = model.episode(model.config.seed + model.games, learning=True)
            durations.append(perf_counter() - tick)
            steps += record["length"]
            writes += record["feature_writes"]
            if i == 0:
                first_length = record["length"]
            guard.check()
            if i == 499:
                path = folder / f"lambda-{lam}-500.npz"
                model.save(path)
                restored = TraceTuple.load(path)
                # Duplicate control only for the gate; excluded from main 1M budget.
                for _ in range(10):
                    seed = model.config.seed + model.games
                    a = model.episode(seed, learning=True)
                    b = restored.episode(seed, learning=True)
                    if a != b or counters(model) != counters(restored):
                        raise AssertionError("Restored episode/counters differ")
                    np.testing.assert_array_equal(model.weights, restored.weights)
                model = TraceTuple.load(path)
        path = folder / f"lambda-{lam}-1000.npz"
        model.save(path)
        # Exclude the first compilation/lookup-building call from steady-state timing.
        seconds = sum(durations[1:])
        per_game = seconds / (plan["smoke_games"] - 1)
        result = {
            "lambda": lam,
            "unique_games": model.games,
            "learning_executions_including_resume_controls": model.games + 20,
            "compilation_inclusive_seconds": sum(durations),
            "steady_seconds": seconds,
            "seconds_per_game": per_game,
            "seconds_per_step": seconds / (steps - first_length),
            "learning_steps": steps,
            "td_updates": model.updates,
            "feature_writes": writes,
            "feature_writes_per_update": writes / steps,
            "peak_rss_bytes": guard.peak,
            "model_bytes": path.stat().st_size,
            "resume_bit_exact": True,
            "weight_finite": bool(np.isfinite(model.weights).all()),
            "mean_length": steps / model.games,
        }
        results[str(lam)] = result
        print(json.dumps(result), flush=True)
        if per_game > plan["smoke_max_seconds_per_game"] or not result["weight_finite"]:
            write_json(root / "smoke-rejected.json", results)
            raise RuntimeError("Smoke resource/finite-value gate rejected main learning")
    projection = sum(
        results[str(lam)]["seconds_per_step"] * 500000 * 2000 for lam in plan["lambdas"]
    )
    gate = {
        "passed": projection <= plan["maximum_projected_main_seconds"],
        "results": results,
        "conservative_main_seconds": projection,
        "projection": "steady time per step times max 2000 steps times 500k games per lambda",
    }
    write_json(root / "smoke-gate.json", gate)
    if not gate["passed"]:
        raise RuntimeError("Projected main runtime exceeds the fixed gate")


def snapshot(model, folder, plan, parent):
    before = model.weights.copy(), counters(model)
    episodes = evaluate(
        model, list(range(plan["validation_seeds"][0], plan["validation_seeds"][1] + 1))
    )
    np.testing.assert_array_equal(before[0], model.weights)
    if before[1] != counters(model):
        raise AssertionError("Evaluation changed learning state")
    path = folder / f"game-{model.games:06d}.npz"
    checksum = model.save(path)
    write_json(
        folder / f"checkpoint-{model.games:06d}.json",
        {
            "config": asdict(model.config),
            "games": model.games,
            "steps": model.steps,
            "updates": model.updates,
            "feature_writes": model.feature_writes,
            "model_sha256": checksum,
            "parent_sha256": parent,
            "model_bytes": path.stat().st_size,
            "episodes": episodes,
        },
    )
    print(
        f"lambda={model.config.lam} seed={model.config.seed} games={model.games} "
        f"win={np.mean([e['won'] for e in episodes]):.1%} "
        f"mean={np.mean([e['score'] for e in episodes]):.2f}",
        flush=True,
    )


def segment(model, folder, end, plan):
    start = model.games
    if end not in plan["checkpoints"] or end <= start:
        raise ValueError("Invalid fixed segment")
    log_path = folder / f"episodes-{start:06d}-{end:06d}.jsonl"
    started = perf_counter()
    guard = Guard(plan)
    initial = counters(model)
    train_seconds = 0.0
    parent = sha(folder / f"game-{start:06d}.npz") if start else "zero-initialized"
    with log_path.open("x", encoding="utf-8") as log:
        try:
            while model.games < end:
                tick = perf_counter()
                record = model.episode(model.config.seed + model.games, learning=True)
                train_seconds += perf_counter() - tick
                record.pop("actions")
                record["training_game"] = model.games
                log.write(json.dumps(record, allow_nan=False) + "\n")
                if model.games % 100 == 0:
                    log.flush()
                    guard.check()
                    if not np.isfinite(model.weights).all():
                        raise FloatingPointError("Nonfinite weights")
                if model.games % 5000 == 0:
                    print(
                        f"lambda={model.config.lam} seed={model.config.seed} "
                        f"progress={model.games}/{end}",
                        flush=True,
                    )
            snapshot(model, folder, plan, parent)
            guard.check()
            write_json(
                folder / f"segment-{start:06d}-{end:06d}.json",
                {
                    "seed": model.config.seed,
                    "lambda": model.config.lam,
                    "start_games": start,
                    "end_games": end,
                    "games": end - start,
                    "steps": model.steps - initial[1],
                    "updates": model.updates - initial[2],
                    "feature_writes": model.feature_writes - initial[3],
                    "training_seconds": train_seconds,
                    "wall_seconds": perf_counter() - started,
                    "peak_rss_bytes": guard.peak,
                    "log": log_path.as_posix(),
                },
            )
        except BaseException:
            log.write(
                json.dumps(
                    {
                        "event": "aborted",
                        "completed_games": model.games,
                        "traceback": traceback.format_exc(),
                    }
                )
                + "\n"
            )
            raise


def train(root, plan, *, remaining=False):
    gate = json.loads((root / "smoke-gate.json").read_text())
    if not gate["passed"]:
        raise ValueError("Successful resource smoke required")
    if remaining and not json.loads((root / "pilot-gate.json").read_text())["passed"]:
        raise ValueError("Successful five-seed pilot required")
    seeds = plan["training_seeds"][5:] if remaining else plan["training_seeds"][:5]
    for seed in seeds:
        for lam in plan["lambdas"]:
            folder = root / f"lambda-{lam}" / f"seed-{seed}"
            folder.mkdir(parents=True, exist_ok=True)
            model = TraceTuple(Config(seed=seed, lam=lam))
            for end in plan["checkpoints"]:
                path = folder / f"game-{end:06d}.npz"
                start = model.games
                if path.exists():
                    if not (folder / f"segment-{start:06d}-{end:06d}.json").exists():
                        raise ValueError("Incomplete checkpoint; preserve artifacts and stop")
                    model = TraceTuple.load(path)
                    continue
                segment(model, folder, end, plan)
                model = TraceTuple.load(path)
    if not remaining:
        write_json(
            root / "pilot-gate.json",
            {
                "passed": True,
                "seeds": seeds,
                "criteria": "all segments within resource limits; finite weights; no score gate",
            },
        )
