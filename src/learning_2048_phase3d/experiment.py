"""Read-only diagnosis and fixed-budget learning, with immutable checkpoint records."""

import json
import traceback
from dataclasses import asdict
from time import perf_counter

import numpy as np

from learning_2048_phase3a.experiment import weight_hash
from learning_2048_phase3c.model import TraceTuple
from learning_2048_phase3d.kernel import WEIGHT_LIMIT
from learning_2048_phase3d.model import BonusTuple, Config, load_policy, rollout
from learning_2048_phase3d.protocol import baseline_folder
from learning_2048_phase3d.statistics import metrics
from learning_2048_phase14.protocol import Guard, sha, write_json


def evaluate(model, seeds, *, bonus=0):
    before = weight_hash(model), model.games, model.steps, model.updates
    episodes = []
    for seed in seeds:
        r = rollout(model, seed, bonus=bonus, diagnostics=True)
        actions = r.pop("actions")
        r["action_counts"] = np.bincount(actions, minlength=4).tolist()
        episodes.append(r)
    if before != (weight_hash(model), model.games, model.steps, model.updates):
        raise AssertionError("Inference modified saved policy state")
    return episodes


def prediagnosis(root, plan):
    output = {}
    seeds = list(range(81000, 81200))
    with (root / "prediagnosis-episodes.jsonl").open("x", encoding="utf-8") as raw:
        for condition in ("A0", "lambda0.5", "lambda0.8"):
            all_episodes = []
            per_seed = {}
            for seed in plan["training_seeds"]:
                if condition == "A0":
                    folder = baseline_folder(seed)
                    model = load_policy(folder / "game-050000.npz")
                else:
                    from pathlib import Path

                    folder = Path("runs/phase3c") / f"lambda-{condition[6:]}" / f"seed-{seed}"
                    model = TraceTuple.load(folder / "game-050000.npz")
                saved = json.loads((folder / "checkpoint-050000.json").read_text())
                episodes = evaluate(model, seeds, bonus=0)
                if any(
                    any(e[k] != v for k, v in old.items())
                    for e, old in zip(episodes, saved["episodes"], strict=True)
                ):
                    raise AssertionError("Legacy model replay differs from archived validation")
                per_seed[str(seed)] = metrics(episodes)
                all_episodes.extend(episodes)
                for e in episodes:
                    raw.write(
                        json.dumps({"condition": condition, "learning_seed": seed, **e}) + "\n"
                    )
            output[condition] = {"summary": metrics(all_episodes), "seed_metrics": per_seed}
    write_json(
        root / "prediagnosis.json",
        {
            "conditions": output,
            "model_replay_episodes": 6000,
            "game_seeds": [81000, 81199],
            "first_1024_source": "new read-only replay; absent from original episode logs",
            "stop_rule": "original first 2048 win or game over; external cap2000 bootstraps",
            "new_validation_seeds_used": False,
            "final_sets_used": False,
            "raw_sha256": sha(root / "prediagnosis-episodes.jsonl"),
        },
    )
    print(json.dumps({k: v["summary"] for k, v in output.items()}, indent=2), flush=True)


def smoke(root, plan):
    folder = root / "smoke"
    folder.mkdir()
    results = {}
    for bonus in (0, 4096):
        model = BonusTuple(Config(seed=plan["smoke_seed"], bonus=bonus))
        times = []
        steps = 0
        guard = Guard(plan)
        for i in range(plan["smoke_games"]):
            tick = perf_counter()
            r = model.episode(model.config.seed + model.games, learning=True)
            times.append(perf_counter() - tick)
            steps += r["length"]
            guard.check()
            if i == 49:
                path = folder / f"bonus-{bonus}-50.npz"
                model.save(path)
                restored = BonusTuple.load(path)
                for _ in range(10):
                    seed = model.config.seed + model.games
                    if model.episode(seed, learning=True) != restored.episode(seed, learning=True):
                        raise AssertionError("Saved learning trajectory differs")
                    np.testing.assert_array_equal(model.weights, restored.weights)
                    if model.__dict__.keys() != restored.__dict__.keys():
                        raise AssertionError("Resume state differs")
                    for key in model.__dict__:
                        if key != "weights" and getattr(model, key) != getattr(restored, key):
                            raise AssertionError("Resume counters/reward ledger differ")
                model = BonusTuple.load(path)
        path = folder / f"bonus-{bonus}-100.npz"
        model.save(path)
        results[str(bonus)] = {
            "seconds": sum(times),
            "steady_seconds_per_game": sum(times[1:]) / 99,
            "steps": steps,
            "peak_rss_bytes": guard.peak,
            "model_bytes": path.stat().st_size,
            "unique_games": 100,
            "learning_executions_with_controls": 120,
            "resume_bit_exact": True,
        }
    # Bound every game by 2000 steps using the actually measured step cost.
    measured = results["4096"]["seconds"]
    projection = measured / results["4096"]["steps"] * 2000 * 500000
    gate = {
        "passed": projection <= plan["max_projected_seconds"],
        "results": results,
        "conservative_main_seconds": projection,
    }
    write_json(root / "smoke-gate.json", gate)
    print(json.dumps(gate, indent=2), flush=True)
    if not gate["passed"]:
        raise RuntimeError("Resource smoke gate rejected learning")


def snapshot(model, folder, plan, parent):
    episodes = evaluate(model, list(range(92000, 92500)), bonus=model.config.bonus)
    path = folder / f"game-{model.games:06d}.npz"
    checksum = model.save(path)
    write_json(
        folder / f"checkpoint-{model.games:06d}.json",
        {
            "config": asdict(model.config),
            "games": model.games,
            "steps": model.steps,
            "updates": model.updates,
            "learning_reward_sum": model.learning_reward_sum,
            "game_score_sum": model.game_score_sum,
            "bonus_sum": model.bonus_sum,
            "bonus_events": model.bonus_events,
            "model_sha256": checksum,
            "parent_sha256": parent,
            "model_bytes": path.stat().st_size,
            "episodes": episodes,
        },
    )
    print(
        f"seed={model.config.seed} games={model.games} "
        f"win={np.mean([e['won'] for e in episodes]):.1%} "
        f"mean={np.mean([e['score'] for e in episodes]):.2f}",
        flush=True,
    )


def segment(model, folder, end, plan):
    start = model.games
    log_path = folder / f"episodes-{start:06d}-{end:06d}.jsonl"
    initial = model.steps
    started = perf_counter()
    train_seconds = 0.0
    parent = sha(folder / f"game-{start:06d}.npz") if start else "zero-initialized"
    guard = Guard(plan)
    with log_path.open("x", encoding="utf-8") as log:
        try:
            while model.games < end:
                tick = perf_counter()
                r = model.episode(model.config.seed + model.games, learning=True)
                train_seconds += perf_counter() - tick
                r.pop("actions")
                r["training_game"] = model.games
                log.write(json.dumps(r, allow_nan=False) + "\n")
                if model.games % 100 == 0:
                    log.flush()
                    guard.check()
                    if (
                        not np.isfinite(model.weights).all()
                        or np.max(np.abs(model.weights)) > WEIGHT_LIMIT
                    ):
                        raise FloatingPointError("Nonfinite or extreme weights")
                if model.games % 5000 == 0:
                    print(f"seed={model.config.seed} progress={model.games}/{end}", flush=True)
            snapshot(model, folder, plan, parent)
            guard.check()
            write_json(
                folder / f"segment-{start:06d}-{end:06d}.json",
                {
                    "seed": model.config.seed,
                    "start_games": start,
                    "end_games": end,
                    "games": end - start,
                    "steps": model.steps - initial,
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
    if not json.loads((root / "smoke-gate.json").read_text())["passed"]:
        raise ValueError("Technical smoke required")
    if remaining and not json.loads((root / "first-seed-gate.json").read_text())["passed"]:
        raise ValueError("First-seed technical gate required")
    seeds = plan["training_seeds"][1:] if remaining else plan["training_seeds"][:1]
    for seed in seeds:
        folder = root / f"seed-{seed}"
        folder.mkdir(exist_ok=True)
        model = BonusTuple(Config(seed=seed))
        for end in plan["checkpoints"]:
            start = model.games
            path = folder / f"game-{end:06d}.npz"
            if path.exists():
                if not (folder / f"segment-{start:06d}-{end:06d}.json").exists():
                    raise ValueError("Incomplete segment; retain and stop")
                model = BonusTuple.load(path)
                continue
            segment(model, folder, end, plan)
            model = BonusTuple.load(path)
    if not remaining:
        write_json(
            root / "first-seed-gate.json",
            {
                "passed": True,
                "seed": seeds[0],
                "criterion": "technical/resource/numeric integrity only; no score criterion",
            },
        )


def baseline(root, plan):
    folder = root / "A"
    folder.mkdir()
    for seed in plan["training_seeds"]:
        path = baseline_folder(seed) / "game-050000.npz"
        model = load_policy(path)
        episodes = evaluate(model, list(range(92000, 92500)), bonus=0)
        write_json(
            folder / f"seed-{seed}.json",
            {
                "model": path.as_posix(),
                "model_sha256": sha(path),
                "config": asdict(model.config),
                "games": model.games,
                "model_bytes": path.stat().st_size,
                "episodes": episodes,
            },
        )
