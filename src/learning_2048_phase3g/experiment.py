"""Paired fixed-experience training, historical replay, and frozen evaluation."""

import hashlib
import json
import traceback
from pathlib import Path
from time import perf_counter

import numpy as np

from learning_2048_phase3e.inference import InferencePolicy
from learning_2048_phase3f.experiment import SEEDS, checkpoint, pair_check, teachers_for
from learning_2048_phase3f.model import Config, FixedTuple
from learning_2048_phase3g.experience import add, diagnostic, empty_diagnostic, game
from learning_2048_phase3g.protocol import CONDITIONS, MIXES, plan
from learning_2048_phase14.protocol import Guard, sha, write_json


def guard():
    p = plan()
    return Guard(
        {"memory_mib": p["memory_mib_per_process"], "segment_seconds": p["segment_seconds"]}
    )


def train_seed(root, mix, seed, *, target=50000, resume=0):
    if mix not in ("p0", "p1") or seed not in SEEDS or not 0 <= resume < target <= 50000:
        raise ValueError("Only registered new training conditions and game range allowed")
    folder = root / mix / f"seed-{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    teachers = teachers_for(seed)
    identity = {k: v.identity() for k, v in teachers.items()}
    if resume:
        models = {n: FixedTuple.load(folder / f"{n}-game-{resume:06d}.npz") for n in ("U", "B")}
        if any(m.games != resume for m in models.values()):
            raise AssertionError("Resume checkpoint is not the requested boundary")
    else:
        models = {n: FixedTuple(Config(seed, b)) for n, b in (("U", 0), ("B", 4096))}
        write_json(
            folder / "condition.json",
            {"mix": mix, "seed": seed, "teachers": identity, "phase3f_update_unchanged": True},
        )
    pair_check(models)
    watchdog = guard()
    started = perf_counter()
    generation = update_seconds = diag_seconds = 0.0
    rows = []
    counts = empty_diagnostic()
    for index in range(resume, target):
        tick = perf_counter()
        e = game(teachers, mix, seed + index)
        generation += perf_counter() - tick
        if index == 0:
            write_json(folder / "first-experience.json", e.record(transitions=True))
        tick = perf_counter()
        row = {"game_id": index, **e.record()}
        add(counts, diagnostic(e))
        diag_seconds += perf_counter() - tick
        tick = perf_counter()
        row["learners"] = {name: m.ingest(e) for name, m in models.items()}
        update_seconds += perf_counter() - tick
        if models["U"].input_chain != models["B"].input_chain:
            raise AssertionError("U/B input differs")
        rows.append(row)
        if (index + 1) % 50 == 0:
            watchdog.check()
        if (index + 1) % 1000 == 0 or index + 1 == target:
            pair_check(models)
            end = index + 1
            path = folder / f"episodes-{end:06d}.jsonl"
            with path.open("x", encoding="utf-8", newline="\n") as f:
                for item in rows:
                    f.write(json.dumps(item, allow_nan=False) + "\n")
            write_json(
                folder / f"segment-{end:06d}.json",
                {
                    "mix": mix,
                    "first_game": rows[0]["game_id"],
                    "last_game": index,
                    "episodes": len(rows),
                    "raw_sha256": sha(path),
                    "diagnostic": counts,
                    "generation_seconds": generation,
                    "ingest_seconds": update_seconds,
                    "diagnostic_and_record_seconds": diag_seconds,
                    "wall_seconds": perf_counter() - started,
                    "peak_rss_bytes": watchdog.peak,
                    "U": models["U"].state(),
                    "B": models["B"].state(),
                },
            )
            print(
                f"train {mix} seed={seed} games={end} segment_s={perf_counter() - started:.2f}",
                flush=True,
            )
            rows = []
            counts = empty_diagnostic()
            watchdog = guard()
            started = perf_counter()
            generation = update_seconds = diag_seconds = 0.0
        if index + 1 in (10000, 25000, 50000) or index + 1 == target:
            if {k: v.identity() for k, v in teachers.items()} != identity:
                raise AssertionError("Frozen teacher metadata changed")
            for teacher in teachers.values():
                if (
                    hashlib.sha256(teacher.weights.tobytes()).hexdigest()
                    != teacher.source_weight_sha256
                ):
                    raise AssertionError("Frozen teacher weights changed")
            checkpoint(folder, models, identity)
    return models


def smoke(root):
    seed = SEEDS[0]
    result = {}
    for mix in ("p0", "p1"):
        trained = train_seed(root, mix, seed, target=100)
        teachers = teachers_for(seed)
        restored = {
            n: FixedTuple.load(root / mix / f"seed-{seed}" / f"{n}-game-000100.npz")
            for n in ("U", "B")
        }
        reference = {n: FixedTuple(Config(seed, b)) for n, b in (("U", 0), ("B", 4096))}
        for index in range(100):
            e = game(teachers, mix, seed + index)
            for m in reference.values():
                m.ingest(e)
        for name in ("U", "B"):
            if (
                trained[name].state() != restored[name].state()
                or trained[name].state() != reference[name].state()
                or not np.array_equal(trained[name].weights, restored[name].weights)
                or not np.array_equal(trained[name].weights, reference[name].weights)
            ):
                raise AssertionError("Smoke saved/restored/replayed state differs")
        pair_check(restored)
        s = json.loads((root / mix / f"seed-{seed}" / "segment-000100.json").read_text())
        result[mix] = {
            "games_included_in_main": 100,
            "replay_only_games": 100,
            "seconds": s["wall_seconds"],
            "peak_rss_bytes": s["peak_rss_bytes"],
            "resume_checkpoint_identical": True,
            "steps_per_learner": s["U"]["steps"],
        }
    write_json(root / "smoke.json", result)
    return result


def train(root):
    if not (root / "smoke.json").exists():
        raise ValueError("Run both preregistered 100-game smokes first")
    try:
        for mix in ("p0", "p1"):
            for seed in SEEDS:
                train_seed(root, mix, seed, resume=100 if seed == SEEDS[0] else 0)
    except BaseException:
        write_json(root / "training-failure.json", {"traceback": traceback.format_exc()})
        raise


def replay_p05(root):
    try:
        for seed in SEEDS:
            teachers = teachers_for(seed)
            source = Path("runs/phase3f-main") / f"seed-{seed}"
            folder = root / "p05" / f"seed-{seed}"
            folder.mkdir(parents=True, exist_ok=True)
            chain = "00" * 32
            previous = 0
            for path in sorted(source.glob("episodes-*.jsonl")):
                end = int(path.stem.split("-")[-1])
                target = folder / f"segment-{end:06d}.json"
                if target.exists():
                    raise FileExistsError(target)
                rows = [json.loads(line) for line in path.read_text().splitlines()]
                counts = empty_diagnostic()
                watchdog = guard()
                started = perf_counter()
                for row in rows:
                    if row["game_id"] != previous or row["seed"] != seed + previous:
                        raise AssertionError("Historical seed/order differs")
                    e = game(teachers, "p05", seed + previous)
                    if e.digest() != row["experience_sha256"]:
                        raise AssertionError("Historical experience digest differs")
                    chain = hashlib.sha256(bytes.fromhex(chain) + e.payload()).hexdigest()
                    if any(row["learners"][n]["input_chain"] != chain for n in ("U", "B")):
                        raise AssertionError("Historical learner input chain differs")
                    add(counts, diagnostic(e))
                    previous += 1
                    if previous % 50 == 0:
                        watchdog.check()
                if previous != end:
                    raise AssertionError("Historical segment endpoint differs")
                write_json(
                    target,
                    {
                        "mix": "p05",
                        "seed": seed,
                        "first_game": end - len(rows),
                        "last_game": end - 1,
                        "source_path": path.as_posix(),
                        "source_sha256": sha(path),
                        "games": len(rows),
                        "diagnostic": counts,
                        "input_chain": chain,
                        "wall_seconds": perf_counter() - started,
                        "peak_rss_bytes": watchdog.peak,
                        "learning_updates": 0,
                    },
                )
                print(f"replay p05 seed={seed} games={end}", flush=True)
            if previous != 50000:
                raise AssertionError("Historical games incomplete")
    except BaseException:
        write_json(root / "replay-failure.json", {"traceback": traceback.format_exc()})
        raise


def evaluate(root):
    p = plan()
    for mix in MIXES:
        for seed in SEEDS:
            for condition, (name, bonus) in CONDITIONS.items():
                folder = root / mix / f"seed-{seed}"
                folder.mkdir(parents=True, exist_ok=True)
                out = folder / f"evaluation-{condition}.json"
                if out.exists():
                    raise FileExistsError(out)
                source = Path("runs/phase3f-main") if mix == "p05" else root / mix
                model_path = source / f"seed-{seed}" / f"{name}-game-050000.npz"
                model = FixedTuple.load(model_path)
                before = hashlib.sha256(model.weights.tobytes()).hexdigest(), model.state()
                policy = InferencePolicy.from_model(model, inference_bonus=bonus)
                policy.episode(p["evaluation_warmup_seed"])
                watchdog = guard()
                seconds = 0.0
                episodes = []
                for i, game_seed in enumerate(range(94000, 94500)):
                    tick = perf_counter()
                    e = policy.episode(game_seed)
                    seconds += perf_counter() - tick
                    actions = e.pop("actions")
                    e["action_counts"] = np.bincount(actions, minlength=4).tolist()
                    e["action_sha256"] = hashlib.sha256(
                        np.asarray(actions, np.int8).tobytes()
                    ).hexdigest()
                    episodes.append(e)
                    if i % 50 == 0:
                        watchdog.check()
                if (hashlib.sha256(model.weights.tobytes()).hexdigest(), model.state()) != before:
                    raise AssertionError("Evaluation modified saved weights or ledger")
                write_json(
                    out,
                    {
                        "mix": mix,
                        "condition": condition,
                        "seed": seed,
                        "model_path": model_path.as_posix(),
                        "model_sha256": sha(model_path),
                        "policy": policy.identity(),
                        "episodes": episodes,
                        "inference_seconds": seconds,
                        "peak_rss_bytes": watchdog.peak,
                    },
                )
                print(f"evaluate {mix} {condition} seed={seed}", flush=True)
