"""Frozen protocol, episode-boundary paired training and independent validation."""

import hashlib
import json
import traceback
from pathlib import Path
from time import perf_counter

import numpy as np

from learning_2048_phase3d.model import load_policy
from learning_2048_phase3e.experiment import SEEDS as TEACHER_SEEDS
from learning_2048_phase3e.experiment import check_legacy, legacy_inventory, model_path
from learning_2048_phase3e.inference import InferencePolicy
from learning_2048_phase3f.experience import frozen_game
from learning_2048_phase3f.model import Config, FixedTuple
from learning_2048_phase14.protocol import Guard, provenance, sha, write_json

SEEDS = tuple(2300000000 + i * 10000000 for i in range(10))
CONDITIONS = {"U0": ["U", 0], "U1": ["U", 4096], "B0": ["B", 0], "B1": ["B", 4096]}
COEFFICIENTS = {
    "1_B0_minus_U0": [-1, 0, 1, 0],
    "2_B1_minus_U1": [0, -1, 0, 1],
    "3_U1_minus_U0": [-1, 1, 0, 0],
    "4_B1_minus_B0": [0, 0, -1, 1],
}


def plan():
    p = json.loads(Path("configs/phase3f-plan.json").read_text())
    expected = {
        "base_commit": "d9e254f",
        "learning_seeds": list(SEEDS),
        "teacher_seeds": list(TEACHER_SEEDS),
        "initial_weights": 0.0,
        "patterns": 17,
        "symmetry": False,
        "alpha": 0.1,
        "gamma": 1.0,
        "max_steps": 2000,
        "games_per_seed": 50000,
        "maximum_shared_games": 500000,
        "checkpoints": [10000, 25000, 50000],
        "update_bonuses": {"U": 0, "B": 4096},
        "evaluation_conditions": CONDITIONS,
        "validation_seeds": [93000, 93499],
        "smoke_seed": 2400000000,
        "smoke_games": 100,
        "smoke_evaluation_seeds": [93500, 93503],
        "evaluate_checkpoints": [50000],
        "primary_contrasts": COEFFICIENTS,
        "primary_family_size": 4,
        "bootstrap_resamples": 10000,
        "analysis_seed": 20261116,
        "numba_threads": 1,
        "memory_mib": 768,
        "segment_games": 1000,
        "segment_seconds": 300,
        "value_limit": 100000000,
        "weight_limit": 10000000,
        "model_selection": False,
        "final_sets_used": False,
    }
    if any(p.get(k) != v for k, v in expected.items()):
        raise ValueError("Fixed Phase 3F conditions must not change")
    return p


def source_hashes():
    files = [
        *Path("src/learning_2048_phase3f").glob("*.py"),
        Path("scripts/experiment_phase3f.py"),
        Path("configs/phase3f-plan.json"),
        Path("docs/phase3f-algorithm.md"),
    ]
    return {p.as_posix(): sha(p) for p in sorted(files)}


def register(root):
    if root.exists():
        raise FileExistsError(root)
    p = plan()
    old = legacy_inventory(root)
    for name, record in old.items():
        if Path(name).parts[1] == "phase3e":
            record["sha256"] = sha(name)  # Phase3E has no final evaluations.
    teachers = {}
    for seed in TEACHER_SEEDS:
        for group in ("A", "B"):
            path = model_path(group, seed)
            teachers[f"{group}/{seed}"] = {"path": path.as_posix(), "sha256": sha(path)}
    root.mkdir(parents=True)
    write_json(
        root / "registration.json",
        {
            "plan": p,
            "source": source_hashes(),
            "runtime": provenance(),
            "legacy": old,
            "teachers": teachers,
            "final_content_reads": 0,
        },
    )


def verify(root):
    reg = json.loads((root / "registration.json").read_text())
    if reg["plan"] != plan() or reg["source"] != source_hashes() or reg["runtime"] != provenance():
        raise AssertionError("Frozen source, protocol or runtime changed")
    check_legacy(reg["legacy"])
    for teacher in reg["teachers"].values():
        if sha(teacher["path"]) != teacher["sha256"]:
            raise AssertionError("Old teacher model changed")
    return reg


def teachers_for(seed):
    index = SEEDS.index(seed) if seed in SEEDS else 0
    teacher_seed = TEACHER_SEEDS[index]
    return {
        name: InferencePolicy.from_model(
            load_policy(model_path(group, teacher_seed)), inference_bonus=bonus
        )
        for name, group, bonus in (("A0", "A", 0), ("B1", "B", 4096))
    }


def pair_check(models):
    u, b = models["U"], models["B"]
    for k in ("games", "steps", "updates", "input_chain", "game_score_sum", "bonus_events"):
        if getattr(u, k) != getattr(b, k):
            raise AssertionError("Learners did not consume identical fixed experience")
    for m in models.values():
        m.check()


def checkpoint(folder, models, teacher_identity):
    pair_check(models)
    game = models["U"].games
    files = {}
    for name, m in models.items():
        path = folder / f"{name}-game-{game:06d}.npz"
        m.save(path)
        restored = FixedTuple.load(path)
        if restored.state() != m.state() or not np.array_equal(restored.weights, m.weights):
            raise AssertionError("Checkpoint restore differs")
        files[name] = {
            "path": path.as_posix(),
            "sha256": sha(path),
            "bytes": path.stat().st_size,
            "weight_sha256": hashlib.sha256(m.weights.tobytes()).hexdigest(),
            "state": m.state(),
        }
    write_json(
        folder / f"checkpoint-{game:06d}.json",
        {
            "games": game,
            "models": files,
            "teachers": teacher_identity,
            "input_chains_identical": True,
            "steps_and_updates_identical": True,
        },
    )


def train_seed(root, seed, *, target=50000, resume=0):
    p = plan()
    folder = root / f"seed-{seed}"
    folder.mkdir(exist_ok=True)
    teachers = teachers_for(seed)
    identity = {k: v.identity() for k, v in teachers.items()}
    if resume:
        models = {n: FixedTuple.load(folder / f"{n}-game-{resume:06d}.npz") for n in ("U", "B")}
        if any(m.games != resume for m in models.values()):
            raise AssertionError("Wrong resume checkpoint")
    else:
        models = {n: FixedTuple(Config(seed, b)) for n, b in (("U", 0), ("B", 4096))}
    if not 0 <= resume < target <= (100 if seed == 2400000000 else 50000):
        raise ValueError("Only the bounded smoke or main experiment is permitted")
    pair_check(models)
    guard = Guard(p)
    started = perf_counter()
    generation = updates = hashing = 0.0
    segment = []
    for game in range(resume, target):
        tick = perf_counter()
        e = frozen_game(teachers, seed + game)
        generation += perf_counter() - tick
        tick = perf_counter()
        row = {"game_id": game, **e.record()}
        hashing += perf_counter() - tick
        if game == 0:
            write_json(folder / "first-experience.json", e.record(transitions=True))
        tick = perf_counter()
        row["learners"] = {name: m.ingest(e) for name, m in models.items()}
        updates += perf_counter() - tick
        if models["U"].input_chain != models["B"].input_chain:
            raise AssertionError("Input hash chains differ")
        segment.append(row)
        if (game + 1) % 50 == 0:
            guard.check()
        if (game + 1) % p["segment_games"] == 0 or game + 1 == target:
            pair_check(models)
            path = folder / f"episodes-{game + 1:06d}.jsonl"
            with path.open("x", encoding="utf-8", newline="\n") as f:
                for row in segment:
                    f.write(json.dumps(row, allow_nan=False) + "\n")
            write_json(
                folder / f"segment-{game + 1:06d}.json",
                {
                    "first_game": segment[0]["game_id"],
                    "last_game": game,
                    "episodes": len(segment),
                    "raw_sha256": sha(path),
                    "wall_seconds": perf_counter() - started,
                    "generation_seconds": generation,
                    "ingest_seconds_including_two_input_hashes": updates,
                    "record_hash_seconds": hashing,
                    "peak_rss_bytes": guard.peak,
                    "U": models["U"].state(),
                    "B": models["B"].state(),
                },
            )
            print(
                f"seed={seed} games={game + 1} segment_s={perf_counter() - started:.2f}", flush=True
            )
            segment = []
            guard = Guard(p)
            started = perf_counter()
            generation = updates = hashing = 0.0
        if game + 1 in p["checkpoints"] or game + 1 == target:
            if {k: v.identity() for k, v in teachers.items()} != identity:
                raise AssertionError("Behavior metadata changed")
            for teacher in teachers.values():
                if (
                    hashlib.sha256(teacher.weights.tobytes()).hexdigest()
                    != teacher.source_weight_sha256
                ):
                    raise AssertionError("Behavior weights changed")
            checkpoint(folder, models, identity)
    return models


def evaluate(root, seed):
    folder = root / f"seed-{seed}"
    p = plan()
    for condition, (name, bonus) in CONDITIONS.items():
        out = folder / f"evaluation-{condition}.json"
        if out.exists():
            raise FileExistsError(out)
        path = folder / f"{name}-game-050000.npz"
        model = FixedTuple.load(path)
        before = hashlib.sha256(model.weights.tobytes()).hexdigest()
        policy = InferencePolicy.from_model(model, inference_bonus=bonus)
        policy.episode(93500)
        guard = Guard(p)
        seconds = 0.0
        episodes = []
        for i, game_seed in enumerate(range(93000, 93500)):
            tick = perf_counter()
            e = policy.episode(game_seed)
            seconds += perf_counter() - tick
            actions = e.pop("actions")
            e["action_counts"] = np.bincount(actions, minlength=4).tolist()
            e["action_sha256"] = hashlib.sha256(np.asarray(actions, np.int8).tobytes()).hexdigest()
            episodes.append(e)
            if i % 50 == 0:
                guard.check()
        if hashlib.sha256(model.weights.tobytes()).hexdigest() != before:
            raise AssertionError("Evaluation modified learned weights")
        write_json(
            out,
            {
                "condition": condition,
                "seed": seed,
                "model_sha256": sha(path),
                "policy": policy.identity(),
                "episodes": episodes,
                "inference_seconds": seconds,
                "peak_rss_bytes": guard.peak,
            },
        )
        print(
            f"eval {condition} seed={seed} win={np.mean([e['won'] for e in episodes]):.1%}",
            flush=True,
        )


def run(root):
    verify(root)
    try:
        for seed in SEEDS:
            train_seed(root, seed)
            verify(root)
        for seed in SEEDS:
            evaluate(root, seed)
    except BaseException:
        write_json(root / "failure.json", {"traceback": traceback.format_exc()})
        raise
    verify(root)
