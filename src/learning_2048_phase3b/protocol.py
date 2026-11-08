"""Frozen five-seed extension, single primary comparison and shared validation domain."""

import hashlib
import json
from pathlib import Path

from learning_2048_phase14.protocol import provenance as learner_provenance
from learning_2048_phase14.protocol import sha, write_json

OLD_SEEDS = (1300000000, 1400000000, 1500000000, 1600000000, 1700000000)
NEW_SEEDS = (1310000000, 1410000000, 1510000000, 1610000000, 1710000000)


def provenance():
    return {
        "learner": learner_provenance(),
        "source": {
            p.name: hashlib.sha256(p.read_text(encoding="utf-8").encode()).hexdigest()
            for p in sorted(Path(__file__).parent.glob("*.py"))
        },
        "driver": hashlib.sha256(
            Path("scripts/experiment_phase3b.py").read_text(encoding="utf-8").encode()
        ).hexdigest(),
    }


def validate(plan):
    expected = {
        "base_commit": "26b6f5f",
        "old_training_seeds": list(OLD_SEEDS),
        "new_training_seeds": list(NEW_SEEDS),
        "old_root": "runs/phase3a",
        "checkpoints": [50000, 100000],
        "validation_seeds": [81000, 81199],
        "practical_improvement": 0.05,
        "alpha": 0.1,
        "gamma": 1.0,
        "max_episode_steps": 2000,
        "symmetry": False,
        "radix": 12,
        "initial_weights": 0.0,
        "smoke_games_included_in_budget": 10,
        "maximum_learning_executions": 500000,
        "bootstrap_resamples": 10000,
        "analysis_seed": 20261112,
        "future_precision_half_width": 0.025,
        "numba_threads": 1,
        "final_sets_used": False,
        "no_model_or_checkpoint_selection": True,
        "ci_method": "seed t95 df4/df9; crossed seed-game bootstrap sensitivity",
        "decision_rule": (
            "A if both CI lower bounds >=0.05; B if both upper bounds <0.05; C otherwise"
        ),
        "primary_comparison": "pooled ten seeds: 100k minus 50k 2048 reach rate",
        "diagnostics": "terminal logs only; no inference replay to fill missing first-1024 times",
    }
    if any(plan.get(k) != v for k, v in expected.items()):
        raise ValueError("Registered seeds, algorithm, budget and analysis must remain fixed")
    ranges = [(s, s + 99999) for s in OLD_SEEDS + NEW_SEEDS]
    if any(a <= d and c <= b for i, (a, b) in enumerate(ranges) for c, d in ranges[i + 1 :]):
        raise ValueError("Training game ranges overlap")
    if not 1 <= plan["memory_mib"] <= 768 or not 1 <= plan["segment_seconds"] <= 900:
        raise ValueError("Resource budgets cannot be expanded")
    return plan


def register(root, plan, plan_path):
    root.mkdir(parents=True, exist_ok=True)
    inventory = {
        p.as_posix(): sha(p)
        for parent in (Path("runs"), Path("artifacts"))
        for p in sorted(parent.rglob("*"))
        if p.is_file() and not p.resolve().is_relative_to(root.resolve())
    }
    old = {}
    for seed in OLD_SEEDS:
        for game in (50000, 100000):
            folder = Path(plan["old_root"]) / f"seed-{seed}"
            for p in (folder / f"game-{game:06d}.npz", folder / f"checkpoint-{game:06d}.json"):
                old[p.as_posix()] = sha(p)
    write_json(root / "legacy-inventory.json", inventory)
    write_json(
        root / "preregistered.json",
        {
            "plan": plan,
            "plan_sha256": sha(plan_path),
            "runtime": provenance(),
            "old_checkpoint_sha256": old,
        },
    )


def verify(root, plan, plan_path):
    record = json.loads((root / "preregistered.json").read_text())
    if (
        record["plan"] != plan
        or record["plan_sha256"] != sha(plan_path)
        or record["runtime"] != provenance()
    ):
        raise ValueError("Protocol or source/runtime changed after registration")
    if any(sha(p) != h for p, h in record["old_checkpoint_sha256"].items()):
        raise ValueError("Old results/models changed")
    return record
