"""Freeze new sources/settings and preserve every pre-existing research artifact."""

import json
from pathlib import Path

from learning_2048_phase3b.protocol import NEW_SEEDS, OLD_SEEDS
from learning_2048_phase14.protocol import provenance, sha, write_json


def validate(plan):
    expected = {
        "base_commit": "9a5ff00",
        "pilot_count": 5,
        "lambdas": [0.5, 0.8],
        "horizon": 32,
        "checkpoints": [10000, 25000, 50000],
        "validation_seeds": [81000, 81199],
        "smoke_seed": 1800000000,
        "smoke_games": 1000,
        "alpha": 0.1,
        "gamma": 1.0,
        "max_steps": 2000,
        "symmetry": False,
        "numba_threads": 1,
        "memory_mib": 768,
        "segment_seconds": 1800,
        "maximum_main_learning_games": 1000000,
        "maximum_projected_main_seconds": 14400,
        "smoke_max_seconds_per_game": 0.02,
        "bootstrap_resamples": 10000,
        "analysis_seed": 20261113,
        "familywise_alpha": 0.05,
        "final_sets_used": False,
        "comparisons": "two fixed lambda-versus-zero 50k win-rate paired contrasts; "
        "Bonferroni t97.5 and crossed bootstrap97.5",
        "decision": "A: both adjusted lower bounds >0 and >=8/10 seeds positive; "
        "C: mean>0 otherwise; B: mean<=0",
        "pilot_gate": "resources, finite weights and integrity only; never score or win rate",
    }
    if any(plan.get(k) != v for k, v in expected.items()):
        raise ValueError("Use the fixed Phase 3C conditions")
    if plan["training_seeds"] != list(OLD_SEEDS + NEW_SEEDS):
        raise ValueError("Use the existing ten independent training streams")
    return plan


def source_hashes():
    return {
        p.as_posix(): sha(p)
        for p in [
            *sorted(Path("src/learning_2048_phase3c").glob("*.py")),
            Path("scripts/experiment_phase3c.py"),
            Path("configs/phase3c-plan.json"),
        ]
    }


def baseline_folder(seed):
    return Path("runs/phase3a" if seed in OLD_SEEDS else "runs/phase3b") / f"seed-{seed}"


def register(root, plan):
    if root.exists():
        raise FileExistsError(root)
    inventory = {
        p.as_posix(): sha(p)
        for parent in (Path("runs"), Path("artifacts"))
        for p in sorted(parent.rglob("*"))
        if p.is_file()
    }
    root.mkdir(parents=True)
    write_json(
        root / "registration.json",
        {
            "plan": plan,
            "runtime": provenance(),
            "source": source_hashes(),
            "legacy_sha256": inventory,
        },
    )


def verify(root, plan):
    record = json.loads((root / "registration.json").read_text())
    if record["plan"] != plan or record["source"] != source_hashes():
        raise ValueError("Conditions/source changed after registration")
    if record["runtime"] != provenance():
        raise ValueError("Runtime/old learner changed")
    if any(sha(p) != h for p, h in record["legacy_sha256"].items()):
        raise ValueError("Protected artifact changed")
    return record
