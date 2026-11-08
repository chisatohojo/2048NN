"""Preregistered continuation, independent validation and immutable legacy inventory."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from learning_2048_phase14.model import Config
from learning_2048_phase14.protocol import provenance as legacy_provenance
from learning_2048_phase14.protocol import sha, write_json


def provenance():
    return {
        "legacy": legacy_provenance(),
        "extension_source": {
            p.name: hashlib.sha256(p.read_text(encoding="utf-8").encode()).hexdigest()
            for p in sorted(Path(__file__).parent.glob("*.py"))
        },
        "driver_sha256": hashlib.sha256(
            Path("scripts/experiment_phase3a.py").read_text(encoding="utf-8").encode()
        ).hexdigest(),
    }


def validate_plan(plan):
    expected = {
        "base_commit": "a104b4e",
        "training_seeds": [1300000000, 1400000000, 1500000000, 1600000000, 1700000000],
        "source_root": "runs/phase14",
        "source_games": 50000,
        "checkpoints": [50000, 75000, 100000],
        "validation_seeds": [81000, 81199],
        "reserved_final_seeds": [82000, 82099],
        "final_policy": "reserved_unused",
        "primary_games": 100000,
        "primary_metrics": ["score", "won"],
        "primary_family_size": 2,
        "alpha": 0.1,
        "gamma": 1.0,
        "max_episode_steps": 2000,
        "symmetry": False,
        "radix": 12,
        "numba_threads": 1,
        "smoke_games_per_seed": 10,
        "bootstrap_resamples": 10000,
        "analysis_seed": 20261111,
        "no_additional_training_seeds_this_phase": True,
    }
    if any(plan.get(k) != v for k, v in expected.items()):
        raise ValueError("Frozen study, seed domains and hyperparameters must not change")
    if not 1 <= plan["memory_mib"] <= 768 or not 1 <= plan["segment_seconds"] <= 900:
        raise ValueError("Resource budgets cannot be expanded")
    return plan


def register(root, plan, plan_path):
    root.mkdir(parents=True, exist_ok=True)
    sources = {}
    for seed in plan["training_seeds"]:
        path = Path(plan["source_root"]) / f"seed-{seed}/game-050000.npz"
        sources[str(seed)] = {
            "model": path.as_posix(),
            "model_sha256": sha(path),
            "sidecar_sha256": sha(path.with_name("checkpoint-050000.json")),
            "expected_config": asdict(Config(seed=seed)),
        }
    inventory = {
        p.as_posix(): sha(p)
        for parent in (Path("runs"), Path("artifacts"))
        for p in sorted(parent.rglob("*"))
        if p.is_file() and not p.resolve().is_relative_to(root.resolve())
    }
    write_json(root / "legacy-inventory.json", inventory)
    write_json(
        root / "preregistered.json",
        {"plan": plan, "plan_sha256": sha(plan_path), "runtime": provenance(), "sources": sources},
    )


def verify_registration(root, plan, plan_path):
    record = json.loads((root / "preregistered.json").read_text())
    if (
        record["plan"] != plan
        or record["plan_sha256"] != sha(plan_path)
        or record["runtime"] != provenance()
    ):
        raise ValueError("Source, runtime or fixed plan differs from registration")
    for source in record["sources"].values():
        path = Path(source["model"])
        if (
            sha(path) != source["model_sha256"]
            or sha(path.with_name("checkpoint-050000.json")) != source["sidecar_sha256"]
        ):
            raise ValueError("The legacy source checkpoint changed")
    return record
