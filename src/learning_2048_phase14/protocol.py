"""Separate seed domains, immutable records and resource/provenance checks."""

import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import psutil


def write_json(path, data):
    with Path(path).open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(data, handle, indent=2, allow_nan=False)
        handle.write("\n")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def provenance():
    root = Path(__file__).parent
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {
            n: version(n)
            for n in (
                "numpy",
                "numba",
                "llvmlite",
                "gymnasium",
                "torch",
                "stable-baselines3",
                "psutil",
            )
        },
        "source": {
            p.name: hashlib.sha256(p.read_text(encoding="utf-8").encode()).hexdigest()
            for p in sorted(root.glob("*.py"))
        },
        "driver": hashlib.sha256(
            Path("scripts/experiment_phase14.py").read_text(encoding="utf-8").encode()
        ).hexdigest(),
    }


def validate_plan(plan):
    expected = {
        "training_seeds": [1300000000, 1400000000, 1500000000, 1600000000, 1700000000],
        "smoke_seed": 1800000000,
        "smoke_games": 100,
        "smoke_evaluation_seeds": [71300, 71303],
        "validation_seeds": [71000, 71049],
        "reserved_final_seeds": [72000, 72099],
        "final_policy": "reserved_unused",
        "checkpoints": [0, 1000, 5000, 10000, 25000, 50000],
        "alpha": 0.1,
        "gamma": 1.0,
        "max_episode_steps": 2000,
        "symmetry": False,
        "initial_weights": 0.0,
        "radix": 12,
        "numba_threads": 1,
        "primary_games": 50000,
        "first_stage_games": 10000,
    }
    if any(plan.get(k) != v for k, v in expected.items()):
        raise ValueError("Fixed Phase 1.4 conditions/seed domains must not change")
    if not 1 <= plan["memory_mib"] <= 768 or not 1 <= plan["segment_seconds"] <= 900:
        raise ValueError("Resource limits cannot be expanded")
    return plan


class Guard:
    def __init__(self, plan):
        self.started = perf_counter()
        self.seconds = plan["segment_seconds"]
        self.limit = plan["memory_mib"] * 2**20
        self.peak = 0

    def check(self):
        self.peak = max(self.peak, psutil.Process().memory_info().rss)
        if self.peak > self.limit or perf_counter() - self.started > self.seconds:
            raise RuntimeError("Resource budget exceeded; retain logs and stop")
