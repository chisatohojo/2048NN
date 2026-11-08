"""Predeclared data splits, compute budgets and a guarded experiment protocol."""

import hashlib
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import psutil

from learning_2048.training.config import TrainConfig
from learning_2048_phase11.training import research_provenance

HISTORICAL_SPLITS = {
    "phase0_phase1_final": [0, 99],
    "phase1_validation": [10000, 10019],
    "phase11_validation": [20000, 20019],
    "phase11_final": [30000, 30099],
}


@dataclass(frozen=True)
class ControlledConfig:
    train: TrainConfig
    validation_seeds: tuple[int, ...]
    frozen: bool = False

    def __post_init__(self):
        if not 100_000_000 <= self.train.seed <= 600_000_000:
            raise ValueError("Use the Phase 1.2 training domain")
        if (
            not self.validation_seeds
            or len(set(self.validation_seeds)) != len(self.validation_seeds)
            or any(type(s) is not int or not 40000 <= s < 50000 for s in self.validation_seeds)
        ):
            raise ValueError("Validation seeds must be unique and in [40000, 50000)")
        if self.train.total_timesteps > 50000 or type(self.frozen) is not bool:
            raise ValueError("At most 50000 steps per arm and seed; frozen must be boolean")

    def to_dict(self):
        return {
            "train": self.train.to_dict(),
            "validation_seeds": list(self.validation_seeds),
            "frozen": self.frozen,
        }

    @classmethod
    def from_dict(cls, data):
        return cls(TrainConfig(**data["train"]), tuple(data["validation_seeds"]), data["frozen"])


def validate_plan(plan):
    if (
        plan["smoke_steps"] != 256
        or plan["smoke_seed"] != 600_000_000
        or plan["cpu_threads"] != 2
        or plan["bootstrap_resamples"] != 10000
        or plan["primary_contrast"] != "C_fixed_50000_minus_B_initial"
    ):
        raise ValueError(
            "Smoke, CPU, bootstrap and primary contrast must follow the fixed protocol"
        )
    seeds = plan["training_seeds"]
    if (
        len(seeds) != 5
        or len(set(seeds)) != 5
        or any(type(s) is not int or not 100_000_000 <= s <= 500_000_000 for s in seeds)
    ):
        raise ValueError("Exactly five distinct reserved training seeds are required")
    if plan["checkpoints"] != [0, 5000, 20000, 50000]:
        raise ValueError("The preregistered checkpoints must be 0/5000/20000/50000")
    if not (
        40000 <= plan["validation_start"]
        and plan["validation_start"] + plan["validation_games"] <= 50000
        and 50000 <= plan["final_start"]
        and plan["final_start"] + plan["final_games"] <= 100000
    ):
        raise ValueError("New validation/final domains must remain disjoint from historical splits")
    if plan["validation_games"] < 1 or plan["final_games"] < 1:
        raise ValueError("Evaluation sets cannot be empty")
    if (
        not 1 <= plan["memory_limit_mib"] <= 1024
        or not 1 <= plan["memory_growth_limit_mib"] <= 256
        or not 1 <= plan["seconds_per_pair"] <= 240
    ):
        raise ValueError("Resource guard limits cannot exceed the declared budget")
    return plan


def provenance():
    root = Path(__file__).parent
    driver = root.resolve().parents[1] / "scripts/experiment_phase12.py"
    return {
        "earlier_phases": research_provenance(),
        "driver_sha256": hashlib.sha256(driver.read_bytes()).hexdigest()
        if driver.exists()
        else None,
        "phase12_source_sha256": {
            path.name: hashlib.sha256(path.read_text(encoding="utf-8").encode()).hexdigest()
            for path in sorted(root.glob("*.py"))
        },
    }


class ResourceGuard:
    def __init__(self, memory_mib=1024, growth_mib=256, seconds=240):
        self.process = psutil.Process()
        self.initial = self.process.memory_info().rss
        self.started = perf_counter()
        self.memory_limit = memory_mib * 1048576
        self.growth_limit = growth_mib * 1048576
        self.seconds = seconds
        self.peak = self.initial

    def check(self):
        memory = self.process.memory_info().rss
        self.peak = max(self.peak, memory)
        if memory > self.memory_limit or memory - self.initial > self.growth_limit:
            raise MemoryError("Predeclared memory guard exceeded")
        if perf_counter() - self.started > self.seconds:
            raise TimeoutError("Predeclared pair wall-time guard exceeded")
