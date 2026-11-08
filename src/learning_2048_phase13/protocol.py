"""Fixed domains, provenance, and multiplicity-aware five-seed contrast intervals."""

import hashlib
from pathlib import Path

import numpy as np

from learning_2048_phase12.protocol import provenance as earlier_provenance
from learning_2048_phase12.statistics import paired_scores


def provenance():
    root = Path(__file__).parent
    driver = root.resolve().parents[1] / "scripts/experiment_phase13.py"
    return {
        "previous": earlier_provenance(),
        "driver_sha256": hashlib.sha256(driver.read_bytes()).hexdigest(),
        "source_sha256": {
            p.name: hashlib.sha256(p.read_text(encoding="utf-8").encode()).hexdigest()
            for p in sorted(root.glob("*.py"))
        },
    }


def validate_plan(plan):
    if (
        plan["smoke_seed"] != 1_200_000_000
        or plan["smoke_steps"] != 256
        or plan["network"] != [128, 128]
        or plan["learning_rate"] != 0.0003
        or plan["primary_step"] != 100000
        or plan["bootstrap_resamples"] != 10000
        or plan["primary_families"] != {"versus_baseline": 2, "versus_initialization": 3}
    ):
        raise ValueError("The preregistered compute and analysis settings are fixed")
    if (
        len(plan["training_seeds"]) != 5
        or len(set(plan["training_seeds"])) != 5
        or any(
            type(s) is not int or not 700_000_000 <= s <= 1_100_000_000
            for s in plan["training_seeds"]
        )
    ):
        raise ValueError("Exactly five distinct reserved learning seeds are required")
    if plan["conditions"] != ["baseline", "log2", "double"] or plan["checkpoints"] != [
        0,
        10000,
        25000,
        50000,
        100000,
    ]:
        raise ValueError("Use the three separate conditions and fixed checkpoint schedule")
    if (
        plan["diagnostic_seeds"] != [60000, 60019]
        or plan["validation_seeds"] != [61000, 61049]
        or plan["reserved_final_seeds"] != [62000, 62099]
        or plan["final_policy"] != "reserved_unused"
    ):
        raise ValueError("Diagnostic, validation, and unused final domains must remain separate")
    if (
        plan["threads"] != 2
        or not 1 <= plan["memory_mib"] <= 1024
        or not 1 <= plan["growth_mib"] <= 256
        or not 1 <= plan["group_seconds"] <= 600
    ):
        raise ValueError("Resource budgets cannot be expanded")
    return plan


def t4_quantile(probability):
    """Numerical inversion of F4(x)=1/2+3u/4-u**3/4, u=x/sqrt(x*x+4)."""
    if not 0.5 < probability < 1:
        raise ValueError("Use an upper-tail probability in (0.5, 1)")
    lower, upper = 0.0, 1000.0
    for _ in range(90):
        x = (lower + upper) / 2
        u = x / np.sqrt(x * x + 4)
        if 0.5 + 0.75 * u - 0.25 * u**3 < probability:
            lower = x
        else:
            upper = x
    return float((lower + upper) / 2)


def effect(after, before, *, family=1, resamples=10000):
    result = paired_scores(after, before, resamples=resamples, seed=20261109)
    means = np.asarray(result["learning_seed_means"])
    if len(means) == 5:
        half = t4_quantile(1 - 0.05 / (2 * family)) * means.std(ddof=1) / np.sqrt(5)
        result["familywise95_t_interval"] = [float(means.mean() - half), float(means.mean() + half)]
    else:
        result["familywise95_t_interval"] = None
    result["bonferroni_family_size"] = family
    result["positive_seed_count"] = int((means > 0).sum())
    return result
