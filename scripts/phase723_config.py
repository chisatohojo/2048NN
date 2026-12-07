"""Preregister the complete factorial design and audit disjoint seed domains."""
# ruff: noqa: E501 -- fixed protocol strings retain literal specifications.

from bisect import bisect_left
from pathlib import Path

from scripts.phase70_support import write_json
from scripts.phase716_config import nested_seeds
from scripts.phase717_config import prior_generated_seeds
from scripts.phase720_config import read
from scripts.phase723_guard import BASE, ROOT

START = 2**127 + 723000000000


def spec(cell, block, technical=False):
    base = START + (100000000 if technical else block * 1000000)
    return {
        "id": f"{cell}-{block}",
        "cell": cell,
        "block": block,
        "table": cell in "CD",
        "replay": cell in "AC",
        "initialization_seed": base + (2 if cell in "CD" else 1),
        "exploration_seed": base + 3,
        "sampling_seed": base + 4,
        "game_seeds": list(range(base + 100, base + 100 + (12 if technical else 500))),
    }


def register():
    plan = {
        **read("configs/phase720-plan.json"),
        "baseline": BASE,
        "phase": "7.23",
        "cells": {
            "A": "local/replay",
            "B": "local/online",
            "C": "tuple/replay",
            "D": "tuple/online",
        },
        "specs": [spec(c, b) for b in range(3) for c in "ABCD"],
        "technical_specs": [spec(c, 0, True) for c in "ABCD"],
        "evaluation_seeds": list(range(START + 200000000, START + 200000200)),
        "bootstrap_seed": START + 300000000,
        "bootstrap_draws": 20000,
        "online_alpha": 0.1,
        "online_update": "normalized semigradient theta += .1 * TD * grad / ||grad||^2; tuple reduces to .1*TD/17",
        "tuple_initialization": "uniform[-.001,.001], independent FP32 17x16^4",
        "tuple_parameters": 1114112,
        "tuple_rank_cap": 15,
        "reward": "merge score / 1024; no bonus; no trained weights; no special start",
        "collection": "one-step epsilon .1; deterministic lowest-index exact ties; shared block game and exploration seeds; consumption diverges with trajectories",
        "evaluation": "two-step epsilon0, no updates, 12000 cap; all12 final models, no selection",
        "primary": [
            "representation ((C-A)+(D-B))/2",
            "learning ((B-A)+(D-C))/2",
            "interaction (D-C)-(B-A)",
        ],
        "multiplicity": "Bonferroni 3: shared-seed percentile 98.333333% intervals; separate df2 t intervals at same level; descriptive unadjusted95 also",
        "checkpoint_policy": "full immutable at250/500 and safe-stop; durable individual game journals; unsealed crash interval halts rather than replaying completed games",
        "limits": {
            "research": 1800,
            "whole": 7200,
            "research_gate": 1750,
            "whole_gate": 6900,
            "rss": 1073741824,
            "artifacts": 2147483648,
        },
        "technical_games": 48,
        "formal_training_games": 6000,
        "formal_evaluation_games": 2400,
    }
    history = set(prior_generated_seeds(read("configs/phase716-plan.json")))
    files = list(Path("configs").glob("*.json"))
    files += list(Path("artifacts").rglob("*seed*.json"))
    files += list(Path("artifacts").rglob("registration.json"))
    for p in files:
        history.update(nested_seeds(read(p)))
    for n in (717, 718, 719, 720):
        p = read(f"configs/phase{n}-plan.json")
        history.update(range(p["technical_seed_base"], p["technical_seed_base"] + 100000))
        for row in p.get("lineages", []):
            history.update(range(row["seed_base"], row["seed_base"] + 10000))
    new = set()
    for row in plan["specs"] + plan["technical_specs"]:
        new.update((row["initialization_seed"], row["exploration_seed"], row["sampling_seed"]))
        new.update(row["game_seeds"])
    new.update(plan["evaluation_seeds"])
    new.update(s + 2**40 for s in plan["evaluation_seeds"])
    new.add(plan["bootstrap_seed"])
    assert not new.intersection(history)
    ordered = sorted(new)
    for row in read("artifacts/phase70/legacy-seed-ledger.json")["entries"]:
        for lo, hi in row["exact_recorded_intervals_inclusive"]:
            index = bisect_left(ordered, lo)
            assert index == len(ordered) or ordered[index] > hi
    write_json(ROOT / "plan.json", plan)
    write_json(
        ROOT / "seed-audit.json",
        {
            "overlap": 0,
            "historical_values": len(history),
            "reserved_unique_seeds": len(new),
            "technical_formal_disjoint": True,
            "block_pairing_intentional": True,
        },
    )


if __name__ == "__main__":
    register()
