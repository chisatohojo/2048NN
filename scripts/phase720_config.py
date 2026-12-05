"""Immutable settings and exact separation of training, technical and future evaluation seeds."""

import json
import subprocess
from bisect import bisect_left
from pathlib import Path

from scripts.phase70_support import write_json
from scripts.phase613r_store import sha
from scripts.phase710_config import frozen, require, source_sha
from scripts.phase716_config import nested_seeds
from scripts.phase717_config import SETTINGS, prior_generated_seeds
from scripts.phase718_study import lineage
from scripts.phase720_guard import BASE, ROOT, RUN

PLAN = Path("configs/phase720-plan.json")
LOCK = Path("configs/phase720-source.json")
STUDY = RUN / "study"


def read(path):
    return json.loads(Path(path).read_bytes())


def specs(plan, *, technical=False):
    rows = (
        [{"id": "phase720-technical-local", "seed_base": plan["technical_seed_base"]}]
        if technical
        else plan["lineages"]
    )
    count = plan["technical_games"] if technical else plan["games_per_lineage"]
    for row in rows:
        spec = lineage(row["id"], row["seed_base"], count)
        spec["game_seed_start"] = row["seed_base"] + 100
        spec["implementation"] = plan["implementation"]
        yield spec


def registered():
    plan, plan_commit = frozen(PLAN)
    lock, source = frozen(LOCK)
    prior = read("configs/phase716-plan.json")
    require(plan["baseline"] == BASE and plan_commit == source, "Registration source differs")
    require(all(plan[k] == prior[k] for k in SETTINGS), "Frozen learning settings changed")
    require(
        plan["games_per_lineage"] == 3000
        and plan["save_games"] == [0, 1000, 2000, 3000]
        and len(plan["lineages"]) == 3
        and plan["implementation"] == "phase719-ordered-local-v1",
        "Training-only design differs",
    )
    for path, expected in lock.items():
        raw = subprocess.check_output(["git", "show", f"{source}:{path}"])
        require(
            sha(raw.replace(b"\r\n", b"\n")) == expected == source_sha(Path(path)),
            f"Fixed source changed: {path}",
        )
    return plan, source


def seed_audit(plan):
    history = set(prior_generated_seeds(read("configs/phase716-plan.json")))
    files = [p for p in Path("configs").glob("*.json") if p not in (PLAN, LOCK)]
    files += [p for p in Path("artifacts").rglob("*seed*.json") if ROOT not in p.parents]
    for path in files:
        history.update(nested_seeds(read(path)))
    p717 = read("configs/phase717-plan.json")
    for row in p717["pairs"]:
        base = row["seed_base"]
        history.update(range(base + 1, base + 5))
        history.update(range(base + 100, base + 100 + p717["training_seed_prefix_capacity"]))
    # Include generated, reserved but unused, and diagnostic prefixes from 7.17 onward.
    for name in (717, 718, 719):
        prior = read(f"configs/phase{name}-plan.json")
        base = prior["technical_seed_base"]
        history.update(range(base, base + 100000))
        for row in prior.get("lineages", []):
            base = row["seed_base"]
            history.update(range(base + 1, base + 5))
            history.update(range(base + 100, base + 5100))
        if "evaluation_seed_start" in prior:
            for seed in range(prior["evaluation_seed_start"], prior["evaluation_seed_start"] + 200):
                history.update((seed, seed + 2**40))
    new = []
    for row in [*plan["lineages"], {"seed_base": plan["technical_seed_base"]}]:
        base = row["seed_base"]
        new.extend((base + 2, base + 3, base + 4))
        capacity = (
            plan["reserved_seed_capacity_per_lineage"]
            if row in plan["lineages"]
            else plan["technical_games"]
        )
        new.extend(range(base + 100, base + 100 + capacity))
    evaluation = plan["evaluation"]
    for seed in range(evaluation["seed_start"], evaluation["seed_start"] + 200):
        new.extend((seed, seed + 2**40))
    new.append(evaluation["bootstrap_seed"])
    require(len(new) == len(set(new)) and not history.intersection(new), "Seed overlap")
    intervals = [
        i
        for r in read("artifacts/phase70/legacy-seed-ledger.json")["entries"]
        for i in r["exact_recorded_intervals_inclusive"]
    ]
    ordered = sorted(new)
    for lo, hi in intervals:
        index = bisect_left(ordered, lo)
        require(index == len(ordered) or ordered[index] > hi, "Legacy seed overlap")
    result = {
        "overlap": 0,
        "historical_values": len(history),
        "files": len(files),
        "legacy_intervals": len(intervals),
        "reserved_values": len(new),
        "formal_training_seeds": 9000,
        "future_continuation_seeds_reserved": 6000,
        "future_evaluation_seeds": 200,
        "formal_evaluation_games_executed": 0,
        "evaluation_seeds_sha256": sha(
            json.dumps(
                list(range(evaluation["seed_start"], evaluation["seed_start"] + 200))
            ).encode()
        ),
    }
    write_json(ROOT / "seed-audit.json", result)
    return result
