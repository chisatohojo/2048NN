"""Registered architecture study, seed inventory and immutable source checks."""

import json
import subprocess
from bisect import bisect_left
from pathlib import Path

from learning_2048.afterstate import local_value, value
from scripts.phase70_support import write_json
from scripts.phase613r_store import sha
from scripts.phase710_config import frozen, require, source_sha
from scripts.phase713_run import FROZEN
from scripts.phase716_guard import BASE, ROOT, RUN

PLAN = Path("configs/phase716-plan.json")
SOURCE = Path("configs/phase716-source.json")
STUDY = RUN / "study"
TECH = RUN / "technical"
ARCHITECTURES = ("mlp", "local")


def read(path):
    return json.loads(path.read_bytes())


def specs(plan):
    for row in plan["pairs"]:
        yield from paired_specs(row["id"], row["seed_base"], plan["training_games"])


def paired_specs(number, base, games):
    for offset, architecture in enumerate(ARCHITECTURES, 1):
        yield {
            "id": f"phase716-{architecture}-{number}",
            "pair": number,
            "architecture": architecture,
            "initialization_seed": base + offset,
            "exploration_seed": base + 3,
            "sampling_seed": base + 4,
            "game_seeds": list(range(base + 100, base + 100 + games)),
        }


def evaluation_seeds(plan, technical=False):
    if technical:
        start, count = plan["technical_seed_base"] + 200, plan["technical_evaluation_games"]
    else:
        start, count = plan["evaluation_seed_start"], plan["evaluation_games"]
    return list(range(start, start + count))


def registered():
    plan, _ = frozen(PLAN)
    lock, source = frozen(SOURCE)
    prior = read(Path("configs/phase713-plan.json"))
    require(
        plan["baseline"] == BASE
        and all(plan[k] == prior[k] for k in FROZEN)
        and plan["parameters"] == value.PARAMETERS
        and plan["local_parameters"] == local_value.PARAMETERS
        and plan["local_widths"] == list(map(list, local_value.WIDTHS))
        and plan["discount"] == 1.0
        and plan["training_games"] == 1000
        and plan["evaluation_games"] == 200
        and len(plan["pairs"]) == 3,
        "Registered comparison or training settings differ",
    )
    require(lock["plan_sha256"] == source_sha(PLAN), "Source lock does not match plan")
    for filename, checksum in lock["source_sha256"].items():
        raw = subprocess.check_output(["git", "show", f"{source}:{filename}"])
        require(
            sha(raw.replace(b"\r\n", b"\n")) == checksum == source_sha(Path(filename)),
            f"Frozen source changed: {filename}",
        )
    return plan, source


def nested_seeds(obj, mode=False):
    if isinstance(obj, dict):
        for key, value_ in obj.items():
            yield from nested_seeds(value_, "seed" in key.lower())
    elif isinstance(obj, list):
        for item in obj:
            yield from nested_seeds(item, mode)
    elif mode and (type(obj) is int or isinstance(obj, str) and obj.isdecimal()):
        yield int(obj)


def seed_audit(plan):
    created = [plan["bootstrap_seed"]]
    for row in [*plan["pairs"], {"seed_base": plan["technical_seed_base"]}]:
        base = row["seed_base"]
        length = plan["training_games"] if "id" in row else plan["technical_training_games"]
        created.extend(range(base + 1, base + 5))
        created.extend(range(base + 100, base + 100 + length))
    games = evaluation_seeds(plan) + evaluation_seeds(plan, True)
    created += games + [seed + 2**40 for seed in games]
    require(len(created) == len(set(created)), "Duplicate new seed or substream")
    ordered = sorted(created)
    ledger = Path("artifacts/phase70/legacy-seed-ledger.json")
    intervals = [
        (lo, hi)
        for row in read(ledger)["entries"]
        for lo, hi in row["exact_recorded_intervals_inclusive"]
    ]
    for lo, hi in intervals:
        offset = bisect_left(ordered, lo)
        require(offset == len(ordered) or ordered[offset] > hi, "Legacy seed collision")
    records = sorted(
        {
            p
            for directory in (Path("configs"), Path("artifacts"))
            for p in directory.rglob("*.json")
            if p != PLAN
            and ROOT not in p.parents
            and (directory.name == "configs" or "seed" in p.name.lower())
        }
    )
    historical = set()
    for path in records:
        historical.update(nested_seeds(read(path)))
    require(not historical.intersection(created), "Historical seed collision")
    return {
        "unique_new_seeds_and_substreams": len(created),
        "legacy_intervals": len(intervals),
        "legacy_ledger_sha256": sha(ledger.read_bytes()),
        "files_checked": len(records),
        "explicit_historical_seed_values": len(historical),
        "overlap": 0,
        "formal_training_unique": 3000,
        "formal_evaluation_unique": 200,
    }


if __name__ == "__main__":
    write_json(ROOT / "seed-audit.json", seed_audit(read(PLAN)))
