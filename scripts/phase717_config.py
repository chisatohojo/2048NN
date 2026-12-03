"""Frozen Phase 7.16 settings and separately reserved Phase 7.17 streams."""

import subprocess
from bisect import bisect_left
from pathlib import Path

from scripts.phase70_support import write_json
from scripts.phase613r_store import sha
from scripts.phase710_config import frozen, require, source_sha
from scripts.phase716_config import PLAN as PRIOR_PLAN
from scripts.phase716_config import nested_seeds, read
from scripts.phase717_guard import BASE, ROOT, RUN
from scripts.phase717_learning import SECOND

PLAN = Path("configs/phase717-plan.json")
SOURCE = Path("configs/phase717-source.json")
STUDY = RUN / "study"
TECH = RUN / "technical"
ARCHITECTURES = ("mlp", "local")
SETTINGS = (
    "network",
    "parameters",
    "local_widths",
    "local_parameters",
    "reward_scale",
    "discount",
    "step_cap",
    "epsilon",
    "learning_rate",
    "batch",
    "capacity",
    "warmup",
    "update_every",
    "sync_every",
    "checkpoint_games",
    "potential_bound",
    "gradient_bound",
)


def lineage(architecture, number, base, games, cpu_limit, *, offset=100, label="phase717"):
    return {
        "id": f"{label}-{architecture}-{number:02d}",
        "architecture": architecture,
        "pair": number,
        "initialization_seed": base + (1 if architecture == "mlp" else 2),
        "exploration_seed": base + 3,
        "sampling_seed": base + 4,
        "game_seeds": list(range(base + offset, base + offset + games)),
        "cpu_limit_ns": round(cpu_limit * SECOND) if cpu_limit is not None else None,
    }


def specs(plan):
    for p in plan["pairs"]:
        for architecture in p["order"]:
            yield lineage(
                architecture,
                p["id"],
                p["seed_base"],
                plan["training_seed_prefix_capacity"],
                plan["cpu_seconds"],
            )


def evaluation_seeds(plan, technical=False):
    if technical:
        start, count = plan["technical_seed_base"] + 20000, plan["technical_evaluation_games"]
    else:
        start, count = plan["evaluation_seed_start"], plan["evaluation_games"]
    return list(range(start, start + count))


def registered():
    plan, _ = frozen(PLAN)
    lock, source = frozen(SOURCE)
    prior = read(PRIOR_PLAN)
    require(
        plan["baseline"] == BASE
        and plan["cpu_seconds"] == 60
        and plan["evaluation_games"] == 200
        and plan["evaluation_depth"] == 2
        and [p["id"] for p in plan["pairs"]] == list(range(1, 7))
        and [tuple(p["order"]) for p in plan["pairs"]] == [ARCHITECTURES, ARCHITECTURES[::-1]] * 3,
        "Registered study layout differs",
    )
    require(lock["plan_sha256"] == source_sha(PLAN), "Source lock does not match plan")
    require(lock["phase716_plan_sha256"] == source_sha(PRIOR_PLAN), "Phase 7.16 settings differ")
    for file, checksum in lock["source_sha256"].items():
        repo = subprocess.check_output(["git", "show", f"{source}:{file}"])
        require(
            sha(repo.replace(b"\r\n", b"\n")) == checksum == source_sha(Path(file)),
            f"Frozen source changed: {file}",
        )
    return {**plan, **{k: prior[k] for k in SETTINGS}}, source


def prior_generated_seeds(prior):
    for pair in prior["pairs"]:
        base = pair["seed_base"]
        yield from range(base + 1, base + 5)
        yield from range(base + 100, base + 100 + prior["training_games"])
    base = prior["technical_seed_base"]
    yield from range(base + 1, base + 5)
    yield from range(base + 100, base + 100 + prior["technical_training_games"])
    for start, count in (
        (prior["evaluation_seed_start"], prior["evaluation_games"]),
        (base + 200, prior["technical_evaluation_games"]),
    ):
        for seed in range(start, start + count):
            yield seed
            yield seed + 2**40


def seed_audit(plan):
    size = plan["training_seed_prefix_capacity"]
    created = [plan["bootstrap_seed"]]
    for row in plan["pairs"]:
        base = row["seed_base"]
        created.extend(range(base + 1, base + 5))
        created.extend(range(base + 100, base + 100 + size))
    base = plan["technical_seed_base"]
    created.extend(range(base + 1, base + 5))
    created.extend(range(base + 11, base + 15))
    created.extend(range(base + 100, base + 100 + plan["technical_fixed_games"]))
    created.extend(range(base + 1010, base + 1010 + size))
    for seed in [*evaluation_seeds(plan), *evaluation_seeds(plan, technical=True)]:
        created += [seed, seed + 2**40]
    require(len(created) == len(set(created)), "Duplicate seed or substream")
    ordered = sorted(created)
    ledger = Path("artifacts/phase70/legacy-seed-ledger.json")
    intervals = [
        (lo, hi)
        for entry in read(ledger)["entries"]
        for lo, hi in entry["exact_recorded_intervals_inclusive"]
    ]
    for lo, hi in intervals:
        index = bisect_left(ordered, lo)
        require(index == len(ordered) or ordered[index] > hi, "Legacy seed collision")
    previous = set(prior_generated_seeds(read(PRIOR_PLAN)))
    generated = len(previous)
    files = [f for f in Path("configs").glob("*.json") if f != PLAN]
    files += [f for f in Path("artifacts").rglob("*seed*.json") if ROOT not in f.parents]
    for file in files:
        previous.update(nested_seeds(read(file)))
    require(not previous.intersection(ordered), "Phase 7.17 stream collides with history")
    return {
        "new_stream_values": len(created),
        "legacy_intervals": len(intervals),
        "historical_explicit_or_generated": len(previous),
        "phase716_generated": generated,
        "compared_files": len(files),
        "overlap": 0,
        "formal_training_prefixes": 6,
        "formal_training_seed_capacity_per_pair": size,
        "formal_evaluation_seeds": plan["evaluation_games"],
    }


if __name__ == "__main__":
    write_json(ROOT / "seed-audit.json", seed_audit(read(PLAN)))
