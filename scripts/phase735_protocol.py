# ruff: noqa: E501 -- explicit protocol definitions and units.
"""Preregister the TD comparison and choose its mode before formal transitions."""

import sys
from pathlib import Path

from scripts.phase70_support import write_json
from scripts.phase613r_store import sha
from scripts.phase716_config import nested_seeds
from scripts.phase717_config import prior_generated_seeds
from scripts.phase720_config import read
from scripts.phase735_experiment import START, learner, parents
from scripts.phase735_guard import BASE, ROOT, phase_seconds, research_seconds


def register():
    history = set(prior_generated_seeds(read("configs/phase716-plan.json")))
    for base in ("configs", "artifacts"):
        for p in Path(base).rglob("*.json"):
            if "phase735" not in p.parts and any(
                k in p.name for k in ("plan", "seed", "registration", "handoff")
            ):
                history.update(nested_seeds(read(p)))
    blocks = {
        str(b): {"normal": START + b * 1000000, "technical": START + 100000000 + b * 1000000}
        for b in range(3)
    }
    seeds = list(range(START + 200000000, START + 200000200))
    ranges = [
        (r[k], r[k] + (300001 if k == "normal" else 10000)) for r in blocks.values() for k in r
    ]
    ranges.append((seeds[0], seeds[-1] + 1))
    assert all(not any(lo <= s < hi for s in history) for lo, hi in ranges)
    for row in read("artifacts/phase70/legacy-seed-ledger.json")["entries"]:
        assert all(
            hi <= a or lo > b
            for lo, hi in ranges
            for a, b in row["exact_recorded_intervals_inclusive"]
        )
    pp = parents()
    for p in pp:
        for arm in ("A", "B"):
            agent, cp = learner(p, arm)
            assert cp["complete_games"] == 5000 and sha(agent.raw()) == p["model_sha256"]
    write_json(
        ROOT / "registration.json",
        {
            "baseline": BASE,
            "parents": pp,
            "blocks": blocks,
            "evaluation_seeds": seeds,
            "bootstrap_seed": START + 300000000,
            "bootstrap_draws": 20000,
            "reserved_ranges_half_open": ranges,
            "historical_seed_overlap": 0,
            "exploration": "Exact parent checkpoint exploration RNG continuation, same initial state within pair; environment seeds matched by episode ordinal",
            "TD": {
                "A": "Original Phase723 observe: max_a[r/1024+V(afterstate)] on actual spawned board",
                "B": "y(u_t)=sum(k=1..5) r_(t+k)/1024 + V_preupdate(u_(t+5)); exclude r_t; natural terminal shortened rewards and zero bootstrap",
            },
            "update_order": "Actor and actual spawn first, enqueue u_n with its generating reward. At six entries update oldest once using five future rewards and newest value before that update. Natural terminal drains oldest first with zero bootstrap. Repeated boards at distinct steps remain distinct records.",
            "partial_budget": "No synthetic terminal: preserve active game, full RNG, unsealed episode update log and <=5 immature afterstates/rewards/experience IDs in learner snapshot; never acquire missing rewards",
            "training": {
                "models": 6,
                "pairs": 3,
                "transitions_per_model": 300000,
                "total_transitions": 1800000,
                "normal_start_probability": 1,
                "depth": 1,
                "epsilon": 0.1,
                "alpha": 0.1,
                "gamma": 1,
                "reward_divisor": 1024,
                "parameters": 1114112,
            },
            "stability": read("artifacts/phase731/registration.json")["stability"],
            "stability_precision": "Preserve original unrounded thresholds (displayed 56.57 and 3.66), including point/weight/nonfinite limits; no relaxation",
            "evaluation": {
                "models": 9,
                "games": 1800,
                "games_per_model": 200,
                "depth": 2,
                "epsilon": 0,
                "updates": False,
                "step_cap": 12000,
                "normal_start_only": True,
            },
            "primary": "B-A paired merge score; SUCCESS iff common-seed95 lower>0 and all3 paired lineage differences>0; otherwise HOLD",
            "statistics": "Shared200-seed paired percentile95 (20000 draws), separate3-lineage t(df2) reference95; secondary comparisons descriptive, unadjusted",
            "interpretation": "Contrast changes horizon, target policy and update delay; not an isolated causal effect of step count; matched real transitions, not matched CPU",
            "learning_source_sha256": sha(Path("scripts/phase735_learning.py").read_bytes()),
            "original_learner_sha256": sha(Path("scripts/phase723_learning.py").read_bytes()),
            "safety": {
                "research": 1800,
                "phase": 7200,
                "cores": 2,
                "rss": 1073741824,
                "bytes": 2147483648,
                "gate_research": 1750,
                "gate_phase": 6900,
            },
        },
    )


def gate():
    tech = read(ROOT / "technical-audit.json")
    assert (
        sha(Path("scripts/phase735_learning.py").read_bytes())
        == read(ROOT / "registration.json")["learning_source_sha256"]
    )
    before = read(ROOT / "protection-before-resources.json")
    assert (
        tech["passed"]
        and read(ROOT / "technical-storage-audit.json")["passed"]
        and before["returncode"] == 0
    )
    per_arm = {
        a: tech["benchmarks"][a]["seconds"] / tech["benchmarks"][a]["transitions"] * 900000 * 1.5
        for a in ("A", "B")
    }
    cpu = {
        a: tech["benchmarks"][a]["cpu_seconds"]
        / tech["benchmarks"][a]["transitions"]
        * 900000
        * 1.5
        for a in ("A", "B")
    }
    evaluation = read("artifacts/phase734/research-evaluation-resources.json")["seconds"] * 1.5
    reserves = {
        "checkpoint_queue_save": 120,
        "monitoring": 60,
        "replay_statistics": 240,
        "safe_stop": 150,
    }
    train = research_seconds() + sum(per_arm.values()) + sum(reserves.values())
    post = before["seconds"] * 1.2
    whole = phase_seconds() + sum(per_arm.values()) + sum(reserves.values()) + post + 600
    storage = max(
        1800000000,
        sum(v["bytes"] for v in tech["benchmarks"].values()) / 32768 * 1800000 * 1.3 + 350000000,
    )
    mode = (
        "I"
        if train + evaluation <= 1750 and whole + evaluation <= 6900
        else "II"
        if train <= 1750 and whole <= 6900
        else "HOLD"
    )
    if storage > 2 * 1024**3 or max(v["rss"] for v in tech["benchmarks"].values()) * 1.3 > 1024**3:
        mode = "HOLD"
    write_json(
        ROOT / "budget-gate.json",
        {
            "mode": mode,
            "passed": mode != "HOLD",
            "training_wall_by_arm": per_arm,
            "training_cpu_by_arm": cpu,
            "evaluation_seconds": evaluation,
            "reserves": reserves,
            "research_training_seconds": train,
            "research_full_seconds": train + evaluation,
            "phase_training_seconds": whole,
            "phase_full_seconds": whole + evaluation,
            "postflight_hash_seconds": post,
            "artifact_forecast_bytes": int(storage),
            "rss_forecast_bytes": 800000000,
            "fixed_before_formal_training": True,
        },
    )
    write_json(
        ROOT / "formal-source.json",
        {
            p.name: sha(p.read_bytes())
            for p in (Path("scripts/phase735_learning.py"), Path("scripts/phase735_experiment.py"))
        },
    )


if __name__ == "__main__":
    {"register": register, "gate": gate}[sys.argv[1]]()
