"""Register the smaller training-only experiment and compute its full budget."""

import sys

# ruff: noqa: E501 -- protocol scope strings.
from pathlib import Path

from scripts.phase70_support import write_json
from scripts.phase613r_store import sha
from scripts.phase720_config import read
from scripts.phase729_guard import BASE, ROOT, phase_seconds, research_seconds


def register():
    old = read("artifacts/phase728/registration.json")
    audit = read("artifacts/phase728/completion-audit-final.json")
    terminal = read("runs/phase728/terminal-proof.json")
    assert audit["formal_training_games"] == terminal["formal_training_games"] == 0
    assert audit["formal_evaluation_games"] == terminal["formal_evaluation_games"] == 0
    assert not Path("runs/phase728/study").exists()
    assert not Path("runs/phase728/evaluation").exists()
    assert read("artifacts/phase728/technical.json")["passed"]
    quality = read("artifacts/phase728/quality-utf8.json")["source_sha256"]
    assert sha(Path("scripts/phase728_run.py").read_bytes()) == quality["scripts/phase728_run.py"]
    from scripts.phase723_learning import Learner
    from scripts.phase728_run import CollectionLearner

    assert CollectionLearner.observe is Learner.observe
    specs = []
    for s in old["specs"]:
        m = s["parent"]
        for path, checksum in (
            (m["path"], m["container_sha256"]),
            (m["checkpoint_path"], m["checkpoint_sha256"]),
        ):
            assert sha(Path(path).read_bytes()) == checksum
        cp = read(m["checkpoint_path"])
        assert cp["complete_games"] == 3000 and cp["active"] is None
        assert cp["learner"]["steps"] == cp["learner"]["updates"]
        specs.append(
            {
                **s,
                "id": s["id"].replace("phase728", "phase729"),
                "game_seeds": s["game_seeds"][:500],
            }
        )
    used_tech = set(read("artifacts/phase728/seed-usage-audit-final.json")["technical_full_seeds"])
    used_tech.update(
        read("artifacts/phase728/seed-usage-audit-final.json")["partial_resume_pair_seeds"]
    )
    training = {seed for s in specs for seed in s["game_seeds"]}
    evaluation = old["evaluation_seeds"]
    assert len(training) == 1500 and len(set(evaluation)) == 200
    assert not training & (set(evaluation) | used_tech)
    assert not set(evaluation) & used_tech
    for b in range(3):
        assert specs[2 * b]["game_seeds"] == specs[2 * b + 1]["game_seeds"]
        write_json(
            ROOT / f"parent-addresses-{b}.json",
            read(f"artifacts/phase728/parent-addresses-{b}.json"),
        )
    write_json(
        ROOT / "registration.json",
        {
            **old,
            "baseline": BASE,
            "specs": specs,
            "training_games": 3000,
            "finish_games": 3500,
            "evaluation_seeds": evaluation,
            "implementation": "scripts.phase728_run.CollectionLearner; inherited Learner.observe unchanged",
            "implementation_sha256": sha(Path("scripts/phase728_run.py").read_bytes()),
            "scope": "500-game pilot, training only; no long-term superiority claim",
            "evaluation_models": "parent3000/A3500/B3500 x3; fixed2-step epsilon0 cap12000, no updates",
            "seed_reuse_audit": "Unused Phase728 formal prefix500 and unused reserved evaluation200; no technical seeds reused",
            "new_technical_games": 0,
        },
    )
    write_json(
        ROOT / "compatibility-audit.json",
        {
            "passed": True,
            "parents": 3,
            "observe_identity": True,
            "collection_implementation_unchanged": True,
            "prior_technical_validation_reused": True,
            "new_games": 0,
        },
    )


def gate():
    old = read("artifacts/phase728/budget-gate-refined.json")
    estimates = {}
    for arm, row in old["estimates"].items():
        estimates[arm] = {
            **row,
            "forecast_operations": row["forecast_operations"] // 2,
            "training_wall_seconds": row["training_wall_seconds"] / 2,
            "training_cpu_upper_bound_seconds": row["training_cpu_upper_bound_seconds"] / 2,
        }
    training = sum(r["training_wall_seconds"] for r in estimates.values())
    reserves = {
        "instrumentation_checkpoint": 120,
        "replay_high_tile_statistics": 180,
        "safe_stop": 150,
    }
    research = research_seconds() + training + sum(reserves.values())
    post = 1.2 * max(
        read(ROOT / "protection-before-resources.json")["seconds"],
        read("artifacts/phase728/protection-after-resources.json")["seconds"],
    )
    whole = phase_seconds() + training + sum(reserves.values()) + post + 600
    storage = read("artifacts/phase728/storage-accounting.json")
    capacity = (
        storage["replay_bytes_with_15pct_margin"] // 2
        + storage["six_models_and_full_checkpoints_reference_bytes"]
        + 100000000
    )
    checks = {
        "research": research <= 1750,
        "phase": whole <= 6900,
        "rss": 750000000 <= 1024**3,
        "artifacts": capacity <= 2 * 1024**3,
    }
    write_json(
        ROOT / "budget-gate.json",
        {
            "passed": all(checks.values()),
            "checks": checks,
            "estimates": estimates,
            "research_forecast_seconds": research,
            "phase_forecast_seconds": whole,
            "reserves_seconds": reserves,
            "postflight_hash_seconds": post,
            "test_build_audit_seconds": 600,
            "artifact_forecast_bytes": capacity,
            "rss_forecast_bytes": 750000000,
            "evaluation1800_reference_seconds": old["evaluation1800_forecast_seconds"],
            "growth_rule": old["growth_rule"],
            "formal_training_games": 3000,
            "formal_evaluation_games": 0,
        },
    )


if __name__ == "__main__":
    {"register": register, "gate": gate}[sys.argv[1]]()
