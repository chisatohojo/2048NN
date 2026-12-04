"""Apply frozen research and whole-phase gates without shrinking the formal design."""

import json
from pathlib import Path

from scripts.phase70_support import write_json
from scripts.phase78_guard import bytes_used
from scripts.phase719_guard import ROOT, RUN, START_RESERVE_SECONDS, phase_elapsed, research_spent


def read(path):
    return json.loads(Path(path).read_bytes())


def main():
    config = read("configs/phase719-plan.json")
    plan = read("configs/phase718-plan.json")
    prior = read("artifacts/phase718/technical-gate.json")
    technical = read(ROOT / "technical.json")
    costs = read(ROOT / "paired-costs.json")
    protection = read(ROOT / "protection-before.json")
    assert protection["unchanged"] and technical["exact_training_and_resume"]
    assert technical["numerical"]["bitwise"] and costs["same_state_after_updates"]
    assert read(ROOT / "seed-audit.json")["formal_seeds_retained"]
    research = research_spent()
    assert research < config["technical_wall_limit_seconds"]
    training = prior["training_seconds"] * technical["training_ratio"]
    evaluation = prior["local_evaluation_seconds"] * costs["evaluation_ratio"]
    first = prior["first_generation_seconds"]
    reserve = plan["projection"]["reserve_seconds"]
    pending = training + evaluation + first + reserve
    preflight = read(ROOT / "protection-before-retry-resources.json")["seconds"]
    sources = read(ROOT / "baseline-files-before-resources.json")["seconds"]
    elapsed = phase_elapsed()
    phase_reserve = config["projection"]["postflight_and_close_extra_seconds"]
    postflight = (preflight + sources) * plan["projection"]["postflight_factor"]
    whole = elapsed + pending + postflight + phase_reserve
    rss = max(read(p)["peak_tree_rss_bytes"] for p in ROOT.glob("research-*-resources.json"))
    artifact_forecast = prior["forecast_artifact_bytes"] + bytes_used(ROOT, RUN)
    conditions = {
        "technical_equivalence": True,
        "research_forecast": research + pending <= plan["limits"]["forecast_seconds"],
        "phase_forecast": whole <= plan["limits"]["phase_soft_seconds"],
        "python_rss": rss <= plan["limits"]["python_rss_bytes"],
        "artifact_forecast": artifact_forecast <= plan["limits"]["artifact_bytes"],
    }
    result = {
        "passed": all(conditions.values()),
        "conditions": conditions,
        "training_seconds": training,
        "local_evaluation_seconds": evaluation,
        "first_generation_seconds": first,
        "technical_seconds": research,
        "reserve_seconds": reserve,
        "forecast_seconds": research + pending,
        "whole_phase_forecast_seconds": whole,
        "phase_elapsed_at_gate_seconds": elapsed,
        "phase_start_reserve_seconds": START_RESERVE_SECONDS,
        "postflight_hash_reserve_seconds": postflight,
        "test_build_replay_audit_reserve_seconds": phase_reserve,
        "forecast_artifact_bytes": artifact_forecast,
        "technical_peak_python_rss_bytes": rss,
        "training_ratio": technical["training_ratio"],
        "evaluation_ratio": costs["evaluation_ratio"],
        "baseline_local_training_evaluation_seconds": prior["training_seconds"]
        + prior["local_evaluation_seconds"],
        "optimized_local_training_evaluation_seconds": training + evaluation,
        "formal_training_games": 15000,
        "formal_evaluation_games": 2800,
        "formal_training_games_executed": 0,
        "formal_evaluation_games_executed": 0,
        "seed_plan_unchanged": True,
        "projection_rule": "maximum paired ratio, including slowdowns; no post-hoc cap",
    }
    write_json(ROOT / "technical-gate.json", result)
    print(
        f"Gate {'PASS' if result['passed'] else 'HOLD'}: research={research + pending:.2f}s, "
        f"phase={whole:.2f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
