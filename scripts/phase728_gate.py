"""Conservative gate uses measured steady behavior and TD timing, not compilation probes."""
# ruff: noqa: E501 -- exact forecast scope labels.

from scripts.phase70_support import write_json
from scripts.phase720_config import read
from scripts.phase728_guard import ROOT, phase_seconds, research_seconds


def main():
    t = read(ROOT / "technical.json")
    assert t["passed"]
    estimates = {}
    for depth, arm in ((1, "A"), (2, "B")):
        rows = [r for r in t["rows"] if r["depth"] == depth]
        moves = sum(r["steps"] for r in rows)
        per_step = sum(r["behavior_seconds"] + r["TD_seconds"] for r in rows) / moves
        bound = max(r["steps"] for r in rows) * 2
        estimates[arm] = {
            "technical_games": len(rows),
            "observed_mean_steps": moves / len(rows),
            "observed_max_steps": bound / 2,
            "forecast_steps_per_game": bound,
            "forecast_operations": 3000 * bound,
            "behavior_seconds_per_step": sum(r["behavior_seconds"] for r in rows) / moves,
            "TD_seconds_per_step": sum(r["TD_seconds"] for r in rows) / moves,
            "steady_wall_seconds_per_step": per_step,
            "training_wall_seconds": 3000 * bound * per_step,
            "training_cpu_upper_bound_seconds": 3000 * bound * per_step,
            "cpu_note": "Conservative upper bound from measured operation wall time; full technical CPU includes compilation, reference and bitwise compatibility checks and is separately recorded",
        }
    training = sum(x["training_wall_seconds"] for x in estimates.values())
    reserves = {
        "instrumentation_checkpoint": 120,
        "replay_high_tile_statistics": 180,
        "safe_stop": 150,
    }
    ref = read("artifacts/phase727/results.json")["stages"]["3000"]
    ev = (
        1800
        * max(
            r["mean_moves"]
            for r in read("artifacts/phase727/results.json")["conditions"].values()
            if r["model"]["kind"] == "D"
        )
        * 2
        * ref["mean_inference_ms"]
        / 1000
    )
    prior = research_seconds()
    train = prior + training + sum(reserves.values())
    full = train + ev + 120
    post = (
        max(
            read(ROOT / "protection-before-resources.json")["seconds"],
            read("artifacts/phase727/protection-after-resources.json")["seconds"],
        )
        * 1.2
    )
    whole_train = phase_seconds() + training + sum(reserves.values()) + post + 600
    whole_full = whole_train + ev + 120
    mode = (
        "I"
        if full <= 1750 and whole_full <= 6900
        else "II"
        if train <= 1750 and whole_train <= 6900
        else "HOLD"
    )
    write_json(
        ROOT / "budget-gate.json",
        {
            "mode": mode,
            "passed": mode != "HOLD",
            "estimates": estimates,
            "growth_rule": "Twice maximum observed game length per arm; measured pooled steady behavior+TD per operation; no compilation/reference/compatibility costs extrapolated into formal games",
            "prior_research_seconds": prior,
            "training_only_research_forecast_seconds": train,
            "full_research_forecast_seconds": full,
            "training_only_phase_forecast_seconds": whole_train,
            "full_phase_forecast_seconds": whole_full,
            "evaluation1800_forecast_seconds": ev,
            "postflight_hash_seconds": post,
            "test_build_final_audit_seconds": 600,
            "reserves_seconds": reserves,
            "rss_forecast_bytes": 750000000,
            "artifact_forecast_bytes": 700000000,
            "formal_training_games_executed": 0,
            "formal_evaluation_games_executed": 0,
            "training_results_seen_before_mode_selection": False,
        },
    )


if __name__ == "__main__":
    main()
