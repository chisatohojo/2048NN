"""Conservative full-count forecast from core-only technical calibration."""

import math

from scripts.phase70_support import write_json
from scripts.phase720_config import read
from scripts.phase723_guard import ROOT, phase_seconds, research_seconds

calibration = read(ROOT / "cost-calibration.json")
# Twofold trajectory growth margin: past local training B grew 165.511 ->323.244
# moves/game across1000-game blocks. This changes cost estimates, not game limits.
training = {c: r["core_game_seconds_p75"] * 2 * 500 * 3 for c, r in calibration.items()}
reference = read("artifacts/phase721/results.json")["conditions"]
evaluation_moves = max(
    r["mean_moves"] for name, r in reference.items() if name.startswith("phase720")
)
evaluation = {
    c: r["two_step_seconds_mean"] * evaluation_moves * 200 * 3 for c, r in calibration.items()
}
checkpoint = 30.0
journal = 100.0
replay_statistics_safe_stop = 180.0
research = (
    research_seconds()
    + sum(training.values())
    + sum(evaluation.values())
    + checkpoint
    + journal
    + replay_statistics_safe_stop
)
hash_reserve = read(ROOT / "protection-before-resources.json")["seconds"] * 1.4
whole = phase_seconds() + hash_reserve + (research - research_seconds()) + 600
rss = max(read(p)["peak_tree_rss_bytes"] for p in ROOT.glob("*-resources.json"))
artifacts = sum(r["checkpoint_bytes"] * 6 for r in calibration.values()) + 100000000 + 100000000
checks = {
    "research": research <= 1750,
    "whole_phase": whole <= 6900,
    "rss": rss <= 1024**3,
    "artifacts": artifacts <= 2 * 1024**3,
}
write_json(
    ROOT / "budget-gate.json",
    {
        "passed": all(checks.values()),
        "checks": checks,
        "research_forecast_seconds": research,
        "phase_forecast_seconds": whole,
        "training_seconds": training,
        "evaluation_seconds": evaluation,
        "evaluation_moves_per_game_reference": evaluation_moves,
        "trajectory_growth_factor": 2,
        "checkpoint_reserve_seconds": checkpoint,
        "journal_reserve_seconds": journal,
        "replay_statistics_safe_stop_seconds": replay_statistics_safe_stop,
        "hash_reserve_seconds": hash_reserve,
        "final_audit_reserve_seconds": 600,
        "peak_measured_rss_bytes": rss,
        "artifact_forecast_bytes": math.ceil(artifacts),
        "formal_training_games": 6000,
        "formal_evaluation_games": 2400,
        "rule": (
            "P75 core training x2 growth; mean2-step cost x historical local-Neural2 "
            "maximum mean moves; full counts, same optimizer"
        ),
        "scope": (
            "Cost extrapolation, not performance prediction; "
            "validation overhead excluded from core game costs"
        ),
    },
)
print(checks, research, whole, flush=True)
