"""Budget gate using completed inventory timing and fixed diagnostic scope."""

from scripts.phase70_support import write_json
from scripts.phase720_config import read
from scripts.phase722_guard import ROOT, phase_seconds, research_seconds

before = read(ROOT / "protection-before-resources.json")["seconds"]
plan = read(ROOT / "registration.json")
research = research_seconds() + plan["research_forecast_seconds"]
whole = phase_seconds() + before * 1.4 + plan["research_forecast_seconds"] + 600
passed = research <= 1750 and whole <= 6900
write_json(
    ROOT / "budget-gate.json",
    {
        "passed": passed,
        "research_forecast_seconds": research,
        "phase_forecast_seconds": whole,
        "postflight_hash_reserve_seconds": before * 1.4,
        "final_audit_reserve_seconds": 600,
        "rss_forecast_bytes": 850000000,
        "artifact_forecast_bytes": 200000000,
        "new_training_games": 0,
        "new_evaluation_games": 0,
    },
)
print(f"passed={passed}; research={research:.2f}; whole={whole:.2f}", flush=True)
