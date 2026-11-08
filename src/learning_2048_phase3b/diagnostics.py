"""Terminal-log diagnosis only. Never invent an unrecorded first-hit time."""

from collections import Counter

import numpy as np


def diagnose(episodes):
    if not episodes:
        raise ValueError("Nonempty episode logs required")
    failures = [e for e in episodes if not e["won"] and not e["truncated"]]
    reached = [e for e in episodes if e["max_tile"] >= 1024]
    remaining = []
    for e in reached:
        first = e.get("first_1024_step")
        if first is not None:
            if type(first) is not int or not 0 <= first <= e["length"]:
                raise ValueError("Invalid recorded first-hit time")
            remaining.append(e["length"] - first)
    return {
        "games": len(episodes),
        "wins": sum(e["won"] for e in episodes),
        "completed_failures": len(failures),
        "failed_max_tile_counts": dict(
            sorted(Counter(str(e["max_tile"]) for e in failures).items())
        ),
        "censored_games": sum(e["truncated"] for e in episodes),
        "reached_1024": len(reached),
        "wins_after_1024": sum(e["won"] for e in reached),
        "win_rate_given_1024": sum(e["won"] for e in reached) / len(reached) if reached else None,
        "reach_inference": "Maximum tile cannot decrease under the original rules; stop at 2048. "
        "Final maximum >=1024 therefore identifies having reached 1024.",
        "remaining_steps_coverage": len(remaining),
        "reached_games_missing_first_hit": len(reached) - len(remaining),
        "mean_remaining_steps_after_1024": float(np.mean(remaining)) if remaining else None,
        "median_remaining_steps_after_1024": float(np.median(remaining)) if remaining else None,
        "remaining_steps_note": "Unknown when first_1024_step or per-step history is not recorded; "
        "episode length is not substituted and no replay fills missing records.",
    }
