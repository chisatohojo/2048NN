"""Seal the consumed unsealed technical seed; never reuse it for gameplay."""

from scripts.phase70_support import write_json
from scripts.phase720_config import read
from scripts.phase723_guard import ROOT

seeds = read(ROOT / "technical-amendment.json")["game_seeds"]
write_json(
    ROOT / "technical-recovery-policy.json",
    {
        "discarded_unsealed_seeds": [seeds[26]],
        "reason": "technical assertion compared replay batch mean with individual terminal target",
        "sealed_completed_A_games": 26,
        "reexecute_completed_games": False,
        "restore": "saved transitions plus exploration/sampling consumption; no Game starts",
        "new_common_technical_games_per_cell": 31,
        "unsealed_consumed_attempts": 1,
        "formal_conditions_and_counts_unchanged": True,
    },
)
