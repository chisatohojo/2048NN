"""Preserve actual technical use and unexecuted formal reservations."""

from scripts.phase70_support import write_json
from scripts.phase720_config import read
from scripts.phase723_guard import ROOT

plan = read(ROOT / "plan.json")
write_json(
    ROOT / "seed-ledger.json",
    {
        "formal_specs": plan["specs"],
        "formal_game_seed_status": "reserved; no formal gameplay executed",
        "formal_initialization_status": "paired initialization audit only; no formal training",
        "evaluation_seeds": plan["evaluation_seeds"],
        "evaluation_status": "reserved, unused",
        "bootstrap_seed": plan["bootstrap_seed"],
        "technical_seeds": read(ROOT / "technical-amendment.json")["game_seeds"],
        "discarded_unsealed_seed": read(ROOT / "technical-recovery-policy.json")[
            "discarded_unsealed_seeds"
        ][0],
        "technical_status": "31 completed paired games/cell plus one discarded A attempt; used, never unused again",
    },
)
