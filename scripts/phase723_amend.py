"""Additional technical-only seeds: the first12 games had not reached warmup."""

from scripts.phase70_support import write_json
from scripts.phase720_config import read
from scripts.phase723_guard import ROOT

plan = read(ROOT / "plan.json")
start = plan["technical_specs"][0]["game_seeds"][0]
games = list(range(start, start + 32))
formal = {s for row in plan["specs"] for s in row["game_seeds"]}
assert not formal.intersection(games)
assert not set(plan["evaluation_seeds"]).intersection(games)
write_json(
    ROOT / "technical-amendment.json",
    {
        "reason": "first A twelve games yielded999 moves, below1024 replay warmup",
        "game_seeds": games,
        "technical_games": 128,
        "formal_training_games": 6000,
        "formal_evaluation_games": 2400,
        "learning_settings_unchanged": True,
        "recovery": "read sealed game tapes; never start completed games again",
        "seed_domain": "new technical prefix, disjoint from formal and history",
    },
)
