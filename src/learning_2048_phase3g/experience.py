"""Same Phase 3F streams with frozen teacher choice; occupancy over visited states."""

from dataclasses import replace

import numpy as np

from learning_2048_phase3f.experience import frozen_game


def game(teachers, mix, seed, *, max_steps=2000):
    if mix == "p05":
        return frozen_game(teachers, seed, max_steps=max_steps)
    if mix not in ("p0", "p1"):
        raise ValueError("Only the three registered teacher mixtures are allowed")
    teacher = "A0" if mix == "p0" else "B1"
    fixed = {"A0": teachers[teacher], "B1": teachers[teacher]}
    return replace(frozen_game(fixed, seed, max_steps=max_steps), teacher=teacher)


def diagnostic(experience):
    r = experience.record()
    zeros = (experience.states[: experience.length] == 0).sum(axis=1)
    return {
        "games": 1,
        "score_sum": r["score"],
        "wins": int(r["won"]),
        "reached_1024": int(r["max_tile"] >= 1024),
        "steps": r["length"],
        "bonus_events": r["first_win_events"],
        "truncated": int(r["truncated"]),
        "max_tile_hist": {str(r["max_tile"]): 1},
        "empty_cells_hist": np.bincount(zeros, minlength=17).astype(int).tolist(),
    }


def add(total, entry):
    for key in ("games", "score_sum", "wins", "reached_1024", "steps", "bonus_events", "truncated"):
        total[key] += entry[key]
    for key, count in entry["max_tile_hist"].items():
        total["max_tile_hist"][key] = total["max_tile_hist"].get(key, 0) + count
    total["empty_cells_hist"] = [
        a + b for a, b in zip(total["empty_cells_hist"], entry["empty_cells_hist"], strict=True)
    ]


def empty_diagnostic():
    return {
        "games": 0,
        "score_sum": 0,
        "wins": 0,
        "reached_1024": 0,
        "steps": 0,
        "bonus_events": 0,
        "truncated": 0,
        "max_tile_hist": {},
        "empty_cells_hist": [0] * 17,
    }
