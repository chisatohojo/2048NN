"""Audit every sealed technical game; keep formal outcomes explicitly unmeasured."""

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from scripts.analyze_phase713 import verified_replay
from scripts.analyze_phase716 import summarize_games
from scripts.phase70_support import write_json
from scripts.phase613r_store import Store
from scripts.phase720_config import read
from scripts.phase723_guard import ROOT, RUN
from scripts.phase723_learning import Learner


def main():
    assert not read(ROOT / "budget-gate.json")["passed"]
    assert not (RUN / "formal").exists()
    plan = read(ROOT / "plan.json")
    starts = {}
    result = {}
    fig = Figure(figsize=(10, 5), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    count = 0
    for cell in "ABCD":
        games = []
        slots = []
        for ref, row in Store(RUN / "technical" / f"{cell}-0" / "games").iter_records():
            game = row["game"]
            slot = ref["index"]
            verified_replay(game, plan, f"{cell}-0", slot, game["seed"])
            assert starts.setdefault(game["seed"], game["start"]["board"]) == game["start"]["board"]
            games.append(game)
            slots.append(slot)
            count += 1
        assert len(games) == 31
        stored = Store(RUN / "technical-checkpoints" / cell).load()[0][1]
        learner = Learner(stored["learner"]["spec"], plan)
        learner.restore(stored["learner"])
        delta = np.frombuffer(learner.raw(), np.float32).astype(float) - np.frombuffer(
            learner.initial, np.float32
        )
        result[cell] = {
            **summarize_games(games),
            "parameter_change_l2": float(np.linalg.norm(delta)),
            "cumulative_changed_parameter_fraction": float(np.mean(delta != 0)),
            "updates": learner.updates,
            "moves": learner.steps,
            "nonfinite_parameters": int(np.sum(~np.isfinite(delta))),
            "scope": "one technical initialization; not500-game independent performance",
        }
        ax.plot(np.arange(1, 32), [g["score"] for g in games], label=cell, alpha=0.8)
    ax.set(
        xlabel="Technical episode ordinal (discarded seed excluded)",
        ylabel="Training score",
        title="Technical calibration only: formal factorial experiment HOLD",
    )
    ax.legend()
    fig.savefig(ROOT / "technical-curve.png", dpi=150)
    write_json(
        ROOT / "technical-results.json",
        {
            "cells": result,
            "replays_verified": count,
            "common_start_boards": len(starts),
            "sealed_technical_games": 124,
            "discarded_unsealed_attempts": 1,
            "formal_training_games": 0,
            "formal_evaluation_games": 0,
            "formal_performance": None,
            "main_effects": None,
            "interaction": None,
            "statistical_intervals": None,
        },
    )


if __name__ == "__main__":
    main()
