"""Post-hoc, read-only replay of existing validation cases: declined immediate wins."""

import argparse
import json
from pathlib import Path

import numpy as np
from numba import njit

from learning_2048_phase3a.experiment import weight_hash
from learning_2048_phase3c.model import TraceTuple
from learning_2048_phase3c.protocol import validate, verify
from learning_2048_phase14 import kernel as old
from learning_2048_phase14.mechanics import line_tables
from learning_2048_phase14.protocol import sha, write_json


@njit(cache=True)
def inspect(weights, packed, rewards, chance, actions, initial=None):
    if initial is None:
        board = np.zeros(16, np.int8)
        board = old.spawn(board, chance[0, 0], chance[0, 1])
        board = old.spawn(board, chance[1, 0], chance[1, 1])
    else:
        board = initial.copy()
    opportunities = declined = strict = score = 0
    max_gap = 0.0
    for step in range(len(actions)):
        boards, gains, legal = old.candidates(board, packed, rewards)
        q = old.action_values(weights, boards, gains, legal)
        action = actions[step]
        if not legal[action] or q[action] != np.max(q):
            raise AssertionError("Replayed action is not the saved greedy legal policy")
        winning = np.zeros(4, np.bool_)
        best_win = -np.inf
        for a in range(4):
            if legal[a] and np.max(boards[a]) >= 11:
                winning[a] = True
                best_win = max(best_win, q[a])
        if winning.any():
            opportunities += 1
            if not winning[action]:
                declined += 1
                gap = q[action] - best_win
                strict += int(gap > 0)
                max_gap = max(max_gap, gap)
        score += gains[action]
        board = old.spawn(boards[action], chance[step + 2, 0], chance[step + 2, 1])
    return score, 1 << int(np.max(board)), opportunities, declined, strict, max_gap


def diagnose(root, output):
    plan = validate(json.loads(Path("configs/phase3c-plan.json").read_text()))
    verify(root, plan)
    raw = root / "objective-diagnostics.jsonl"
    totals = {}
    with raw.open("x", encoding="utf-8") as stream:
        for lam in plan["lambdas"]:
            arm = totals[str(lam)] = {
                "games": 0,
                "winning_opportunity_steps": 0,
                "declined_steps": 0,
                "strictly_preferred_nonwin_steps": 0,
                "games_with_decline": 0,
                "failed_after_decline": 0,
                "wins_after_decline": 0,
                "max_q_gap": 0.0,
                "per_learning_seed": {},
            }
            for seed in plan["training_seeds"]:
                folder = root / f"lambda-{lam}" / f"seed-{seed}"
                path = folder / "game-050000.npz"
                model = TraceTuple.load(path)
                saved = json.loads((folder / "checkpoint-050000.json").read_text())
                before = weight_hash(model), model.games, model.steps, model.feature_writes
                sub = {"games_with_decline": 0, "failed_after_decline": 0, "declined_steps": 0}
                for expected in saved["episodes"]:
                    episode = model.episode(expected["seed"])
                    actions = np.array(episode.pop("actions"), np.int8)
                    episode["action_counts"] = np.bincount(actions, minlength=4).tolist()
                    if episode != expected:
                        raise AssertionError("Post-hoc replay differs from fixed validation")
                    chance = np.random.default_rng(episode["seed"]).random(
                        (model.config.max_steps + 2, 2)
                    )
                    score, maximum, opp, decline, strict, gap = inspect(
                        model.weights, *line_tables(), chance, actions
                    )
                    if score != episode["score"] or maximum != episode["max_tile"]:
                        raise AssertionError("Observed replay board/score differs")
                    failed = not episode["won"]
                    arm["games"] += 1
                    arm["winning_opportunity_steps"] += opp
                    arm["declined_steps"] += decline
                    arm["strictly_preferred_nonwin_steps"] += strict
                    arm["games_with_decline"] += bool(decline)
                    arm["failed_after_decline"] += bool(decline and failed)
                    arm["wins_after_decline"] += bool(decline and not failed)
                    arm["max_q_gap"] = max(arm["max_q_gap"], gap)
                    sub["games_with_decline"] += bool(decline)
                    sub["failed_after_decline"] += bool(decline and failed)
                    sub["declined_steps"] += decline
                    stream.write(
                        json.dumps(
                            {
                                "lambda": lam,
                                "learning_seed": seed,
                                "game_seed": episode["seed"],
                                "opportunities": opp,
                                "declined": decline,
                                "strict": strict,
                                "max_q_gap": gap,
                                "won": episode["won"],
                            }
                        )
                        + "\n"
                    )
                if before != (weight_hash(model), model.games, model.steps, model.feature_writes):
                    raise AssertionError("Diagnosis modified model state")
                arm["per_learning_seed"][str(seed)] = sub
    result = {
        "post_hoc_descriptive": True,
        "arms": totals,
        "old_model_reruns": 0,
        "validation_replay_episodes": 4000,
        "additional_independent_games": 0,
        "learning_updates": 0,
        "main_comparisons_changed": False,
        "final_sets_used": False,
        "raw": raw.as_posix(),
        "raw_sha256": sha(raw),
        "source_sha256": sha(Path(__file__)),
        "limits": "Only the two new 50k arms, reused validation. No TD(0) per-step comparison. "
        "Higher predicted score values can reflect objective mismatch or value error; "
        "this does not identify which caused the between-algorithm difference. "
        "No action is overridden and no winning-move rule is added.",
    }
    write_json(output / "objective-diagnostics.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/phase3c"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/phase3c"))
    args = parser.parse_args()
    diagnose(args.root, args.output)
