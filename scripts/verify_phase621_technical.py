"""Audit the real technical runner's committed prefix, branches and checkpoint cursors."""

import json
from pathlib import Path

import numpy as np

from learning_2048_phase61.model import load_checkpoint
from scripts.analyze_phase621 import chains, check_game, replay_checked
from scripts.phase613_core import initial, streams
from scripts.phase621_support import ROOT, RUN, TECH_START, write_json


def main():
    prior = json.loads(Path("configs/phase618-plan.json").read_text())
    count = checkpoints = branches = 0
    for n, group in chains(RUN / "technical-runner-v3" / "records"):
        row = group[-1]
        seed = TECH_START + 500
        w, _ = load_checkpoint(prior["models"][n]["stage1"]["path"])
        w.flags.writeable = False
        chance, ties = streams(seed)
        p = row["prefix"]
        replayed = replay_checked(
            w, initial(chance), 0, False, 0, np.array(p["actions"], np.int8), chance, ties, True
        )
        for saved in group:
            check_game(saved["prefix"], replayed, p["actions"], 0, seed)
        if p["reached"]:
            step = len(p["actions"])
            for label in ("A", "B"):
                b = row[label]
                r = replay_checked(
                    w,
                    replayed[0][-1],
                    p["score"],
                    p["paid"],
                    step,
                    np.array(b["actions"], np.int8),
                    chance,
                    ties,
                    label == "B",
                )
                for saved in group:
                    if label in saved:
                        check_game(saved[label], r, b["actions"], step, seed, branch=True)
                branches += 1
        count += 1
        checkpoints += len(group)
    if count != 5:
        raise ValueError("Technical runner incomplete")
    write_json(
        ROOT / "technical-verification.json",
        {
            "games": count,
            "checkpoints": checkpoints,
            "branches": branches,
            "all_saved_actions_verified": True,
            "all_checkpoint_boards_scores_nodes_measurements_rng_verified": True,
        },
    )
    print(f"technical audit games={count} checkpoints={checkpoints} branches={branches}")


if __name__ == "__main__":
    main()
