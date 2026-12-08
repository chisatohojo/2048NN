"""Separate steady training cost from reference and compatibility assertions."""

import time

# ruff: noqa: E501 -- measurement scope label.
import numpy as np
import torch

from learning_2048.afterstate.game import Game
from learning_2048_phase6.kernel import candidates
from learning_2048_phase14.mechanics import PATTERNS
from scripts.phase70_support import write_json
from scripts.phase613r_store import Store
from scripts.phase720_config import read
from scripts.phase723_learning import indices
from scripts.phase728_guard import ROOT, RUN
from scripts.phase728_run import CollectionLearner


def main():
    reg = read(ROOT / "registration.json")
    rows = []
    for i, spec in enumerate(reg["specs"]):
        cp = read(spec["parent"]["checkpoint_path"])
        learner = CollectionLearner(cp["learner"]["spec"], read("artifacts/phase723/plan.json"))
        learner.depth = spec["depth"]
        learner.restore(cp["learner"])
        w = learner.online.weight.detach().numpy()
        hits = np.zeros(w.shape, np.uint32)
        changed = np.zeros(w.shape, np.uint8)
        ranks = np.zeros((17, 18), np.uint64)
        rr = np.arange(17)
        game = Game(reg["technical_seeds"][13 + i], 12000)
        updates = []
        behavior = td = 0.0
        cpu = time.process_time()
        wall = time.perf_counter()
        while not game.done:
            ch = candidates(game.board)
            t = time.perf_counter()
            action = learner.act(ch)
            behavior += time.perf_counter() - t
            after, _ = game.apply(action, ch)
            ids = indices(after[None])[0]
            before = w[rr, ids].copy()
            t = time.perf_counter()
            updates.append(learner.observe(after, game.board))
            td += time.perf_counter() - t
            hits[rr, ids] += 1
            changed[rr, ids] |= (before != w[rr, ids]).astype(np.uint8)
            ranks[rr, np.minimum(after[PATTERNS].max(axis=1), 17)] += 1
        row = {
            "id": f"cost-{i}",
            "depth": spec["depth"],
            "steps": len(game.tape),
            "cpu_seconds": time.process_time() - cpu,
            "wall_seconds": time.perf_counter() - wall,
            "behavior_seconds": behavior,
            "TD_seconds": td,
            "game": game.record(spec["id"], i),
            "updates": updates,
        }
        Store(RUN / "cost-probes").save(i, 0, row)
        rows.append({k: v for k, v in row.items() if k not in ("game", "updates")})
    write_json(
        ROOT / "cost-probes.json",
        {
            "rows": rows,
            "full_games": 6,
            "source": "Post-tests, no reference/bitwise comparison in timed loop; inherited behavior/TD plus actual-game instrumentation; parent CP unchanged",
        },
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    main()
