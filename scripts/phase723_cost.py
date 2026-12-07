"""Core execution calibration on sealed technical tapes, without new Game starts."""

import time
from pathlib import Path

import numpy as np
import torch

from learning_2048_phase6.kernel import candidates
from scripts.phase70_support import write_json
from scripts.phase613r_store import Store, sha
from scripts.phase712_replay import replay
from scripts.phase720_config import read
from scripts.phase723_guard import ROOT, RUN
from scripts.phase723_learning import Learner, search
from scripts.phase723_technical import guard, same


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    plan = read(ROOT / "plan.json")
    result = {}
    for s in plan["technical_specs"]:
        s = {**s, "game_seeds": read(ROOT / "technical-amendment.json")["game_seeds"]}
        learner = Learner(s, plan)
        game_seconds = []
        moves = []
        fixtures = []
        for _, row in Store(RUN / "technical" / s["id"] / "games").iter_records():
            game = row["game"]
            pre, after, _, tape, _ = replay(game, 12000)
            start = time.perf_counter()
            for i, (a, post) in enumerate(zip(after, pre[1:], strict=True)):
                ch = candidates(pre[i])
                assert learner.act(ch) == int(tape[i] & 3)
                learner.observe(a, post)
            game_seconds.append(time.perf_counter() - start)
            moves.append(len(after))
            fixtures.extend(pre[j].copy() for j in np.linspace(0, len(after) - 1, 4, dtype=int))
            guard()
        raw = learner.raw()
        seconds = []
        for i in np.linspace(0, len(fixtures) - 1, 64, dtype=int):
            ch = candidates(fixtures[i])
            search(ch, raw, s["table"], 2)
            start = time.perf_counter()
            search(ch, raw, s["table"], 2)
            seconds.append(time.perf_counter() - start)
        state = learner.snapshot()
        store = Store(RUN / "technical-checkpoints" / s["cell"])
        ref = store.save(0, 0, {"id": s["cell"], "learner": state, "weights_sha256": sha(raw)})
        saved = store.load()[0][1]
        recovered = Learner(s, plan)
        recovered.restore(saved["learner"])
        same(learner, recovered)
        assert recovered.raw() == raw
        # Independent terminal target check on an explicitly nonmergeable static board.
        terminal = np.array([1, 2, 3, 4, 3, 4, 1, 2, 1, 2, 3, 4, 3, 4, 1, 2], np.int8)
        assert not candidates(terminal)[2].any()
        assert float(learner.targets(learner.online, terminal[None])[0]) == 0
        result[s["cell"]] = {
            "games": len(moves),
            "moves": sum(moves),
            "updates": learner.updates,
            "core_game_seconds_mean": float(np.mean(game_seconds)),
            "core_game_seconds_p75": float(np.percentile(game_seconds, 75)),
            "moves_per_game_mean": float(np.mean(moves)),
            "moves_per_game_p95": float(np.percentile(moves, 95)),
            "two_step_seconds_mean": float(np.mean(seconds)),
            "two_step_seconds_p95": float(np.percentile(seconds, 95)),
            "checkpoint_bytes": (Path(store.root) / ref["data"]).stat().st_size,
            "checkpoint_disk_restore_exact": True,
            "terminal_target_zero": True,
            "weights_sha256": sha(raw),
            "new_games": 0,
        }
        print(s["cell"], result[s["cell"]], flush=True)
    write_json(ROOT / "cost-calibration.json", result)


if __name__ == "__main__":
    main()
