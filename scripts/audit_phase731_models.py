"""Restore frozen states without playing games or updating parameters."""

import random
from pathlib import Path

import numpy as np
import torch

from scripts.phase70_support import write_json
from scripts.phase613r_store import sha
from scripts.phase720_config import read
from scripts.phase726_run import restore_rng, tuples, unpack
from scripts.phase728_run import CollectionLearner
from scripts.phase731_evaluate import verify
from scripts.phase731_guard import ROOT


def main():
    h = verify()
    checked = []
    for m in h["models"]:
        cp = read(m["checkpoint_path"])
        assert cp["complete_games"] == m["training_games"]
        assert cp["active"] is None and not cp["pending_updates"]
        learner = CollectionLearner(cp["learner"]["spec"], read("artifacts/phase723/plan.json"))
        learner.depth = 1
        learner.restore(cp["learner"])
        restore_rng(cp)
        assert sha(learner.raw()) == m["model_sha256"]
        assert random.getstate() == tuples(cp["python_rng"])
        assert torch.get_rng_state().tolist() == cp["torch_rng"]
        state = np.random.get_state()
        saved = cp["numpy_global_rng"]
        assert state[0] == saved[0] and state[1].tolist() == saved[1]
        assert tuple(state[2:]) == tuple(saved[2:])
        restored = learner.snapshot()
        assert {k: v for k, v in restored.items() if k != "state"} == {
            k: v for k, v in cp["learner"].items() if k != "state"
        }
        assert learner.optimizer is None and learner.target is None and learner.replay is None
        assert cp["last_game_rng"]
        assert cp["cumulative_cpu_seconds"] > 0
        hits = unpack(cp["address_hits"], np.uint32, (17, 65536))
        assert hits.sum() == 17 * learner.steps
        assert sha(Path(m["checkpoint_path"]).read_bytes()) == m["checkpoint_sha256"]
        checked.append(
            {
                "id": m["id"],
                "games": m["training_games"],
                "updates": learner.updates,
                "model_sha256": m["model_sha256"],
                "checkpoint_sha256": m["checkpoint_sha256"],
            }
        )
    write_json(
        ROOT / "frozen-model-audit.json",
        {
            "models": checked,
            "complete_restore": True,
            "all_rng_states": True,
            "updates_performed": 0,
            "games_performed": 0,
        },
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    main()
