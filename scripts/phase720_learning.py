"""Extend the frozen CPU runner with milestones and complete continuation metadata."""

from contextlib import contextmanager

import numpy as np

from learning_2048.afterstate.local_fast import IMPLEMENTATION
from learning_2048.afterstate.value import checksum
from learning_2048.gen2.live_archive import pair
from scripts import phase717_learning as old
from scripts.phase613r_store import Store
from scripts.phase710_experiment import model_record, seal
from scripts.phase719_learning import FastLocalLearner
from scripts.phase720_guard import phase_seconds, research_seconds


def replay_experience(learner):
    size = learner.replay.size
    if not size:
        return {"size": 0, "afterstate": {}, "spawned": {}}
    maxima = learner.replay.data[:size].max(axis=2)
    return {
        "size": size,
        **{
            name: {
                str(tile): int(np.count_nonzero(maxima[:, axis] >= rank))
                for tile, rank in ((512, 9), (1024, 10), (2048, 11), (4096, 12))
            }
            for axis, name in enumerate(("afterstate", "spawned"))
        },
    }


class Training(old.Training):
    def __init__(self, root, plan, spec, source, guard):
        super().__init__(root, plan, spec, source, guard)
        self.milestone(0, self.learner.initial, {"cpu_ns": 0, "wall_ns": 0}, None)

    def milestone(self, games, raw, stamp, checkpoint):
        if games not in self.plan["save_games"]:
            return
        seal(
            self.root / "milestones",
            games,
            {
                **model_record(raw, self.name, f"games-{games}", self.identity),
                "architecture": "local",
                "implementation": IMPLEMENTATION,
                "training_games": games,
                **stamp,
                "checkpoint": checkpoint,
            },
        )

    def save(self, stamp):
        diagnostics = self.learner.diagnostics()
        snapshot = self.learner.snapshot()
        state = {
            "schema_version": 1,
            "identity": self.identity,
            "id": f"{self.name}-cp-{self.serial}",
            "architecture": self.architecture,
            "complete_games": self.completed,
            "games": self.games,
            "updates": self.updates,
            "learner": snapshot,
            "active": self.game.snapshot() if self.game else None,
            "afterstates_ge1024": self.high,
            **stamp,
            "implementation": IMPLEMENTATION,
            "local_diagnostics": diagnostics,
            "buffer_high_tiles": replay_experience(self.learner),
            "next_game_seed": self.spec["game_seed_start"] + self.completed,
            "budget": {
                "research_remaining_seconds": max(0, 1800 - research_seconds()),
                "phase_remaining_seconds": max(0, 7200 - phase_seconds()),
            },
            "continuation": {
                "online_target_adam_fifo_rng_preserved": True,
                "cpu_and_wall_cumulative": True,
                "completed_games_must_not_repeat": True,
            },
        }
        self.checkpoint = Store(self.root / "checkpoints").save(self.serial, 0, state)
        self.serial += 1
        self.games.clear()
        self.updates.clear()
        if self.game is None:
            self.milestone(self.completed, self.learner.online.weights(), stamp, self.checkpoint)

    def publish(self, receipt):
        result = super().publish(receipt)
        latest = pair(self.root / "milestones", self.completed, 0)
        assert latest is not None and latest["sha256"] == receipt["final_sha256"]
        assert checksum(self.learner.online.weights()) == latest["sha256"]
        return result


@contextmanager
def fixed_learner():
    previous = old.LEARNERS["local"]
    old.LEARNERS["local"] = FastLocalLearner
    try:
        yield
    finally:
        old.LEARNERS["local"] = previous


def train(root, plan, spec, source, guard, *, hook=None):
    guard()
    initialization = old.Clock()
    with fixed_learner():
        engine = Training(root, plan, spec, source, guard)
        return engine.run(initialization.read(), hook)
