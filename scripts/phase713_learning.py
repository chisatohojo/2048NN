"""Phase 7.13 behavior-policy switch around the frozen 1-step TD learner."""

import time
from pathlib import Path

import numpy as np

from learning_2048.afterstate.game import Game, unbinary
from learning_2048.afterstate.search import choose, two_move
from learning_2048.afterstate.training import Learner, Replay
from learning_2048.afterstate.value import checksum, unpack
from learning_2048.gen2.live_archive import pair
from learning_2048_phase6.kernel import candidates
from scripts.phase613r_store import Store
from scripts.phase710_config import StopRequested, require
from scripts.phase710_experiment import checkpoint_identity, checkpoint_rows, model_record, seal


class MeasuredReplay(Replay):
    def __init__(self, capacity):
        super().__init__(capacity)
        self.sampled = self.high = self.top = 0

    def sample(self, rng, batch_size):
        batch = super().sample(rng, batch_size)
        ranks = np.max(batch[:, 0], axis=1)
        self.sampled += batch_size
        self.high += int(np.count_nonzero(ranks >= 10))
        self.top += int(np.count_nonzero(ranks >= 11))
        return batch

    def counters(self):
        return {"sampled": self.sampled, "high": self.high, "top": self.top}

    def load_counters(self, row):
        self.sampled, self.high, self.top = (row[k] for k in ("sampled", "high", "top"))


class BehaviorLearner(Learner):
    def __init__(self, lineage, plan):
        super().__init__(lineage, plan)
        self.depth = lineage["behavior_depth"]
        if self.depth not in (1, 2):
            raise ValueError("Unsupported behavior depth")
        self.replay = MeasuredReplay(plan["capacity"])

    def act(self, choices):
        if self.depth == 1:
            return super().act(choices)
        legal = choices[2]
        if self.exploration.random() < self.plan["epsilon"]:
            self.random_actions += 1
            return int(self.exploration.choice(np.flatnonzero(legal)))
        q, _, _ = two_move(choices, self.parameters)
        return choose(q, legal)


def train_behavior(root, plan, spec, source, guard, *, hook=None):
    identity = checkpoint_identity(plan, spec, source)
    learner = BehaviorLearner(spec, plan)
    schedule = spec["game_seeds"]
    completed = serial = action_ns = active_ns = save_ns = 0
    game = None
    games, updates = [], []
    started = time.perf_counter()
    carried_seconds = 0.0
    seal(root / "models", 0, model_record(learner.initial, spec["id"], "initial", identity))
    previous = None
    for ref, row in checkpoint_rows(root, identity):
        require(row["behavior_depth"] == learner.depth, "Behavior depth changed")
        previous = row
        serial = ref["index"] + 1
    if previous is not None:
        learner.restore(previous["learner"])
        learner.replay.load_counters(previous["batch_tiles"])
        completed = previous["complete_games"]
        carried_seconds = previous["cumulative_train_seconds"]
        action_ns, active_ns, save_ns = (
            previous[k] for k in ("action_ns", "active_action_ns", "save_ns")
        )
        if previous["active"] is not None:
            game = Game.restore(previous["active"])
            require(game.seed == schedule[completed] and not game.done, "Invalid active game")

    def save():
        nonlocal serial, save_ns
        before = time.perf_counter_ns()
        Store(root / "checkpoints").save(
            serial,
            0,
            {
                "schema_version": 1,
                "id": f"{spec['id']}-checkpoint-{serial}",
                "identity": identity,
                "behavior_depth": learner.depth,
                "complete_games": completed,
                "active": game.snapshot() if game else None,
                "learner": learner.snapshot(),
                "weight_l2_from_initial": learner.weight_distance(),
                "games": games,
                "updates": updates,
                "batch_tiles": learner.replay.counters(),
                "action_ns": action_ns,
                "active_action_ns": active_ns,
                "save_ns": save_ns,
                "cumulative_train_seconds": carried_seconds + time.perf_counter() - started,
            },
        )
        save_ns += time.perf_counter_ns() - before
        serial += 1
        games.clear()
        updates.clear()

    try:
        while completed < len(schedule):
            guard()
            if game is None:
                game = Game(schedule[completed], plan["step_cap"])
            choices = candidates(game.board)
            while not game.done:
                if len(game.tape) % 128 == 0:
                    guard()
                if hook is not None:
                    hook(completed, game, learner)
                start = time.perf_counter_ns()
                action = learner.act(choices)
                cost = time.perf_counter_ns() - start
                action_ns += cost
                active_ns += cost
                after, choices = game.apply(action, choices)
                update = learner.observe(after, game.board)
                if update is not None:
                    updates.append(update)
            games.append(
                {
                    "game": game.record(spec["id"], completed),
                    "cumulative_steps": learner.steps,
                    "updates": learner.updates,
                    "random_actions": learner.random_actions,
                    "buffer_size": learner.replay.size,
                    "syncs": learner.syncs,
                    "action_ns": active_ns,
                }
            )
            completed += 1
            game = None
            active_ns = 0
            if completed % plan["checkpoint_games"] == 0 or completed == len(schedule):
                save()
                if completed % 100 == 0 or completed == len(schedule):
                    print(
                        f"{spec['id']} games={completed}/{len(schedule)} steps={learner.steps}"
                        f" updates={learner.updates}",
                        flush=True,
                    )
    except StopRequested:
        if game is not None or games:
            save()
        raise
    final = model_record(learner.online.weights(), spec["id"], "final", identity)
    seal(root / "models", 1, final)
    return {
        "games": completed,
        "steps": learner.steps,
        "updates": learner.updates,
        "syncs": learner.syncs,
        "random_actions": learner.random_actions,
        "seconds": carried_seconds + time.perf_counter() - started,
        "action_seconds": action_ns / 1e9,
        "checkpoint_seconds_measured": save_ns / 1e9,
        "bytes": sum(p.stat().st_size for p in Path(root).rglob("*") if p.is_file()),
        "initial_sha256": checksum(learner.initial),
        "final_sha256": final["sha256"],
    }


def final_parameters(root, plan, spec, source):
    row = pair(root / spec["id"] / "models", 1, 0)
    raw = unbinary(row["weights"])
    require(
        row["identity"] == checkpoint_identity(plan, spec, source)
        and row["sha256"] == checksum(raw),
        "Frozen evaluation model differs",
    )
    return unpack(raw), row["sha256"]
