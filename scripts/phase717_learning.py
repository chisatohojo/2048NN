"""Run frozen learners under an auditable per-model process CPU clock."""

import time

import psutil

from learning_2048.afterstate.game import Game, unbinary
from learning_2048.afterstate.training import Learner
from learning_2048.afterstate.value import checksum
from learning_2048.gen2.live_archive import pair
from learning_2048_phase6.kernel import candidates
from scripts.phase613r_store import Store
from scripts.phase710_config import StopRequested, require
from scripts.phase710_experiment import checkpoint_identity, checkpoint_rows, model_record, seal
from scripts.phase716_learning import LocalLearner

SECOND = 10**9
LEARNERS = {"mlp": Learner, "local": LocalLearner}


class Clock:
    def __init__(self, cpu_ns=0, wall_ns=0):
        self.cpu_start = time.process_time_ns()
        self.wall_start = time.perf_counter_ns()
        self.cpu_base = cpu_ns
        self.wall_base = wall_ns

    def read(self):
        return {
            "cpu_ns": self.cpu_base + time.process_time_ns() - self.cpu_start,
            "wall_ns": self.wall_base + time.perf_counter_ns() - self.wall_start,
        }


def journal(root, identity):
    started = list(Store(root / "clock-start").iter_records())
    ended = list(Store(root / "clock-end").iter_records())
    require(len(started) == len(ended), "Unsealed CPU interval; exact budget cannot be restored")
    last = {"cpu_ns": 0, "wall_ns": 0, "games": 0, "peak_rss_bytes": 0}
    for i, ((a, begin), (b, end)) in enumerate(zip(started, ended, strict=True)):
        require(
            a["index"] == b["index"] == i
            and a["sequence"] == b["sequence"] == 0
            and begin["identity"] == end["identity"] == identity
            and begin["cpu_base_ns"] == last["cpu_ns"]
            and begin["wall_base_ns"] == last["wall_ns"]
            and end["cpu_ns"] >= last["cpu_ns"]
            and end["wall_ns"] >= last["wall_ns"]
            and end["games"] >= last["games"]
            and (i == len(ended) - 1 or end["status"] == "paused"),
            "CPU interval chain differs",
        )
        last = end
    return len(ended), last


class Training:
    def __init__(self, root, plan, spec, source, guard):
        self.root, self.plan, self.spec, self.guard = root, plan, spec, guard
        self.name = spec["id"]
        self.identity = checkpoint_identity(plan, spec, source)
        self.architecture = spec["architecture"]
        self.learner = LEARNERS[self.architecture](spec, plan)
        self.cpu_limit = spec["cpu_limit_ns"]
        self.schedule = spec["game_seeds"]
        self.game = None
        self.games, self.updates = [], []
        self.process = psutil.Process()
        self.completed = self.serial = self.high = 0
        self.peak = 0
        self.last = self.checkpoint = None
        self.segment, self.prior = journal(root, self.identity)
        require(self.prior.get("status") != "failed", "Unrecoverable training interval")
        for ref, row in checkpoint_rows(root, self.identity):
            require(row["architecture"] == self.architecture, "Wrong checkpoint architecture")
            self.serial = ref["index"] + 1
            self.checkpoint, self.last = ref, row
        require(
            self.prior["games"] == (self.last["complete_games"] if self.last else 0),
            "CPU journal and checkpoint game counts differ",
        )
        if self.last is not None:
            self.restore()
        self.peak = max(self.prior["peak_rss_bytes"], self.process.memory_info().rss)
        initial = model_record(self.learner.initial, self.name, "initial", self.identity)
        seal(self.root / "models", 0, {**initial, "architecture": self.architecture})

    def restore(self):
        row = self.last
        require(
            self.prior["checkpoint_sha256"] == self.checkpoint["sha256"]
            and row["cpu_ns"] <= self.prior["cpu_ns"]
            and row["wall_ns"] <= self.prior["wall_ns"],
            "Checkpoint clock differs from sealed interval",
        )
        self.completed, self.high = row["complete_games"], row["afterstates_ge1024"]
        self.learner.restore(row["learner"])
        if row["active"] is not None:
            self.game = Game.restore(row["active"])
            require(
                self.completed < len(self.schedule)
                and self.game.seed == self.schedule[self.completed]
                and not self.game.done,
                "Invalid active checkpoint",
            )

    def save(self, stamp):
        self.checkpoint = Store(self.root / "checkpoints").save(
            self.serial,
            0,
            {
                "schema_version": 1,
                "identity": self.identity,
                "id": f"{self.name}-cp-{self.serial}",
                "architecture": self.architecture,
                "complete_games": self.completed,
                "games": self.games,
                "updates": self.updates,
                "learner": self.learner.snapshot(),
                "active": self.game.snapshot() if self.game is not None else None,
                "afterstates_ge1024": self.high,
                **stamp,
            },
        )
        self.serial += 1
        self.games.clear()
        self.updates.clear()

    def play_game(self, clock, hook):
        if self.game is None:
            self.game = Game(self.schedule[self.completed], self.plan["step_cap"])
        game = self.game
        learner = self.learner
        choices = candidates(game.board)
        while not game.done:
            if len(game.tape) % 128 == 0:
                self.guard()
            if hook is not None:
                hook(self.completed, game, clock)
            action = learner.act(choices)
            after, choices = game.apply(action, choices)
            self.high += game.maximum >= 10
            update = learner.observe(after, game.board)
            if update is not None:
                self.updates.append(update)
        self.games.append(
            {
                "game": game.record(self.name, self.completed),
                "steps": learner.steps,
                "updates": learner.updates,
                "syncs": learner.syncs,
                "random_actions": learner.random_actions,
                "afterstates_ge1024": self.high,
                **clock.read(),
            }
        )
        self.completed += 1
        self.game = None
        self.peak = max(self.peak, self.process.memory_info().rss)
        if self.completed % self.plan["checkpoint_games"] == 0:
            self.save(clock.read())
            clock_now = clock.read()["cpu_ns"] / SECOND
            print(f"{self.name}: {self.completed} games, {clock_now:.3f} CPU s", flush=True)

    def end(self, status, clock, stamp, boundary_before, reason=None):
        finishing = Clock()
        # A failed process does not certify in-memory game/optimizer state as committed.
        require(status != "complete" or self.game is None, "Final state splits a game")
        if status != "failed" and (self.games or self.game is not None):
            self.save(stamp)
        self.peak = max(self.peak, self.process.memory_info().rss)
        final_sha = checksum(self.learner.online.weights()) if status == "complete" else None
        if status == "paused":
            stamp = clock.read()
        row = {
            "id": f"{self.name}-cpu-end-{self.segment}",
            "identity": self.identity,
            "status": status,
            "reason": reason,
            **stamp,
            "previous_game_boundary_cpu_ns": boundary_before,
            "games": self.completed,
            "steps": self.learner.steps,
            "updates": self.learner.updates,
            "syncs": self.learner.syncs,
            "afterstates_ge1024": self.high,
            "peak_rss_bytes": self.peak,
            "checkpoint_sha256": self.checkpoint["sha256"] if self.checkpoint else None,
            "final_sha256": final_sha,
            "final_checkpoint_and_digest": finishing.read() if status == "complete" else None,
        }
        seal(self.root / "clock-end", self.segment, row)
        return row

    def run(self, initialization, hook):
        if self.prior.get("status") == "complete":
            return self.publish(self.prior)
        clock = Clock(self.prior["cpu_ns"], self.prior["wall_ns"])
        seal(
            self.root / "clock-start",
            self.segment,
            {
                "id": f"{self.name}-cpu-start-{self.segment}",
                "identity": self.identity,
                "cpu_base_ns": clock.cpu_base,
                "wall_base_ns": clock.wall_base,
                "process_id": self.process.pid,
                "initialization_cpu_ns": initialization["cpu_ns"],
                "initialization_wall_ns": initialization["wall_ns"],
            },
        )
        boundary_before = self.prior.get("previous_game_boundary_cpu_ns", 0)
        try:
            if (
                self.cpu_limit is not None
                and self.prior["cpu_ns"] >= self.cpu_limit
                and not self.game
                and self.completed
            ):
                stamp = clock.read()
            else:
                while self.completed < len(self.schedule):
                    self.guard()
                    self.play_game(clock, hook)
                    stamp = clock.read()
                    if self.cpu_limit is not None and stamp["cpu_ns"] >= self.cpu_limit:
                        break
                    boundary_before = stamp["cpu_ns"]
                else:
                    stamp = clock.read()
                    require(self.cpu_limit is None, "Reserved game seed prefix exhausted")
        except StopRequested as exc:
            self.end("paused", clock, clock.read(), boundary_before, str(exc))
            raise
        except BaseException as exc:
            self.end("failed", clock, clock.read(), boundary_before, type(exc).__name__)
            raise
        if self.cpu_limit is not None:
            require(boundary_before < self.cpu_limit <= stamp["cpu_ns"], "Incorrect CPU boundary")
        receipt = self.end("complete", clock, stamp, boundary_before)
        return self.publish(receipt)

    def publish(self, receipt):
        clock = Clock()
        previous = pair(self.root / "models", 1, 0)
        raw = self.learner.online.weights()
        state = model_record(raw, self.name, "final", self.identity)
        seal(
            self.root / "models",
            1,
            {
                **state,
                "architecture": self.architecture,
                "training_cpu_ns": receipt["cpu_ns"],
                "training_games": self.completed,
            },
        )
        if previous is None:
            seal(self.root / "publication", 0, {"id": f"{self.name}-publication", **clock.read()})
        return receipt


def train(root, plan, spec, source, guard, *, hook=None):
    guard()
    initialization = Clock()
    engine = Training(root, plan, spec, source, guard)
    return engine.run(initialization.read(), hook)


def weights(root, plan, spec, source):
    record = pair(root / spec["id"] / "models", 1, 0)
    raw = unbinary(record["weights"])
    require(
        record["identity"] == checkpoint_identity(plan, spec, source)
        and record["architecture"] == spec["architecture"]
        and record["id"] == f"{spec['id']}-final"
        and checksum(raw) == record["sha256"],
        "Frozen final model differs",
    )
    return raw, record
