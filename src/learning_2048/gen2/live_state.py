"""Bounded, revisioned snapshots and game-boundary control."""

import time
from collections import deque
from threading import Condition, Thread


class StopRequested(Exception):
    """Worker reached a safe checkpoint boundary."""


class LiveState:
    def __init__(self, run_id, size, event_capacity=256):
        self.run_id = run_id
        self.size = size
        self.condition = Condition()
        self.events = deque(maxlen=event_capacity)
        self.capacity = event_capacity
        self.sequence = 0
        self.evicted = 0
        self.evicted_frames = 0
        self.delivered = 0
        self.polls = 0
        self.frame_count = 0
        self.desired = None
        self.worker = None
        self.data = {
            "status": "STOPPED",
            "generation": 0,
            "population_size": size,
            "evaluated": 0,
            "completed_games": 0,
            "completed_generations": 0,
            "generation_best": 0,
            "historical_best": 0,
            "max_tile": 0,
            "elapsed": 0.0,
            "checkpoint": "待機",
            "individuals": [],
            "active": None,
            "record_individual": None,
            "transition": None,
            "error": None,
            "finished": False,
        }

    def emit(self, event_type, *, update=None, person=None, **payload):
        with self.condition:
            if update:
                self.data.update(update)
            self.sequence += 1
            if event_type == "board_update":
                self.frame_count += 1
            if len(self.events) == self.capacity:
                self.evicted += 1
                self.evicted_frames += self.events[0]["type"] == "board_update"
            generation = payload.pop("generation", self.data["generation"])
            self.events.append(
                {
                    "schema_version": 1,
                    "run_id": self.run_id,
                    "sequence": self.sequence,
                    "generation": generation,
                    "individual_id": person,
                    "type": event_type,
                    **payload,
                }
            )

    def snapshot(self, since):
        with self.condition:
            self.polls += 1
            too_old = bool(self.events and since < self.events[0]["sequence"] - 1)
            wanted = (
                []
                if too_old or since > self.sequence
                else [e for e in self.events if e["sequence"] > since]
            )
            self.delivered += len(wanted)
            return {
                "schema_version": 1,
                "run_id": self.run_id,
                "sequence": self.sequence,
                "resync": too_old or since > self.sequence,
                "state": dict(self.data),
                "events": wanted,
                "requested": self.desired,
                "metrics": {
                    "emitted": self.sequence,
                    "frames": self.frame_count,
                    "evicted": self.evicted,
                    "evicted_frames": self.evicted_frames,
                    "delivered": self.delivered,
                    "polls": self.polls,
                },
            }

    def start(self, target):
        with self.condition:
            if self.worker is not None and self.worker.is_alive():
                raise ValueError("学習はすでに起動しています")
            if self.data["status"] == "ERROR" or self.data["finished"]:
                raise ValueError("この実行は開始できません")
            self.desired = None
            self.emit("learning_started", update={"status": "RUNNING", "error": None})
            self.worker = Thread(target=self._work, args=(target,), name="evolution-worker")
            self.worker.start()

    def _work(self, target):
        finished = False
        try:
            target()
            finished = True
        except StopRequested:
            pass
        except Exception as exc:
            self.emit(
                "error",
                update={"status": "ERROR", "error": str(exc), "active": None},
                message=str(exc),
            )
            return
        self.emit(
            "learning_stopped",
            update={"status": "STOPPED", "active": None, "finished": finished},
            finished=finished,
        )

    def request(self, action):
        with self.condition:
            status = self.data["status"]
            if action == "pause" and status == "RUNNING" and self.desired is None:
                self.desired = "PAUSED"
            elif action == "resume" and status == "PAUSED" and self.desired == "PAUSED":
                self.desired = None
            elif action == "stop" and status in ("RUNNING", "PAUSED"):
                self.desired = "STOPPED"
            else:
                raise ValueError("現在の状態では操作できません")
            self.condition.notify_all()

    def boundary(self, guard):
        guard()
        with self.condition:
            if self.desired == "STOPPED":
                raise StopRequested
            if self.desired != "PAUSED":
                return 0.0
            start = time.monotonic()
            self.emit("learning_paused", update={"status": "PAUSED", "active": None})
            while self.desired == "PAUSED":
                self.condition.wait(timeout=1)
                guard()
            if self.desired == "STOPPED":
                raise StopRequested
            self.emit("learning_resumed", update={"status": "RUNNING"})
            return time.monotonic() - start
