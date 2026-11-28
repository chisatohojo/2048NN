"""Latest-state board deltas; frame data is sent once per changed identity."""

import secrets

from .live_state import LiveState

SPEEDS = (0, 2, 5, 10, 20)


class SweepLive(LiveState):
    def __init__(self, run_id, size, width, speed=0, event_capacity=256):
        super().__init__(run_id, size, event_capacity)
        self.speed = speed
        self.stream = secrets.token_hex(8)
        self.frames_sent = 0
        self.data.update(width=width, speed=speed, active_games=[], checkpoint="待機")
        self.board_rev = {}
        self.board_stamp = {}
        self.generation_sequence = 0

    def request(self, action):
        if isinstance(action, str) and action in {f"speed:{n}" for n in SPEEDS}:
            with self.condition:
                self.speed = int(action.split(":")[1])
                self.emit("speed_changed", update={"speed": self.speed}, speed=self.speed)
                self.condition.notify_all()
        else:
            super().request(action)

    def emit(self, event_type, *, update=None, person=None, **payload):
        with self.condition:
            super().emit(event_type, update=update, person=person, **payload)
            if event_type == "generation_started":
                self.board_rev.clear()
                self.board_stamp.clear()
                self.generation_sequence = self.sequence
            if update and ("individuals" in update or "active_games" in update):
                for row in self.board_rows():
                    frame = row.get("frame") or {}
                    stamp = frame.get("game_id"), frame.get("step")
                    if self.board_stamp.get(row["id"]) != stamp:
                        self.board_rev[row["id"]] = self.sequence
                        self.board_stamp[row["id"]] = stamp

    def board_rows(self):
        active = {row["id"]: row["frame"] for row in self.data["active_games"]}
        return [
            {**row, "frame": active.get(row["id"], row["frame"])}
            for row in self.data["individuals"]
        ]

    def snapshot(self, since):
        with self.condition:
            packet = super().snapshot(since)
            packet["stream"] = self.stream
            full = since == 0 or packet["resync"] or since < self.generation_sequence
            if since == self.sequence and not full:
                packet["state"] = None
                packet["boards"] = {}
            else:
                state = packet["state"]
                boards = self.board_rows()
                packet["boards"] = {
                    row["id"]: row["frame"]
                    for row in boards
                    if full or self.board_rev.get(row["id"], 0) > since
                }
                state["individuals"] = [
                    {k: v for k, v in row.items() if k != "frame"} for row in boards
                ]
                state["active_games"] = [
                    {k: v for k, v in row.items() if k != "frame"} for row in state["active_games"]
                ]
            self.frames_sent += sum(frame is not None for frame in packet["boards"].values())
            packet["full"] = full
            packet["metrics"]["board_frames_sent"] = self.frames_sent
            return packet
