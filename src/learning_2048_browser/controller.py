"""One serialized action at a time, error-stop, and spectator playback state."""

import json
from queue import Empty
from time import monotonic

from learning_2048_browser.state import NAMES, StateError, verify_transition


class Controller:
    def __init__(self, game, inference, server, *, interval_ms=300, log=None):
        self.game, self.inference, self.server, self.log = game, inference, server, log
        self.interval_ms = interval_ms
        self.mode, self.message, self.direction = "paused", "", None
        self.moves = 0
        self.game_number = 1
        self.pending = 0
        self.due = 0.0
        self.results = []
        self.recorded = False
        self.state = self.game.read()
        self.publish()

    def record(self, data):
        if self.log:
            self.log.write(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n")
            self.log.flush()

    def publish(self):
        self.server.publish(
            {
                **self.state.public(),
                "mode": self.mode,
                "moves": self.moves,
                "direction": self.direction,
                "interval_ms": self.interval_ms,
                "message": self.message,
                "game_number": self.game_number,
            }
        )

    def stop_error(self, error):
        self.mode, self.pending = "error", 0
        self.message = f"状態を確認できないため停止しました。新しいゲームで再開できます。{error}"
        self.record({"event": "error", "game": self.game_number, "message": str(error)})
        self.publish()

    def finish(self):
        if self.state.terminated:
            self.mode = "won" if self.state.won else "over"
            self.pending = 0
            if not self.recorded:
                result = {
                    "game": self.game_number,
                    "score": self.state.score,
                    "max_tile": self.state.max_tile,
                    "won": self.state.won,
                    "over": self.state.over,
                    "moves": self.moves,
                }
                self.results.append(result)
                self.record({"event": "complete", **result})
                self.recorded = True

    def command(self, data):
        action = data["action"]
        self.record({"event": "command", **data})
        if action == "stop":
            self.mode, self.pending = "stopped", 0
        elif action == "new":
            self.state = self.game.restart()
            if (
                self.state.score
                or self.state.terminated
                or sum(v != 0 for v in self.state.board) != 2
            ):
                raise StateError("再スタート後の初期盤面が不正です")
            self.game_number += 1
            self.moves, self.pending = 0, 0
            self.mode, self.message, self.direction = "paused", "", None
            self.recorded = False
        elif action == "speed":
            self.interval_ms = data["value"]
        elif action == "pause" and self.mode == "playing":
            self.mode, self.pending = "paused", 0
        elif action == "play" and self.mode == "paused":
            self.mode = "playing"
        elif action == "step" and self.mode == "paused":
            self.pending = 1
        elif action == "continue" and self.mode == "won":
            self.state = self.game.continue_manually()
            self.mode = "manual"
            self.message = (
                "継続は手動操作です。ゲーム画面をクリックし、矢印キーで遊べます。"
                "AIは2048で停止します。"
            )
        self.publish()

    def tick(self):
        try:
            while True:
                try:
                    self.command(self.server.commands.get_nowait())
                    if self.mode == "stopped":
                        break
                except Empty:
                    break
            if self.mode == "stopped":
                return
            if self.mode == "manual":
                self.state = self.game.read(settled=False)
                if self.state.over:
                    self.mode = "over"
                    self.message = "ゲームオーバーです。新しいゲームを開始できます。"
                self.publish()
                return
            if self.mode == "error":
                return
            current = self.game.read(settled=False)
            if current != self.state:
                raise StateError("AI以外による盤面変更を検出しました")
            self.finish()
            self.publish()
            if (self.mode == "playing" and monotonic() >= self.due) or self.pending:
                before = self.state
                action, q = self.inference.select(before)
                after = self.game.press(action)
                spawned = verify_transition(before, action, after)
                self.state = after
                self.moves += 1
                self.direction = NAMES[action]
                self.pending = 0
                self.due = monotonic() + self.interval_ms / 1000
                self.record(
                    {
                        "event": "move",
                        "game": self.game_number,
                        "move": self.moves,
                        "before": before.public(),
                        "after": after.public(),
                        "action": action,
                        "key": ("ArrowUp", "ArrowRight", "ArrowDown", "ArrowLeft")[action],
                        "q": q,
                        "spawned": spawned,
                        "verified": True,
                    }
                )
                self.finish()
                self.publish()
        except Exception as exc:
            self.stop_error(exc)
