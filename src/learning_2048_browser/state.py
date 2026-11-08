"""Validate canonical browser snapshots and the single random-tile transition."""

from dataclasses import asdict, dataclass

import numpy as np

from learning_2048.rules import move, moves_available
from learning_2048.training.observation import encode_board
from learning_2048_phase11.legal import legal_actions
from learning_2048_phase14.experiment import load_verified
from learning_2048_phase14.kernel import choose

KEYS = ("ArrowUp", "ArrowRight", "ArrowDown", "ArrowLeft")
NAMES = ("上", "右", "下", "左")


class StateError(ValueError):
    """Stop the controller rather than guessing after unexpected state/input."""


@dataclass(frozen=True)
class State:
    board: tuple[int, ...]
    score: int
    max_tile: int
    won: bool
    over: bool
    terminated: bool
    keep_playing: bool

    @classmethod
    def parse(cls, data):
        if not isinstance(data, dict) or data.get("schema") != 1:
            raise StateError("状態アダプターの形式が不正です")
        board = data.get("board")
        if (
            not isinstance(board, list)
            or len(board) != 16
            or any(type(v) is not int for v in board)
        ):
            raise StateError("盤面は16個の整数である必要があります")
        try:
            encode_board(board)
        except (ValueError, TypeError) as exc:
            raise StateError("タイル値が不正です") from exc
        if any(v > 2**31 for v in board) or sum(v != 0 for v in board) < 2:
            raise StateError("対応範囲外または空の盤面です")
        if type(data.get("score")) is not int or data["score"] < 0 or data["score"] % 4:
            raise StateError("得点が不正です")
        flags = ("won", "over", "terminated", "keep_playing")
        if any(type(data.get(k)) is not bool for k in flags):
            raise StateError("終了フラグが不正です")
        if type(data.get("max_tile")) is not int or data["max_tile"] != max(board):
            raise StateError("最大タイルと盤面が一致しません")
        if data["over"] != (not moves_available(tuple(board))):
            raise StateError("ゲームオーバー判定と盤面が一致しません")
        if data["won"] != (max(board) >= 2048):
            raise StateError("勝利判定と盤面が一致しません")
        if data["terminated"] != (data["over"] or (data["won"] and not data["keep_playing"])):
            raise StateError("終了状態に矛盾があります")
        return cls(tuple(board), data["score"], data["max_tile"], *(data[k] for k in flags))

    def public(self):
        return asdict(self)


def verify_transition(before, action, after):
    if type(action) is not int or action not in range(4) or before.terminated:
        raise StateError("終了状態または不正な方向への操作です")
    predicted, gain, moved = move(before.board, action)
    if not moved:
        raise StateError("無効な操作を送信しようとしました")
    if after.score != before.score + gain:
        raise StateError("ブラウザの合体得点が予測と一致しません")
    differences = [i for i in range(16) if predicted[i] != after.board[i]]
    if len(differences) != 1:
        raise StateError("移動後盤面と新規タイル数が一致しません")
    i = differences[0]
    if predicted[i] != 0 or after.board[i] not in (2, 4):
        raise StateError("新規タイルの位置または値が不正です")
    return {"index": i, "value": after.board[i], "merge_score": gain}


class Inference:
    def __init__(self, model_path, *, policy_seed=2_000_000_000):
        self.model = load_verified(model_path)
        self.model.weights.flags.writeable = False
        self.rng = np.random.default_rng(policy_seed)

    def select(self, state):
        if state.terminated or state.won or state.max_tile >= 2048:
            raise StateError("このモデルの自動操作は2048到達時に終了します")
        mask = legal_actions(state.board)
        q = self.model.action_values(state.board)
        if np.isnan(q).any() or not np.isfinite(q[mask]).all():
            raise StateError("モデルが有限な行動値を返しませんでした")
        action = int(choose(q, mask, float(self.rng.random())))
        return action, [float(v) if np.isfinite(v) else None for v in q]
