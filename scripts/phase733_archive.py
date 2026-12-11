"""Decode authentic arbitrary starts and partial tapes without creating games."""

import numpy as np

from learning_2048.afterstate.game import unbinary
from learning_2048.afterstate.value import ranks, tiles
from scripts.phase712_replay import replay_tape


def decode_archived(game, cap):
    pre, _after, score = replay_tape(
        ranks(game["start"]["board"]), np.frombuffer(unbinary(game["moves_b64"]), np.uint8)
    )
    assert len(pre) - 1 == game["step_count"] <= cap
    assert tiles(pre[-1]) == game["finish"]["board"] and int(score[-1]) == game["score"]
    return [
        {"board": tiles(board), "score": int(score[i]), "max_tile": 1 << int(board.max())}
        for i, board in enumerate(pre)
    ]
