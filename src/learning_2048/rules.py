"""Pure game mechanics, independent of policies, Gymnasium, and random generators.

Based on Gabriele Cirulli's MIT-licensed 2048; see third_party/2048/LICENSE.txt.
Board indices are row-major, starting at the top left. Values are literal tiles.
"""

from enum import IntEnum
from functools import lru_cache

type Board = tuple[int, ...]


class Action(IntEnum):
    UP = 0
    RIGHT = 1
    DOWN = 2
    LEFT = 3


@lru_cache(maxsize=65536)
def merge_line(line: tuple[int, ...]) -> tuple[tuple[int, ...], int]:
    """Slide toward index zero; each tile participates in at most one merge."""
    tiles = [value for value in line if value]
    merged: list[int] = []
    score = 0
    i = 0
    while i < len(tiles):
        if i + 1 < len(tiles) and tiles[i] == tiles[i + 1]:
            value = tiles[i] * 2
            merged.append(value)
            score += value
            i += 2
        else:
            merged.append(tiles[i])
            i += 1
    return tuple(merged + [0] * (4 - len(merged))), score


# Each line starts at the destination edge, matching the original traversal.
_LINES = (
    tuple(tuple(r * 4 + c for r in range(4)) for c in range(4)),
    tuple(tuple(r * 4 + c for c in range(3, -1, -1)) for r in range(4)),
    tuple(tuple(r * 4 + c for r in range(3, -1, -1)) for c in range(4)),
    tuple(tuple(r * 4 + c for c in range(4)) for r in range(4)),
)


def move(board: Board, action: int) -> tuple[Board, int, bool]:
    """Return the board before spawning, score delta, and whether anything changed."""
    direction = Action(action)
    result = list(board)
    reward = 0
    for indices in _LINES[direction]:
        values, delta = merge_line(tuple(board[i] for i in indices))
        reward += delta
        for i, value in zip(indices, values, strict=True):
            result[i] = value
    new_board = tuple(result)
    return new_board, reward, new_board != board


def moves_available(board: Board) -> bool:
    """An empty cell or an equal horizontal/vertical neighbor permits a move."""
    return 0 in board or any(
        (i % 4 < 3 and value == board[i + 1]) or (i < 12 and value == board[i + 4])
        for i, value in enumerate(board)
    )
