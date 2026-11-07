from itertools import product

import pytest

from learning_2048.rules import Action, merge_line, move, moves_available


@pytest.mark.parametrize(
    ("line", "expected", "score"),
    [
        ((0, 0, 0, 0), (0, 0, 0, 0), 0),
        ((2, 0, 2, 0), (4, 0, 0, 0), 4),
        ((2, 2, 2, 0), (4, 2, 0, 0), 4),
        ((2, 2, 2, 2), (4, 4, 0, 0), 8),
        ((2, 2, 4, 0), (4, 4, 0, 0), 4),
        ((4, 2, 2, 0), (4, 4, 0, 0), 4),
        ((4, 4, 8, 8), (8, 16, 0, 0), 24),
        ((1024, 0, 1024, 0), (2048, 0, 0, 0), 2048),
        ((2048, 2048, 0, 0), (4096, 0, 0, 0), 4096),
    ],
)
def test_merge_rules(line, expected, score):
    assert merge_line(line) == (expected, score)


def test_exhaustive_line_conservation_and_compaction():
    for line in product((0, 2, 4, 8, 16, 32), repeat=4):
        result, reward = merge_line(line)
        assert len(result) == 4
        assert sum(result) == sum(line)
        assert reward >= 0 and reward % 4 == 0
        nonzero = tuple(v for v in result if v)
        assert result == nonzero + (0,) * (4 - len(nonzero))


@pytest.mark.parametrize(
    ("action", "indices"),
    [(Action.UP, (0, 4)), (Action.RIGHT, (3, 7)), (Action.DOWN, (12, 8)), (Action.LEFT, (0, 4))],
)
def test_directions(action, indices):
    board = (2, 0, 0, 0, 2, 0, 0, 0) + (0,) * 8
    result, reward, moved = move(board, action)
    if action in (Action.UP, Action.DOWN):
        assert result[indices[0]] == 4
        assert reward == 4
    else:
        assert result[indices[0]] == result[indices[1]] == 2
        assert reward == 0
    assert moved == (result != board)
    assert sum(result) == sum(board)


DEAD_BOARD = (2, 4, 2, 4, 4, 2, 4, 2, 2, 4, 2, 4, 4, 2, 4, 2)


def test_game_over_and_adjacent_matches():
    assert not moves_available(DEAD_BOARD)
    for action in Action:
        assert move(DEAD_BOARD, action) == (DEAD_BOARD, 0, False)
    assert moves_available((0,) + DEAD_BOARD[1:])
    assert moves_available((4,) + DEAD_BOARD[1:])  # horizontal match
    assert moves_available(DEAD_BOARD[:4] + (2,) + DEAD_BOARD[5:])  # vertical match
