"""Long-game stream and segment regression tests."""

import numpy as np

from learning_2048_phase610.expectimax_fast import play2
from scripts.experiment_phase613 import rng_state
from scripts.phase613_core import advance, initial, streams


def test_long_stream_has_old_prefix():
    a, b = streams(145000000000001, 4000)
    c, d = streams(145000000000001, 12000)
    np.testing.assert_array_equal(a, c[:4002])
    np.testing.assert_array_equal(b, d[:4000])
    generator = np.random.default_rng()
    generator.bit_generator.state = rng_state(145000000000001, 2 * 123)
    np.testing.assert_array_equal(generator.random(2), c[123])


def test_segments_match_original_and_resume():
    weights = np.zeros((17, 65536), dtype=np.float64)
    chance, ties = streams(145000000000002, 200)
    old = play2(weights, chance, ties, 0)
    whole = advance(weights, initial(chance), 0, False, 0, chance, ties, 200)
    a = advance(weights, initial(chance), 0, False, 0, chance, ties, 50)
    if a[-1]:
        combined = a[3]
    else:
        b = advance(weights, a[0], a[1], a[2], len(a[3]), chance, ties, 150)
        combined = np.concatenate((a[3], b[3]))
        np.testing.assert_array_equal(b[0], whole[0])
        assert b[1] == whole[1]
    np.testing.assert_array_equal(combined, old[7])
    assert whole[1] == old[0]
    assert len(whole[3]) == old[2]
    assert bool(whole[-1]) == bool(old[4])


def test_high_tile_snapshot_can_be_replayed():
    weights = np.zeros((17, 65536), dtype=np.float64)
    chance, ties = streams(145000000000003, 10)
    board = np.zeros(16, np.int8)
    board[:2] = 12
    result = advance(weights, board, 0, True, 0, chance, ties, 1)
    assert result[7][0] == 1
    np.testing.assert_array_equal(result[6][0], result[0])
    assert result[8][0] == result[1] == 8192
    later = advance(weights, result[0], result[1], result[2], 1, chance, ties, 2)
    repeat = advance(weights, result[6][0], result[8][0], True, 1, chance, ties, 2)
    np.testing.assert_array_equal(later[0], repeat[0])
    np.testing.assert_array_equal(later[3], repeat[3])
