from scripts.cinema_release import plan, remap


def test_intro_is_four_seconds_and_learning_follows():
    movie = {
        "scenes": [
            {"kind": "opening", "start": 0, "duration": 6},
            {"kind": "countdown", "start": 6, "duration": 3},
            {"kind": "untrained", "start": 9, "duration": 6},
            {"kind": "training", "start": 15, "duration": 18},
        ]
    }
    ranges = plan(movie)
    assert sum(b - a for a, b in ranges[:2]) == 240
    assert remap(900, ranges) == 240
    assert remap(400, ranges) is None


def test_trim_keeps_chronology_and_uses_integer_frame_mapping():
    ranges = [(0, 150), (540, 630), (900, 930), (1020, 1900)]
    assert [remap(f, ranges) for a, b in ranges for f in range(a, b)] == list(range(1150))


def test_montage_is_last_three_quarters_of_a_second():
    ranges = plan({"scenes": [{"kind": "montage", "start": 30, "duration": 5}]})
    assert ranges == [(2055, 2100)]
