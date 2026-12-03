from pathlib import Path

import pytest

from scripts.phase710_experiment import seal
from scripts.phase717_learning import Clock, journal
from scripts.phase717_statistics import contrast


def test_cpu_clock_carries_process_and_wall_independently(monkeypatch):
    cpu, wall = iter((100, 150)), iter((4, 254))
    monkeypatch.setattr("scripts.phase717_learning.time.process_time_ns", lambda: next(cpu))
    monkeypatch.setattr("scripts.phase717_learning.time.perf_counter_ns", lambda: next(wall))
    assert Clock(400, 900).read() == {"cpu_ns": 450, "wall_ns": 1150}


def locks(folder: Path, *, stale=False):
    seal(
        folder / "clock-start",
        0,
        {
            "id": "begin-0",
            "identity": "study",
            "cpu_base_ns": 0,
            "wall_base_ns": 0,
        },
    )
    if not stale:
        seal(
            folder / "clock-end",
            0,
            {
                "id": "end-0",
                "identity": "study",
                "cpu_ns": 10,
                "wall_ns": 99,
                "games": 2,
                "status": "paused",
            },
        )


def test_restoration_requires_sealed_cpu_interval(tmp_path):
    locks(tmp_path, stale=True)
    with pytest.raises(RuntimeError, match="Unsealed CPU interval"):
        journal(tmp_path, "study")


def test_cpu_journal_detects_restarted_cumulative_clock(tmp_path):
    locks(tmp_path)
    assert journal(tmp_path, "study")[1]["cpu_ns"] == 10
    seal(
        tmp_path / "clock-start",
        1,
        {
            "id": "begin-1",
            "identity": "study",
            "cpu_base_ns": 0,
            "wall_base_ns": 99,
        },
    )
    seal(
        tmp_path / "clock-end",
        1,
        {
            "id": "end-1",
            "identity": "study",
            "cpu_ns": 20,
            "wall_ns": 110,
            "games": 3,
            "status": "complete",
        },
    )
    with pytest.raises(RuntimeError, match="interval chain"):
        journal(tmp_path, "study")


def test_six_pair_joint_bootstrap_keeps_common_seed_alignment():
    plan = {"evaluation_games": 2, "bootstrap_seed": 4, "bootstrap_draws": 400}
    series = [([0, 0], [2, 0]), ([0, 0], [0, 2])] * 3
    proof = contrast(plan, series)
    assert proof["paired_shared_seed"]["interval_95"] == [1.0, 1.0]
    assert proof["independent_six_pairs_t95"] == [1.0, 1.0]
    assert proof["by_pair"][0]["interval_95"] == [0.0, 2.0]
