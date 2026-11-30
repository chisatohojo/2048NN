"""Branch routing and diagnostics for the 900-generation archive."""

import pytest

from scripts.phase79_analyze import diagnose, founder_map, terminal_summary
from scripts.phase79_run import FIRST_RUN, PARENT, RUN
from scripts.phase79_view import SegmentedArchive


def test_catalog_routes_across_both_boundaries():
    plans = [
        {"generation_seeds": [[i] * 4 for i in span]}
        for span in (range(100), range(100, 500), range(500, 900))
    ]
    generations = [
        {
            "generation": g,
            "games": 128,
            "mean_score": 200,
            "mean_fitness": 5,
            "best_score": g,
            "max_tile": 64,
            "representative_game": f"g{g:03d}-game00000",
        }
        for g in range(503)
    ]
    archive = SegmentedArchive(plans, generations)
    assert [archive.select(g).root for g in (99, 100, 499, 500)] == [FIRST_RUN, PARENT, PARENT, RUN]
    assert archive.catalog(498, 3)["generations"][2]["seeds"] == ["500"] * 4
    assert archive.catalog(500, 99)["total"] == 503
    assert len(archive.catalog(500, 99)["generations"]) == 3
    with pytest.raises(KeyError):
        archive.select(503)


def test_high_tile_terminal_summary_keeps_2048_out_of_misses():
    records = [
        {"max_tile": 1024, "remaining_steps_after_1024": 12, "end_reason": "natural_game_over"},
        {"max_tile": 1024, "remaining_steps_after_1024": 18, "end_reason": "step_cap"},
        {"max_tile": 2048, "remaining_steps_after_1024": 99, "end_reason": "natural_game_over"},
    ]
    result = terminal_summary(records)
    assert result["reached_1024"] == 3
    assert result["reached_2048"] == 1
    assert result["finished_below_2048_by_reason"] == {"natural_game_over": 1, "step_cap": 1}
    assert result["moves_after_1024_in_games_finishing_below_2048"]["median"] == 15


def test_partial_block_uses_observed_denominator_and_founders_span_archives():
    rows = [
        {
            "games": 128,
            "steps": 512,
            "mean_score": 10,
            "generation": g,
            "reached": {"1024": 0, "2048": 0},
        }
        for g in range(102)
    ]
    rows[-1]["reached"] = {1024: 0, 2048: 0}
    ancestry = [
        {"id": "g099-i001", "parent_id": None},
        {"id": "g100-i000", "parent_id": "g099-i001"},
        {"id": "g500-i007", "parent_id": "g100-i000"},
    ]
    assert founder_map(ancestry)["g500-i007"] == "founder:g099-i001"
    report = diagnose({}, {"generations": rows, "ancestry": ancestry, "high_tile_games": []}, None)
    assert [b["games"] for b in report["blocks"]] == [12800, 256]
    assert report["blocks"][-1]["mean_steps"] == 4
    assert report["independent_after_1024"] is None
