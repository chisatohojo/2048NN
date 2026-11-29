import json

import pytest

from scripts.phase75_run import StopRequested
from scripts.phase76_analyze import compare_summary, disagreement
from scripts.phase76_run import PROBES, RUN_IDS, StudyBudget, lineage_plan, load_plan, registration


def test_registered_seed_roles_and_diagnostic_probes():
    plan = load_plan()
    counts = []
    selection = set()
    roots = set()
    for tag in RUN_IDS:
        local = lineage_plan(plan, tag)
        local_seeds = {s for batch in local["generation_seeds"] for s in batch}
        assert selection.isdisjoint(local_seeds)
        selection.update(local_seeds)
        assert roots.isdisjoint(local["initialization_draws"])
        roots.update(local["initialization_draws"])
        counts.append(len(local_seeds))
        assert local["independent_seeds"] == plan["independent_seeds"]
    assert counts == [400, 400, 400]
    assert len(roots) == 96 and selection.isdisjoint(plan["independent_seeds"])
    probes = json.loads(PROBES.read_bytes())
    assert probes["role"] == "diagnostic_only"
    assert [row["step"] for row in probes["probes"]] == list(range(0, 65, 4))


def test_budget_epoch_survives_restart(tmp_path, monkeypatch):
    path = tmp_path / "registration.json"
    monkeypatch.setattr("scripts.phase76_run.time.time", lambda: 100)
    assert registration(path, {"source_commit": "pinned"})["epoch"] == 100
    monkeypatch.setattr("scripts.phase76_run.time.time", lambda: 1820)
    epoch = registration(path, {"source_commit": "pinned"})["epoch"]
    with pytest.raises(StopRequested, match="Cumulative"):
        StudyBudget(epoch, 0, {"soft_seconds": 1710})()


def test_summary_counts_independent_lineages_and_keeps_seed_ci_separate():
    values = [
        {"score": {"mean_difference": 5, "interval_95": [1, 9], "pairs": 200}},
        {"score": {"mean_difference": -1, "interval_95": [-2, 1], "pairs": 200}},
        {"score": {"mean_difference": 2, "interval_95": [-1, 3], "pairs": 200}},
    ]
    results = compare_summary([{**row, "relative_improvement": 0.1} for row in values])
    assert results["lineages"] == 3
    assert results["game_seeds_per_lineage"] == 200
    assert results["positive"] == 2 and results["negative"] == 1
    assert results["intervals_entirely_positive"] == 1
    assert results["mean_difference"] == 2
    assert results["difference_range"] == [-1, 5]


def test_disagreement_weights_each_unordered_pair_and_board_equally():
    assert disagreement([[0, 1], [0, 1], [2, 1]]) == pytest.approx(2 / 6)
