from dataclasses import replace

import pytest

from learning_2048.gen2.evolution import initial_population, new_rng, next_population
from scripts.phase78_guard import bytes_used
from scripts.phase78_run import load_plan
from scripts.phase78_train import parent_transition
from scripts.phase78_view import CombinedArchive


def test_branch_uses_all_parent_assessments_and_original_transition():
    generation_zero = initial_population(32, new_rng(78))
    people = [
        replace(member, generation=99, id=f"g099-i{i:03d}")
        for i, member in enumerate(generation_zero)
    ]
    scores = {p.id: {"individual_id": p.id, "fitness": i} for i, p in enumerate(people)}
    old_rng = new_rng(89)
    old_rng.integers(0, 30, 100)
    state = {"population": [p.record() for p in people], "rng": old_rng.bit_generator.state}
    result = {"report": {"assessments": list(scores.values())}}
    founders = {p.id: f"founder:g000-i{i:03d}" for i, p in enumerate(people)}
    new, ancestry, restored = parent_transition(state, result, founders)
    expected = next_population(people, scores, old_rng)
    assert new == expected and restored.bit_generator.state == old_rng.bit_generator.state
    assert all(p.generation == 100 for p in new) and len(ancestry) == 32
    assert ancestry[new[0].id] == founders[people[-1].id]
    assert ancestry[new[-1].id] == f"founder:{new[-1].id}"


def test_old_and_new_replay_routing_keeps_absolute_generation_numbers(tmp_path):
    old_plan = {"generation_seeds": [[g] for g in range(100)]}
    new_plan = {"generation_seeds": [[g] for g in range(100, 500)]}
    archive = CombinedArchive(tmp_path / "old", tmp_path / "new", old_plan, new_plan, 499)
    assert archive.select(99) is archive.old
    assert archive.select(100) is archive.new
    assert archive.new.plan["generation_seeds"][100] == [100]
    assert archive.select(499) is archive.new
    with pytest.raises(KeyError, match="Unknown generation"):
        archive.select(500)


def test_plan_has_distinct_old_independent_checkpoints_and_new_seeds():
    plan = load_plan()
    assert plan["comparison_generations"] == [0, 99, 199, 299, 399, 499]
    training = {seed for batch in plan["generation_seeds"] for seed in batch}
    assert len(training) == 1600 and training.isdisjoint(plan["independent_seeds"])
    assert training.isdisjoint(plan["technical_seeds"])


def test_budget_scanner_counts_nested_regular_files(tmp_path):
    leaf = tmp_path / "games"
    leaf.mkdir()
    (tmp_path / "readme").write_bytes(b"123")
    (leaf / "record").write_bytes(b"4567")
    assert bytes_used(tmp_path) == 7
