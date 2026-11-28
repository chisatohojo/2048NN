import numpy as np
import pytest

from learning_2048.gen2.evolution import initial_population, new_rng
from learning_2048.gen2.game import play
from learning_2048.gen2.live_archive import pair
from scripts.phase75_analyze import paired_delta
from scripts.phase75_run import (
    check_evaluation,
    evaluate,
    load_plan,
    select_champion,
)
from scripts.phase75_view import IndependentArchive


def test_registered_study_plan():
    plan = load_plan()
    selection = [seed for batch in plan["generation_seeds"] for seed in batch]
    independent = plan["independent_seeds"]
    assert len(selection) == len(set(selection)) == 400
    assert len(independent) == len(set(independent)) == 200
    assert set(selection).isdisjoint(independent)
    assert plan["comparison_generations"] == [0, 24, 49, 74, 99]
    assert plan["limits"]["seconds"] == 1800


def test_champion_keeps_fitness_tie_break_and_ignores_other_metrics():
    a = {"individual_id": "g000-i000", "fitness": 5, "mean_score": 1}
    b = {"individual_id": "g000-i001", "fitness": 5, "mean_score": 100}
    c = {"individual_id": "g000-i002", "fitness": 4, "mean_score": 500}
    assert select_champion([b, c, a]) == a


def test_paired_interval_keeps_seed_pairing():
    i = np.array([[0, 0], [0, 1], [1, 1]])
    result = paired_delta([10, 20], [13, 19], i)
    assert result["mean_difference"] == 1
    assert result["interval_95"] == pytest.approx([-0.9, 2.9])
    assert (result["positive"], result["ties"], result["negative"]) == (1, 0, 1)


def test_evaluation_resume_preserves_commits_and_read_only_replay(tmp_path, monkeypatch):
    person = initial_population(1, new_rng(7))[0]
    info = {"generation": 0, "individual_id": person.id, "sha256": person.record()["sha256"]}
    selection = {"champions": [info]}
    plan = {"step_cap": 1, "independent_seeds": [150, 151]}
    metrics = dict.fromkeys(
        ["encode_ns", "hash_ns", "write_verify_ns", "commits", "game_compute_ns", "inference_ns"], 0
    )
    seen = []

    def one_game(individual, seed, cap):
        seen.append(seed)
        return play(individual, seed, cap)

    def interrupt():
        if seen:
            raise InterruptedError

    monkeypatch.setattr("scripts.phase75_run.play", one_game)
    with pytest.raises(InterruptedError):
        evaluate(tmp_path, plan, selection, {0: person}, metrics, interrupt)
    folder = tmp_path / "independent" / "00000"
    first = pair(folder, 0, 0)
    marker = (folder / "00000-00000.commit").stat().st_mtime_ns
    digest = evaluate(tmp_path, plan, selection, {0: person}, metrics, lambda: None)
    assert seen == [150, 151]
    assert len(digest) == 64 and metrics["commits"] == 2
    assert pair(folder, 0, 0) == first
    assert (folder / "00000-00000.commit").stat().st_mtime_ns == marker
    with pytest.raises(ValueError, match="identity mismatch"):
        check_evaluation(first, info, 0, 151)
    archive = IndependentArchive(tmp_path, plan, selection)
    assert archive.catalog()["seeds"] == ["150", "151"]
    data = archive.game(0, 0)
    assert data["seed_role"] == "independent"
    assert data["id"] == "g000-eval00000"
    assert data["frames"][-1]["board"] == first["game"]["finish"]["board"]
    with pytest.raises(KeyError):
        archive.game(0, 2)
    with pytest.raises(KeyError):
        archive.game(99, 0)
