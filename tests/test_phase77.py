from collections import Counter

import pytest

from learning_2048.gen2.evolution import initial_population, new_rng
from learning_2048.gen2.lineage_cap import capped_population, founder_id, tournament
from learning_2048.gen2.live_archive import pair
from learning_2048.gen2.network import mutate
from learning_2048.gen2.sweep_archive import game_folder
from learning_2048.gen2.sweep_live import SweepLive
from scripts.phase73_train import semantic_result
from scripts.phase74_train import SweepTrainer
from scripts.phase75_run import StopRequested
from scripts.phase77_run import ROLES, check_evaluation
from scripts.phase77_train import CappedTrainer


@pytest.fixture
def setup():
    seed = 2**108 + 60000
    parents = initial_population(32, new_rng(seed))
    assessed = {p.id: {"fitness": -i} for i, p in enumerate(parents)}
    # Thirty members of the same founder, and two alternatives.
    founders = {p.id: founder_id(parents[0].id if i < 30 else p.id) for i, p in enumerate(parents)}
    return parents, assessed, founders


def test_founder_cap_elite_immigrants_and_original_mutation(setup):
    parents, assessed, founders = setup
    before = [p.record() for p in parents]
    seed = 77
    children, metadata = capped_population(parents, assessed, new_rng(seed), founders)
    repeated = capped_population(parents, assessed, new_rng(seed), founders)
    assert repeated == (children, metadata)
    counts = metadata["mutation_children_by_founder"]
    roots = metadata["founder_by_individual"]
    assert Counter(p.operation for p in children) == {"elite": 1, "mutation": 29, "immigrant": 2}
    assert len(children) == 32 and sum(counts.values()) == 29 and max(counts.values()) == 16
    assert metadata["short_tournaments"] > 0
    assert roots[children[0].id] == founders[parents[0].id]
    assert Counter(roots.values())[founders[parents[0].id]] == 17
    assert children[0].parent_id == parents[0].id and children[0].genome == parents[0].genome
    for child in children[1:30]:
        parent = next(p for p in parents if p.id == child.parent_id)
        assert roots[child.id] == founders[parent.id]
        assert (child.genome, child.changed_parameters) == mutate(parent.genome, child.seed)
    for immigrant in children[-2:]:
        assert immigrant.parent_id is None and roots[immigrant.id] == founder_id(immigrant.id)
        assert roots[immigrant.id] not in founders.values()
    assert [p.record() for p in parents] == before


def test_small_tournaments_keep_nonreplacement_and_no_candidate_stops(setup):
    parents, assessed, _ = setup
    rng = new_rng(7)
    assert tournament([parents[6]], assessed, rng) == parents[6]
    assert tournament([parents[2], parents[1]], assessed, rng) == parents[1]
    with pytest.raises(ValueError, match="No eligible"):
        tournament([], assessed, rng)
    with pytest.raises(ValueError, match="capacity"):
        capped_population(parents, assessed, rng, dict.fromkeys(assessed, "same founder"))


@pytest.fixture
def plan():
    seed = 2**108 + 60010
    return {
        "population_size": 32,
        "generation_seeds": [[seed + 1], [seed + 2]],
        "step_cap": 5,
        "evolution_seed": seed,
    }


def run(trainer, root, plan, guard=lambda: None, **kwargs):
    trainer(root, plan, SweepLive(root.name, 32, 1), guard, 1, reference=True, **kwargs).run()


def assert_equivalent(a, b):
    assert pair(a / "final", 0, 0) == pair(b / "final", 0, 0)
    for g in range(2):
        left, right = (pair(p / "populations", g, 0) for p in (a, b))
        assert left["population"] == right["population"]
        assert left["rng"] == right["rng"]
        assert left.get("founder_cap") == right.get("founder_cap")
        left, right = (pair(p / "results", g, 0) for p in (a, b))
        assert semantic_result(left) == semantic_result(right)
        for slot in range(32):
            assert (
                pair(game_folder(a, g), g, slot)["game"] == pair(game_folder(b, g), g, slot)["game"]
            )


def test_disabled_cap_matches_legacy_actions_fitness_parents_and_weights(tmp_path, plan):
    a, b = tmp_path / "legacy", tmp_path / "disabled"
    run(SweepTrainer, a, plan)
    run(CappedTrainer, b, plan, enabled=False)
    assert_equivalent(a, b)


def test_capped_resume_keeps_operations_weights_and_founder_metadata(tmp_path, plan):
    a, b = tmp_path / "full", tmp_path / "resume"
    run(CappedTrainer, a, plan)
    first = game_folder(b, 1) / "00001-00003.commit"

    def guard():
        if first.exists():
            raise StopRequested("Checkpoint interruption")

    with pytest.raises(StopRequested, match="Checkpoint interruption"):
        run(CappedTrainer, b, plan, guard)
    mark = (first.read_bytes(), first.stat().st_mtime_ns)
    run(CappedTrainer, b, plan)
    assert mark == (first.read_bytes(), first.stat().st_mtime_ns)
    assert_equivalent(a, b)


def test_independent_evaluation_keys_distinguish_both_generation_99_models():
    for role in ROLES[1:]:
        info = {"role": role, "generation": 99, "individual_id": "champion", "sha256": "genome"}
        game = {"schema_version": 1, "generation": 99, "individual_id": "champion", "seed": 500}
        row = {
            "schema_version": 1,
            "id": f"{role}-eval00000",
            "role": role,
            "genome_sha256": "genome",
            "game": game,
        }
        check_evaluation(row, info, 0, 500)
        with pytest.raises(ValueError, match="identity"):
            check_evaluation(row, {**info, "role": "initial"}, 0, 500)
