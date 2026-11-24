import base64
import copy
import math

import numpy as np
import pytest

from learning_2048.gen2.evolution import (
    Individual,
    evaluate_individual,
    initial_population,
    new_rng,
    next_population,
)
from learning_2048.gen2.game import play, replay
from learning_2048.gen2.network import (
    GENOME_BYTES,
    PARAMETERS,
    SHAPES,
    Policy,
    active_features,
    encode_board,
    initialize,
    mutate,
    select_action,
)
from learning_2048.rules import Action, move
from scripts.phase71_trial import run_trial
from scripts.phase613r_store import Store

TECH = 2**100 + 2_000


def test_encoding_covers_tiles_and_empty():
    board = (0, *(2**i for i in range(1, 16)))
    encoded = encode_board(board).reshape(16, 18)
    assert encoded.shape == (16, 18)
    np.testing.assert_array_equal(encoded.sum(axis=1), np.ones(16))
    np.testing.assert_array_equal(encoded.argmax(axis=1), np.arange(16))
    assert active_features([65536, 131072, 262144, *([0] * 13)])[:3] == [16, 35, 53]
    assert not np.array_equal(encode_board(board), encode_board(board[::-1]))
    with pytest.raises(ValueError, match="Invalid tile"):
        encode_board([3, *([0] * 15)])


def test_reference_and_sparse_inference_agree():
    assert sum(math.prod(shape) for shape in SHAPES) == PARAMETERS == 20_708
    rng = new_rng(TECH)
    for j in range(4):
        model = Policy(initialize(TECH + j))
        for board in rng.integers(0, 17, (64, 16)):
            tiles = [2 ** int(rank) if rank else 0 for rank in board]
            dense, sparse = model.reference_logits(tiles), model.logits(tiles)
            np.testing.assert_allclose(dense, sparse, rtol=2e-5, atol=2e-6)
            mask = [move(tuple(tiles), i)[2] for i in range(4)]
            assert model.choose(tiles, mask) == select_action(dense, mask)
        assert not model.w1.flags.writeable
    with pytest.raises(ValueError, match="size"):
        Policy(bytes(GENOME_BYTES - 1))
    invalid = np.zeros(PARAMETERS, dtype="<f4")
    invalid[-1] = np.inf
    with pytest.raises(ValueError, match="Non-finite"):
        Policy(invalid.tobytes())


def test_legality_ties_and_direction_order():
    model = Policy(bytes(GENOME_BYTES))
    board = (2, *([0] * 15))
    mask = [move(board, direction)[2] for direction in Action]
    assert mask == [False, True, True, False]
    assert model.choose(board, mask) == Action.RIGHT
    assert select_action([100, 2, 2, 500], mask) == Action.RIGHT
    assert model.choose(board, [False] * 4) is None
    with pytest.raises(ValueError, match="logits"):
        select_action([1, 2, np.nan, 5], mask)


def test_genome_records_selection_and_mutation():
    population = initial_population(32, new_rng(TECH + 10))
    records = [individual.record() for individual in population]
    assert len({r["sha256"] for r in records}) == 32
    assert Individual.restore(records[0]) == population[0]
    damaged = {**records[0], "sha256": records[1]["sha256"]}
    with pytest.raises(ValueError, match="SHA"):
        Individual.restore(damaged)
    assessments = {individual.id: {"fitness": i} for i, individual in enumerate(population)}
    children = next_population(population, assessments, new_rng(TECH + 11))
    assert children == next_population(population, assessments, new_rng(TECH + 11))
    assert [p.operation for p in children].count("immigrant") == 2
    assert children[0].operation == "elite"
    assert children[0].genome == population[-1].genome
    parents = {p.id: p for p in population}
    for child in children[1:-2]:
        assert 0 < child.changed_parameters < PARAMETERS
        assert (child.genome, child.changed_parameters) == mutate(
            parents[child.parent_id].genome, child.seed
        )
    assert [individual.record() for individual in population] == records


def test_common_seeds_and_observer_noninterference():
    left, right = initial_population(2, new_rng(TECH + 20))
    seed = TECH + 21
    frames = []
    recorded, _ = play(left, seed, 25, frame_sink=frames.append)
    plain, _ = play(left, seed, 25)
    other, _ = play(right, seed, 25)
    assert recorded == plain
    assert plain["start"] == other["start"]
    replayed = []
    replay(recorded, 25, frame_sink=replayed.append)
    assert replayed == frames
    tampered = copy.deepcopy(recorded)
    data = bytearray(base64.b64decode(tampered["moves_b64"]))
    data[0] ^= 64
    tampered["moves_b64"] = base64.b64encode(data).decode("ascii")
    with pytest.raises(ValueError, match="Replay spawn"):
        replay(tampered, 25)
    assert evaluate_individual(left, [plain], [seed])["fitness"] == math.log1p(plain["score"])
    with pytest.raises(ValueError, match="common seed batch"):
        evaluate_individual(left, [plain], [seed + 1])
    with pytest.raises(ValueError, match="Game owner"):
        evaluate_individual(right, [plain], [seed])


@pytest.mark.parametrize("interrupt_after", [3, 8])
def test_resume_matches_full_run(tmp_path, interrupt_after):
    plan = {
        "evolution_seed": TECH + 30,
        "population_size": 4,
        "generation_seeds": [[TECH + i, TECH + i + 1] for i in (31, 33)],
        "step_cap": 40,
    }
    full, resumed = tmp_path / "full", tmp_path / "resumed"
    run_trial(full, plan)
    assert run_trial(resumed, plan, stop_after=interrupt_after) is None
    before = {p: p.read_bytes() for p in (resumed / "games").glob("*.commit")}
    run_trial(resumed, plan)
    assert {p: p.read_bytes() for p in before} == before
    for directory, fields in (
        ("games", ("id", "game", "genome_sha256")),
        ("populations", ("population", "rng", "events")),
        ("results", ("id", "events", "representative")),
    ):
        records = [
            [[item[key] for key in fields] for _, item in Store(root / directory).iter_records()]
            for root in (full, resumed)
        ]
        assert records[0] == records[1]
    assert len(Store(resumed / "games").load()) == 16
    assert run_trial(resumed, plan)["report"]["generation"] == 1
    with pytest.raises(ValueError, match="registered plan"):
        run_trial(resumed, {**plan, "step_cap": 41})


def test_checkpoint_corruption_stops_recovery(tmp_path):
    store = Store(tmp_path)
    record = store.save(0, 0, {"id": "valid"})
    with pytest.raises(FileExistsError):
        store.save(0, 0, {"id": "replacement"})
    (tmp_path / record["data"]).write_text('{"id":"changed"}')
    with pytest.raises(RuntimeError, match="hash"):
        store.load()
