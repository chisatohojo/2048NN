import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from learning_2048.rules import move
from learning_2048_phase3f.experience import Experience, frozen_game
from learning_2048_phase3f.experiment import SEEDS, pair_check, plan, teachers_for
from learning_2048_phase3f.model import Config, FixedTuple, consume
from learning_2048_phase14 import kernel as old
from learning_2048_phase14.mechanics import PATTERNS, RADIX, tiles


@pytest.fixture(scope="module")
def teachers():
    return teachers_for(SEEDS[0])


def reference(weights, afters, gains, first, length, terminated, bonus):
    # Independent scalar reference, including float32 writes and shared active features.
    def indices(board):
        return [sum(int(board[j]) * RADIX**k for k, j in enumerate(p)) for p in PATTERNS]

    def value(board):
        return sum(float(weights[p, i]) for p, i in enumerate(indices(board)))

    deltas = []
    for t in range(length):
        target = 0.0
        if not (terminated and t + 1 == length):
            target = float(gains[t + 1]) + bonus * int(first[t + 1])
            if max(afters[t + 1]) < 11:
                target += value(afters[t + 1])
        delta = target - value(afters[t])
        for p, i in enumerate(indices(afters[t])):
            weights[p, i] = float(weights[p, i]) + 0.1 * delta / 17
        deltas.append(delta)
    return deltas


@pytest.mark.parametrize("bonus", [0, 4096])
@pytest.mark.parametrize("terminated", [False, True])
def test_scalar_td_reference_temporal_alignment_and_shared_features(bonus, terminated):
    afters = np.zeros((3, 16), np.int8)
    afters[0, 0] = 1
    afters[1, 4] = 2
    afters[2, 15] = 11
    gains = np.array([123456, 4, 2048], np.int64)  # current reward must never enter own value
    first = np.array([False, False, True])
    w = np.zeros((17, RADIX**4), np.float32)
    expected = w.copy()
    deltas = reference(expected, afters, gains, first, 2, terminated, bonus)
    got = consume(w, afters, gains, first, 2, terminated, 0.1, bonus)
    np.testing.assert_array_equal(w, expected)
    assert got == pytest.approx((np.mean(np.abs(deltas)), max(abs(x) for x in deltas)))


def test_zero_bonus_matches_existing_update_given_same_next_action_target():
    afters = np.zeros((2, 16), np.int8)
    afters[0, 0] = 1
    afters[1, 15] = 3
    gains = np.array([2048, 8], np.int64)
    first = np.zeros(2, np.bool_)
    rng = np.random.default_rng(7)
    w = rng.normal(0, 0.01, (17, RADIX**4)).astype(np.float32)
    expected = w.copy()
    target = gains[1] + old.value(expected, afters[1])
    old.update(expected, afters[0], old.td_target(np.array([target]), False, True), 0.1)
    consume(w, afters, gains, first, 1, False, 0.1, 0)
    np.testing.assert_array_equal(w, expected)


def test_hand_calculated_bonus_goes_to_preceding_afterstate_only():
    a = np.zeros((2, 16), np.int8)
    a[0, 0] = 1
    a[1, 15] = 11
    gains = np.array([0, 2048], np.int64)
    first = np.array([False, True])
    u = np.zeros((17, RADIX**4), np.float32)
    b = u.copy()
    consume(u, a, gains, first, 1, False, 0.1, 0)
    consume(b, a, gains, first, 1, False, 0.1, 4096)
    for p, i in enumerate(old.addresses(a[0])):
        assert u[p, i] == np.float32(0.1 * 2048 / 17)
        assert b[p, i] == np.float32(0.1 * 6144 / 17)
    assert not np.array_equal(u, b)
    terminal = np.ones_like(u)
    expected = terminal.copy()
    old.update(expected, a[0], 0.0, 0.1)
    consume(terminal, a, gains, first, 1, True, 0.1, 4096)
    np.testing.assert_array_equal(terminal, expected)


@pytest.mark.parametrize("seed", [2400000000, 2400000001, 2400000002, 2400000003])
def test_fixed_teacher_parity_and_original_game_moves(teachers, seed):
    e = frozen_game(teachers, seed)
    legacy = teachers[e.teacher].episode(seed)
    assert e.actions[: e.length].tolist() == legacy["actions"]
    assert e.record()["score"] == legacy["score"]
    assert e.won == legacy["won"] and e.length == legacy["length"]
    assert e.first_wins[: e.length].sum() == int(e.won)
    assert e.actions[e.length] == -1  # terminal sentinel
    for t in range(e.length):
        board, gain, legal = move(tiles(e.states[t]), int(e.actions[t]))
        assert legal and board == tiles(e.afters[t]) and gain == e.gains[t]
        changed = np.flatnonzero(e.states[t + 1] != e.afters[t])
        assert len(changed) == 1
        i = changed[0]
        assert e.afters[t, i] == 0 and e.states[t + 1, i] in (1, 2)


def test_truncation_has_unexecuted_teacher_lookahead_and_nonzero_bootstrap(teachers):
    e = frozen_game(teachers, 2400000000, max_steps=1)
    assert not e.terminated and e.length == 1 and e.actions[1] >= 0
    board, gain, legal = move(tiles(e.states[1]), int(e.actions[1]))
    assert legal and board == tiles(e.afters[1]) and gain == e.gains[1]
    w = np.ones((17, RADIX**4), np.float32)
    td = consume(w, e.afters, e.gains, e.first_wins, 1, False, 0.1, 0)
    assert td[0] == pytest.approx(float(e.gains[1]))
    assert len(e.record(transitions=True)["transitions"]) == 1


def test_no_learner_actions_leak_and_both_input_chains_identical(teachers):
    models = {n: FixedTuple(Config(2400000000, b)) for n, b in (("U", 0), ("B", 4096))}
    for game in range(3):
        e = frozen_game(teachers, 2400000000 + game)
        before = e.payload()
        for model in models.values():
            model.ingest(e)
        assert e.payload() == before
        assert frozen_game(teachers, 2400000000 + game).digest() == e.digest()
        pair_check(models)
    models["U"].weights.fill(1000)
    models["B"].weights.fill(-1000)
    assert (
        frozen_game(teachers, 2400000000).payload() == frozen_game(teachers, 2400000000).payload()
    )
    assert models["U"].steps == models["B"].updates
    assert not any(
        a.flags.writeable for a in (e.states, e.afters, e.actions, e.gains, e.first_wins)
    )


def test_save_restore_resume_identical_across_game_boundaries(teachers, tmp_path):
    models = {n: FixedTuple(Config(2400000000, b)) for n, b in (("U", 0), ("B", 4096))}
    resumed = {}
    for game in range(4):
        e = frozen_game(teachers, 2400000000 + game)
        for model in models.values():
            model.ingest(e)
        if game == 1:
            for name, model in models.items():
                p = tmp_path / f"{name}.npz"
                model.save(p)
                resumed[name] = FixedTuple.load(p)
        if game >= 2:
            for model in resumed.values():
                model.ingest(e)
    for name, m in models.items():
        np.testing.assert_array_equal(m.weights, resumed[name].weights)
        assert m.state() == resumed[name].state()
    pair_check(resumed)
    with pytest.raises(FileExistsError):
        models["U"].save(tmp_path / "U.npz")
    with pytest.raises(ValueError):
        models["U"].ingest(e)


def test_first_bonus_ledger_resets_but_is_once_per_game():
    # Two synthetic wins with a distinct preceding afterstate in each game.
    models = {n: FixedTuple(Config(2400000000, b)) for n, b in (("U", 0), ("B", 4096))}
    for game in range(2):
        states = np.zeros((3, 16), np.int8)
        afters = states.copy()
        afters[0, 0] = 1
        afters[1, 15] = 11
        arrays = [
            states,
            afters,
            np.array([0, 0, -1], np.int8),
            np.array([0, 2048, 0], np.int64),
            np.array([False, True, False]),
        ]
        for a in arrays:
            a.setflags(write=False)
        e = Experience(2400000000 + game, "B1", *arrays, 2, True, True)
        for m in models.values():
            m.ingest(e)
    pair_check(models)
    assert models["B"].bonus_sum == 8192 and models["B"].bonus_events == 2
    assert models["U"].bonus_sum == 0
    assert models["U"].game_score_sum == models["B"].game_score_sum == 4096
    assert not np.array_equal(models["U"].weights, models["B"].weights)


@pytest.mark.parametrize("bad", [np.nan, np.inf, 1e10])
def test_numeric_divergence_safely_detected(bad, tmp_path):
    m = FixedTuple(Config(2400000000, 0))
    m.weights.fill(bad)
    with pytest.raises(FloatingPointError):
        m.save(tmp_path / "bad.npz")
    a = np.zeros((2, 16), np.int8)
    with pytest.raises(FloatingPointError):
        consume(m.weights, a, np.zeros(2, np.int64), np.zeros(2, np.bool_), 1, True, 0.1, 0)


def test_reject_writable_experience_and_invalid_config(teachers):
    e = frozen_game(teachers, 2400000000)
    m = FixedTuple(Config(2400000000, 0))
    with pytest.raises(ValueError):
        m.ingest(replace(e, afters=e.afters.copy()))
    with pytest.raises(ValueError):
        Config(2400000000, 1)
    with pytest.raises(TypeError):
        m.episode(2400000000, learning=True)
    assert plan()["validation_seeds"] == [93000, 93499]
    assert plan()["final_sets_used"] is False


def test_canonical_hash_contains_transition_and_next_action(teachers):
    e = frozen_game(teachers, 2400000000, max_steps=2)
    a = e.actions.copy()
    a[-1] = (a[-1] + 1) % 4
    a.setflags(write=False)
    assert replace(e, actions=a).digest() != e.digest()
    assert hashlib.sha256(e.payload()).hexdigest() == e.digest()
    assert json.loads(json.dumps(e.record(transitions=True)))["seed"] == e.seed
    assert Path("configs/phase3f-plan.json").exists()
