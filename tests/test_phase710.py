"""Independent value tree and the learning/update invariants."""

from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from learning_2048.afterstate.game import Game, evaluate_game, neural
from learning_2048.afterstate.search import action_values, choose, spawn_tree
from learning_2048.afterstate.training import Replay, ValueNetwork, input_features, target_values
from learning_2048.afterstate.value import PARAMETERS, initialize, pack, predict, ranks, unpack
from learning_2048.env import Game2048Env
from learning_2048.gen2.game import replay
from learning_2048.gen2.network import encode_board
from learning_2048.rules import move
from learning_2048_phase6.kernel import candidates

TERMINAL = (2, 4, 2, 4, 4, 2, 4, 2, 2, 4, 2, 4, 4, 2, 4, 2)


def flat_value(value):
    parts = [x.copy() for x in unpack(initialize(1))]
    for item in parts:
        item.fill(0)
    parts[-1].fill(value)
    return unpack(pack(parts))


def reference_value(board, p):
    w1, b1, w2, b2, w3, b3 = p
    return float((np.tanh(np.tanh(encode_board(board) @ w1 + b1) @ w2 + b2) @ w3 + b3)[0])


def reference_q(board, p, depth):
    scores = np.full(4, -np.inf)
    for a in range(4):
        after, reward, legal = move(board, a)
        if not legal:
            continue
        if depth == 1:
            continuation = reference_value(after, p)
        else:
            empty = [i for i, tile in enumerate(after) if tile == 0]
            continuation = 0
            for i in empty:
                for tile, probability in ((2, 0.9), (4, 0.1)):
                    next_board = (*after[:i], tile, *after[i + 1 :])
                    outcomes = reference_q(next_board, p, 1)
                    best = max(outcomes) if np.isfinite(outcomes).any() else 0.0
                    continuation += probability * best / len(empty)
        scores[a] = reward / 1024 + continuation
    return scores


def test_network_and_high_tile_encoding():
    raw = initialize(100)
    p = unpack(raw)
    assert len(raw) == PARAMETERS * 4 == 82_436
    assert sum(a.size for a in p) == 20_609
    assert all(np.count_nonzero(b) == 0 for b in p[1::2])
    assert pack(p) == raw and initialize(100) == raw and initialize(101) != raw
    board = (0, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 131072)
    assert np.allclose(predict(ranks(board)[None], p), reference_value(board, p), atol=2e-6)
    saturated = (*board[:-1], 262144)
    assert reference_value(board, p) == reference_value(saturated, p)


def test_reward_units_legal_mask_and_tie():
    board = (2, 2, *([0] * 14))
    q, mask, nodes, leaves = action_values(ranks(board), flat_value(2.25), 1)
    assert mask.tolist() == [False, True, True, True]
    assert q.tolist() == [-np.inf, 2.25 + 4 / 1024, 2.25, 2.25 + 4 / 1024]
    assert choose(q, mask) == 1
    assert (nodes, leaves) == (1, 3)


@pytest.mark.parametrize("depth", [1, 2])
def test_fixed_search_matches_independent_rules(depth):
    p = unpack(initialize(103))
    rng = np.random.default_rng(1234)
    boards = [
        TERMINAL,
        (2, 2, 4, 8, 64, 32, 16, 64, 16, 8, 128, 256, 2, 4, 2, 4),
        (2, 2, *([0] * 14)),
        *[tuple(map(int, rng.choice([0, 2, 4, 8, 16, 64, 1024, 8192], 16))) for _ in range(16)],
    ]
    for board in boards:
        ranked = ranks(board)
        previous = ranked.copy()
        q, mask, nodes, _ = action_values(ranked, p, depth)
        expected = reference_q(board, p, depth)
        assert np.array_equal(mask, np.isfinite(expected))
        assert np.allclose(q[mask], expected[mask], rtol=2e-6, atol=2e-6)
        assert np.array_equal(ranked, previous)
        if not mask.any():
            assert choose(q, mask) is None and nodes == 1


def test_chance_probabilities_and_terminal_target():
    board = (2, 2, *([0] * 14))
    after, _, legal = candidates(ranks(board))
    branches, parents, mass = spawn_tree(after, legal)
    for action in np.flatnonzero(legal):
        entries = parents == action
        count = int((after[action] == 0).sum())
        assert int(entries.sum()) == 2 * count
        assert mass[entries].sum() == pytest.approx(1)
        by_rank = Counter()
        for outcome, p in zip(branches[entries], mass[entries], strict=True):
            [cell] = np.flatnonzero(outcome != after[action])
            by_rank[int(outcome[cell])] += p
        assert dict(by_rank) == pytest.approx({1: 0.9, 2: 0.1})
    net = ValueNetwork(pack(flat_value(2.25)))
    target = target_values(net, np.array([ranks(TERMINAL), ranks(board)]))
    assert target.tolist() == [0, 2.25 + 4 / 1024]
    assert not target.requires_grad and all(p.grad is None for p in net.parameters())
    assert net(input_features(ranks(board)[None])).requires_grad


def test_fifo_capacity_snapshot_and_nonfinite():
    ring = Replay(3)
    for i in range(6):
        board = np.full(16, i, np.int8)
        ring.append(board, board)
    restored = Replay(3)
    restored.restore(ring.snapshot())
    assert restored.snapshot() == ring.snapshot() and restored.size == 3
    assert set(restored.sample(np.random.default_rng(99), 3)[:, 0, 0]) == {3, 4, 5}
    q = np.array([0, np.nan, -np.inf, 1])
    with pytest.raises(FloatingPointError):
        choose(q, np.array([True, True, False, True]))
    invalid = [a.copy() for a in flat_value(0)]
    invalid[-1][0] = np.inf
    with pytest.raises(FloatingPointError):
        pack(invalid)
    with pytest.raises(FloatingPointError):
        predict(np.zeros((1, 16), np.int8), flat_value(10001))


def test_inference_does_not_use_spawn_rng_and_game_replays():
    seed = 2**108 + 5_010_002
    game = Game(seed, 32)
    env = Game2048Env(terminate_on_win=False)
    observation, _ = env.reset(seed=seed)
    assert game.start == observation.tolist()
    decide = neural(unpack(initialize(23)), 2)
    rng = game.rng.bit_generator.state
    choices = candidates(game.board)
    decide(game.board, choices, game.rng)
    assert game.rng.bit_generator.state == rng
    result = evaluate_game(game, "unit", 0, decide, lambda: None)
    assert result["game"]["end_reason"] == "step_cap"
    replay(result["game"], 32)


def test_resume_keeps_actual_td_updates_and_game_rng(tmp_path):
    from scripts.phase710_config import StopRequested
    from scripts.phase710_experiment import checkpoint_identity, checkpoint_rows, train

    spec = {
        "id": "unit",
        "initialization_seed": 123456781,
        "exploration_seed": 123456782,
        "sampling_seed": 123456783,
        "game_seeds": [2**108 + 5_010_010 + i for i in range(4)],
    }
    plan = {
        "step_cap": 32,
        "learning_rate": 0.001,
        "gradient_bound": 10000,
        "epsilon": 0.1,
        "capacity": 31,
        "warmup": 8,
        "update_every": 2,
        "sync_every": 4,
        "batch": 8,
        "checkpoint_games": 2,
    }
    control, stopped = tmp_path / "uninterrupted", tmp_path / "resumed"
    train(control, plan, spec, "test", lambda: None, progress=False)

    def pause(learner, game):
        if learner.steps == 76 and game.tape:
            raise StopRequested("pause")

    with pytest.raises(StopRequested):
        train(stopped, plan, spec, "test", lambda: None, hook=pause, progress=False)
    protected = {
        p: (p.stat().st_mtime_ns, p.read_bytes()) for p in stopped.rglob("*") if p.is_file()
    }
    train(stopped, plan, spec, "test", lambda: None, progress=False)
    assert all(
        (p.stat().st_mtime_ns, p.read_bytes()) == snapshot for p, snapshot in protected.items()
    )
    identity = checkpoint_identity(plan, spec, "test")

    def semantic(root: Path):
        games, updates = [], []
        for _, row in checkpoint_rows(root, identity):
            games.extend(row["games"])
            updates.extend(row["updates"])
        assert len(games) == 4 and len(updates) > 4 and row["active"] is None
        return games, updates, row["learner"]

    assert semantic(control) == semantic(stopped)
