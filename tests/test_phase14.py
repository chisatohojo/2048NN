import json
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from learning_2048.env import Game2048Env
from learning_2048.rules import merge_line, move, moves_available
from learning_2048_phase14 import kernel
from learning_2048_phase14.mechanics import (
    PATTERNS,
    RADIX,
    AfterstateEnv,
    afterstate,
    line_tables,
    ranks,
    spawn_afterstate,
    tiles,
)
from learning_2048_phase14.model import Config, NTuple


def test_all_supported_line_table_entries_match_existing_rules():
    packed, rewards = line_tables()
    for line in product(range(RADIX), repeat=4):
        literal = tuple(0 if v == 0 else 2**v for v in line)
        expected, score = merge_line(literal)
        key = sum(v << (4 * j) for j, v in enumerate(line))
        actual = tuple(
            0 if (v := (int(packed[key]) >> (4 * j)) & 15) == 0 else 2**v for j in range(4)
        )
        assert actual == expected and rewards[key] == score


def test_all_directions_and_legal_terminal_detection_match_original():
    rng = np.random.default_rng(71300)
    for _ in range(1000):
        board = rng.integers(0, 11, 16, dtype=np.int8)
        literal = tiles(board)
        boards, scores, legal = kernel.candidates(board, *line_tables())
        for a in range(4):
            expected, score, moved = move(literal, a)
            assert tiles(boards[a]) == expected
            assert scores[a] == score and legal[a] == moved
        assert legal.any() == moves_available(literal)


def test_spawn_matches_original_rng_draw_order_and_empty_cell_order():
    rng = np.random.default_rng(71301)
    for _ in range(300):
        board = rng.integers(0, 5, 16, dtype=np.int8)
        seed = int(rng.integers(0, 2**32))
        reference_rng = np.random.default_rng(seed)
        expected = spawn_afterstate(tiles(board), reference_rng)
        chance_rng = np.random.default_rng(seed)
        uniforms = chance_rng.random(2)
        actual = tiles(kernel.spawn(board, *uniforms))
        assert actual == expected
        if (board == 0).any():
            assert reference_rng.bit_generator.state == chance_rng.bit_generator.state


def test_afterstate_preview_does_not_spawn_or_consume_rng_and_commit_matches_env():
    env, reference = AfterstateEnv(), Game2048Env()
    env.reset(seed=71302)
    reference.reset(seed=71302)
    for _ in range(100):
        legal = [a for a in range(4) if move(env._board, a)[2]]
        state = json.dumps(env.np_random.bit_generator.state)
        after = env.preview(legal[0])
        assert after.board == move(env._board, legal[0])[0]
        assert after.reward == move(env._board, legal[0])[1]
        assert json.dumps(env.np_random.bit_generator.state) == state
        actual = env.apply_afterstate(after)
        expected = reference.step(legal[0])
        np.testing.assert_array_equal(actual[0], expected[0])
        assert actual[1:] == expected[1:]
        if actual[2]:
            break
    with pytest.raises(ValueError, match="Stale"):
        env.apply_afterstate(after)


@pytest.mark.parametrize("seed", [71310, 71311, 71312, 71313, 71314])
def test_full_fast_trajectory_matches_original_environment(seed):
    model = NTuple()
    record = model.episode(seed)
    env = Game2048Env()
    env.reset(seed=seed)
    for i, action in enumerate(record["actions"]):
        _, _, terminated, truncated, info = env.step(action)
        assert not truncated and info["moved"]
        assert terminated == (record["terminated"] and i == record["length"] - 1)
    assert info["score"] == record["score"]
    assert info["max_tile"] == record["max_tile"]
    assert info["won"] == record["won"]


def test_log_ranks_patterns_and_table_addressing_are_lossless():
    board = (0, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 0, 0, 2, 4)
    assert tiles(ranks(board)) == board
    indices = kernel.addresses(ranks(board))
    for p, pattern in enumerate(PATTERNS):
        assert indices[p] == sum(int(ranks(board)[i]) * RADIX**j for j, i in enumerate(pattern))
    assert len({tuple(p) for p in PATTERNS}) == 17
    with pytest.raises(ValueError):
        ranks((4096,) + (0,) * 15)


@pytest.mark.parametrize("action", [-1, 4, 1.5, True, "up"])
def test_afterstate_rejects_invalid_action(action):
    with pytest.raises(ValueError):
        afterstate((2,) + (0,) * 15, action)


def test_invalid_move_and_malformed_board_rejected():
    with pytest.raises(ValueError, match="legal"):
        afterstate((2,) + (0,) * 15, 0)
    with pytest.raises(ValueError):
        ranks((3,) + (0,) * 15)
    with pytest.raises(ValueError):
        ranks((2,) * 15)


def test_td_targets_exclude_current_reward_and_distinguish_time_limit():
    assert kernel.td_target(np.array([-np.inf] * 4), True) == 0
    q = np.array([24.0, 8.0, -np.inf, 12.0])
    assert kernel.td_target(q, False, True) == 24
    assert kernel.td_target(q, False, False) == 24
    model = NTuple()
    board = ranks((2,) + (0,) * 15)
    delta = kernel.update(model.weights, board, 170.0, 0.1)
    assert delta == 170 and kernel.value(model.weights, board) == pytest.approx(17)
    with pytest.raises(FloatingPointError):
        kernel.update(model.weights, board, np.nan, 0.1)


def test_zero_network_and_uniform_ties_have_no_fixed_direction_priority():
    model = NTuple()
    assert not model.weights.any()
    board = (0, 0, 0, 0, 0, 2, 0, 0) + (0,) * 8
    q = model.action_values(board)
    assert q.tolist() == [0.0, 0.0, 0.0, 0.0]
    legal = np.ones(4, dtype=bool)
    assert [kernel.choose(q, legal, u) for u in [0.0, 0.25, 0.5, 0.75]] == [0, 1, 2, 3]
    a, b = model.episode(71320), NTuple().episode(71320)
    assert a == b and not model.weights.any()


def test_learning_changes_weights_and_resume_is_bit_exact(tmp_path):
    model = NTuple(Config(seed=1_800_000_000, max_steps=40))
    for _ in range(3):
        model.episode(model.config.seed + model.games, learning=True)
    path = tmp_path / "model.npz"
    model.save(path)
    clone = NTuple.load(path)
    np.testing.assert_array_equal(model.weights, clone.weights)
    assert model.episode(71321) == clone.episode(71321)
    for _ in range(4):
        assert model.episode(model.config.seed + model.games, learning=True) == clone.episode(
            clone.config.seed + clone.games, learning=True
        )
    np.testing.assert_array_equal(model.weights, clone.weights)
    assert model.games == clone.games == 7
    assert model.steps == model.updates == clone.steps and model.weights.any()
    with pytest.raises(FileExistsError):
        clone.save(path)


def test_checkpoint_corruption_and_old_model_incompatibility(tmp_path):
    path = tmp_path / "bad.npz"
    model = NTuple()
    model.save(path)
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata"]))
    metadata["patterns"][0][0] = 7
    other = tmp_path / "other.npz"
    np.savez(other, weights=model.weights, metadata=json.dumps(metadata))
    with pytest.raises(ValueError, match="Incompatible"):
        NTuple.load(other)
    with pytest.raises(ValueError):
        Config(seed=61000)
    with pytest.raises(ValueError):
        Config(symmetry=True)


def test_learning_seed_separation_and_external_time_limit():
    model = NTuple(Config(max_steps=1))
    with pytest.raises(ValueError, match="next reserved"):
        model.episode(71000, learning=True)
    result = model.episode(71000)
    assert result["truncated"] and not result["terminated"]
    assert model.games == model.updates == 0


def test_winning_afterstate_has_no_future_value_and_spawn_still_occurs():
    board = (1024, 1024) + (0,) * 14
    model = NTuple()
    model.weights.fill(100)
    q = model.action_values(board)
    assert q[1] == q[3] == 2048
    env = AfterstateEnv()
    env.reset(seed=71330)
    env._board = board
    preview = env.preview(3)
    assert preview.reward == 2048 and sum(v != 0 for v in preview.board) == 1
    observation, reward, terminated, truncated, info = env.apply_afterstate(preview)
    assert reward == 2048 and terminated and not truncated and info["won"]
    assert np.count_nonzero(observation) == 2


def test_td_rollout_matches_independent_python_updates_using_original_environment():
    model = NTuple(Config(seed=1800000000, max_steps=30))
    actual = model.episode(1800000000, learning=True)
    weights = np.zeros_like(model.weights)
    env = Game2048Env()
    obs, _ = env.reset(seed=1800000000)
    policy = np.random.default_rng(1800000000 + 2**40).random(30)

    def val(board):
        encoded = [0 if v == 0 else int(v).bit_length() - 1 for v in board]
        return sum(
            float(weights[p, sum(encoded[i] * RADIX**j for j, i in enumerate(pattern))])
            for p, pattern in enumerate(PATTERNS)
        )

    for step, action in enumerate(actual["actions"]):
        choices = [move(tuple(obs), a) for a in range(4)]
        qs = [reward + val(b) if changed else -np.inf for b, reward, changed in choices]
        ties = [a for a, q in enumerate(qs) if q == max(qs)]
        assert action == ties[int(policy[step] * len(ties))]
        after = choices[action][0]
        obs, _, ended, _, _ = env.step(action)
        next_values = [
            reward + val(b)
            for a in range(4)
            for b, reward, changed in [move(tuple(obs), a)]
            if changed
        ]
        target = 0 if ended else max(next_values)
        delta = target - val(after)
        encoded = [0 if v == 0 else int(v).bit_length() - 1 for v in after]
        for p, pattern in enumerate(PATTERNS):
            idx = sum(encoded[i] * RADIX**j for j, i in enumerate(pattern))
            weights[p, idx] = float(weights[p, idx]) + 0.1 * delta / len(PATTERNS)
    np.testing.assert_array_equal(model.weights, weights)


@pytest.mark.parametrize(
    "field,value",
    [
        ("validation_seeds", [61000, 61049]),
        ("reserved_final_seeds", [62000, 62099]),
        ("training_seeds", [1300000000] * 5),
        ("symmetry", True),
        ("memory_mib", 1024),
        ("segment_seconds", 9999),
    ],
)
def test_study_protocol_preserves_domains_and_bounded_resources(field, value):
    from learning_2048_phase14.protocol import validate_plan

    plan = json.loads(Path("configs/phase14-plan.json").read_text())
    plan[field] = value
    with pytest.raises(ValueError):
        validate_plan(plan)


def test_snapshot_evaluation_is_readonly_and_verifies_integrity(tmp_path):
    from learning_2048_phase14.experiment import load_verified, snapshot

    model = NTuple(Config(max_steps=5))
    before = model.weights.copy()
    snapshot(model, tmp_path, [71331, 71332])
    np.testing.assert_array_equal(model.weights, before)
    path = tmp_path / "game-000000.npz"
    restored = load_verified(path)
    assert restored.episode(71331) == model.episode(71331)
    path.write_bytes(path.read_bytes() + b"corrupted")
    with pytest.raises(ValueError, match="checksum"):
        load_verified(path)


def test_analysis_pipeline_preserves_paired_units_and_creates_plots(tmp_path):
    import subprocess
    import sys

    from learning_2048_phase14.protocol import provenance, sha, write_json

    plan = json.loads(Path("configs/phase14-plan.json").read_text())
    root, output = tmp_path / "synthetic", tmp_path / "artifacts"
    root.mkdir()
    write_json(
        root / "preregistered.json",
        {"plan": plan, "plan_sha256": sha("configs/phase14-plan.json"), "runtime": provenance()},
    )
    write_json(root / "legacy-inventory.json", {})
    write_json(root / "smoke-gate.json", {"passed": True})
    references = root / "references"
    references.mkdir()
    initial = [
        {
            "seed": s,
            "score": 1000 + i * 4,
            "max_tile": 128,
            "length": 100,
            "truncated": False,
            "won": False,
        }
        for i, s in enumerate(range(71000, 71050))
    ]
    for name in ("legal-random", "zero-network"):
        write_json(references / f"{name}.json", initial)
    for i in range(5):
        write_json(
            references / f"dqn-{i}.json",
            {
                "model": f"test-{i}",
                "sha256": "synthetic",
                "result": {"episodes": initial, "summary": {"mean_score": 1098}},
            },
        )
    for i, seed in enumerate(plan["training_seeds"]):
        folder = root / f"seed-{seed}"
        folder.mkdir()
        for game in plan["checkpoints"]:
            model = folder / f"game-{game:06d}.npz"
            model.write_bytes(b"synthetic-checksum-fixture")
            episodes = [
                {**e, "score": e["score"] + (0 if game == 0 else game + i * 10)} for e in initial
            ]
            write_json(
                folder / f"checkpoint-{game:06d}.json",
                {
                    "model_sha256": sha(model),
                    "steps": game * 100,
                    "updates": game * 100,
                    "model_bytes": 32,
                    "raw_weight_bytes": 1410048,
                    "episodes": episodes,
                },
            )
        write_json(
            folder / "segment-000000-050000.json",
            {
                "games": 50000,
                "steps": 5000000,
                "updates": 5000000,
                "training_seconds": 10,
                "wall_seconds": 11,
                "peak_rss_bytes": 100000000,
            },
        )
    subprocess.run(
        [
            sys.executable,
            "scripts/analyze_phase14.py",
            "--root",
            str(root),
            "--output",
            str(output),
        ],
        check=True,
        capture_output=True,
        timeout=60,
    )
    result = json.loads((output / "study-summary.json").read_text())
    assert result["positive_learning_supported_by_seed_t95"]
    assert result["positive_learning_seed_count"] == 5
    assert not result["reserved_final_used"]
    assert result["curve"]["0"]["score_gain"]["mean_difference"] == 0
    assert (output / "learning-curves.png").read_bytes().startswith(b"\x89PNG")
