from pathlib import Path

import numpy as np
import pytest

from learning_2048_phase6 import kernel as v1
from learning_2048_phase6.model import load_checkpoint as load_v1
from learning_2048_phase6.model import rollout as rollout_v1
from learning_2048_phase61 import kernel as v2
from learning_2048_phase61.model import load_checkpoint, migrate, rollout, save_checkpoint


@pytest.fixture(scope="module")
def source():
    path = Path("runs/phase6-main/model-0/B/checkpoint-002000.npz")
    if not path.exists():
        pytest.skip("Phase 6 source checkpoint not present")
    return load_v1(path)[0]


def test_old_saturates_and_v2_distinguishes_high_tiles(source):
    boards = [np.array([rank] + [0] * 15, dtype=np.int8) for rank in (10, 11, 12, 13, 14)]
    old = [v1.addresses(b)[0] for b in boards]
    new = [v2.addresses(b)[0] for b in boards]
    assert len(set(old)) == 2 and len(set(new)) == 5
    weights = migrate(source)
    assert weights.nbytes == 17 * 16**4 * 4
    assert source.nbytes == 17 * 12**4 * 4


def test_migration_exact_values_and_action_choices(source):
    weights = migrate(source)
    rng = np.random.default_rng(11_800_000_000_000)
    for _ in range(2000):
        board = rng.integers(0, 16, size=16, dtype=np.int8)
        assert v1.value(source, board) == v2.value(weights, board)
        boards, gains, legal = v1.candidates(board)
        old = v1.action_values(source, board, boards, gains, legal, 0, False, False, 0)
        new = v2.action_values(weights, board, boards, gains, legal, 0, False, False, 0)
        assert np.array_equal(old, new)


def test_migrated_full_episodes_identical(source):
    weights = migrate(source)
    for goal in (2048, 8192, None):
        for seed in range(10_800_000_000_000, 10_800_000_000_005):
            old = rollout_v1(source, seed, goal=goal, max_steps=4000)
            new = rollout(weights, seed, goal=goal, max_steps=4000)
            assert old == new


def test_versioned_checkpoint_round_trip_and_resume(tmp_path, source):
    weights = migrate(source)
    uninterrupted = weights.copy()
    first_seed = 10_900_000_000_000
    rollout(uninterrupted, first_seed, goal=8192, learning=True)
    rollout(uninterrupted, first_seed + 1, goal=8192, learning=True)
    rollout(weights, first_seed, goal=8192, learning=True)
    path = tmp_path / "model.npz"
    save_checkpoint(path, weights, {"source": "test", "games": 1, "next_seed": first_seed + 1})
    restored, info = load_checkpoint(path)
    assert info["schema"] == "phase61-feature-v2" and np.array_equal(restored, weights)
    assert info["next_seed"] == first_seed + 1
    with pytest.raises(ValueError):
        load_v1(path)
    rollout(restored, info["next_seed"], goal=8192, learning=True)
    assert np.array_equal(restored, uninterrupted)
    with pytest.raises(ValueError):
        load_checkpoint(Path("runs/phase6-main/model-0/B/checkpoint-002000.npz"))
    with pytest.raises(FileExistsError):
        save_checkpoint(path, weights, {"source": "test"})


def test_new_high_tile_features_can_learn_independently(source):
    weights = migrate(source)
    board4096 = np.zeros(16, dtype=np.int8)
    board8192 = board4096.copy()
    board4096[0] = 12
    board8192[0] = 13
    old_difference = v2.value(weights, board4096) - v2.value(weights, board8192)
    assert old_difference == 0
    address4096 = v2.addresses(board4096)[0]
    address8192 = v2.addresses(board8192)[0]
    assert address4096 != address8192
    weights[0, address4096] += 100
    assert v2.value(weights, board4096) - v2.value(weights, board8192) == pytest.approx(
        100, abs=0.001
    )


def test_v2_policy_matches_full_game_and_model_versions(tmp_path):
    from learning_2048_arena.arena import Game, Models, unpack_frame

    models = Models(enable_phase61=True)
    if "V" not in models.items:
        pytest.skip("Phase 6.1 V2 checkpoint is not present")
    assert models.items["P"]["representation"] == "v1"
    assert models.items["V"]["representation"] == "v2"
    assert models.items["P"]["file"] == Path("runs/phase61-main/model-0/A/checkpoint-003000.npz")
    assert not models.items["V"]["policy"].weights.flags.writeable
    for goal in (2048, 8192):
        seed = 10_950_000_000_100 + goal
        game = Game(0, "V", seed, models.items["V"], goal=goal, max_steps=4000)
        reference = rollout(models.items["V"]["policy"].weights, seed, goal=goal)
        while game.status == "playing":
            game.step()
        assert [unpack_frame(f)["action"] for f in game.frames[1:]] == reference["actions"]
        assert game.env.score == reference["score"]
        assert (game.status == "won") == reference["goal_reached"]
    assert models.verify()


@pytest.mark.parametrize(("goal", "prior"), [(8192, 4096), (16384, 8192)])
def test_high_tile_goal_replay_and_ui(tmp_path, monkeypatch, goal, prior):
    from playwright.sync_api import sync_playwright

    from learning_2048_arena.arena import Arena, Models, pack_frame
    from learning_2048_arena.server import ArenaServer

    monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(Path(".tools/playwright").resolve()))
    models = Models(enable_phase61=True)
    if "V" not in models.items:
        pytest.skip("Phase 6.1 V2 checkpoint is not present")
    arena = Arena(models, tmp_path, count=1)
    arena.record = True
    arena.restart("challenge", "V", goal=goal, max_steps=4000)
    game = arena.games[0]
    game.env._board = (prior, prior) + (0,) * 14
    game.env.won = True
    game.board = game.env._board
    game.frames = [pack_frame(game.board, 0, -1)]
    game.next = {"action": 3, "direction": "左"}
    with ArenaServer(arena) as server, sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        try:
            page = browser.new_page(viewport={"width": 1920, "height": 1080})
            errors = []
            page.on("pageerror", lambda exc: errors.append(str(exc)))
            page.goto(server.url, wait_until="domcontentloaded")
            page.wait_for_selector(".board-card")
            assert page.locator("#goal").input_value() == str(goal)
            assert page.locator("#family").input_value() == "V"
            assert "V2" in page.locator("#model-id").inner_text()
            page.locator("#highlight-speed").select_option("2")
            with arena.lock:
                arena.step()
                assert game.status == "won" and getattr(arena, f"total_{goal}") == 1
                assert arena.highlight_queue[0]["event"] == f"{goal}達成"
            page.wait_for_function(
                "goal => document.querySelector('#focus-kicker')"
                ".textContent.includes(String(goal))",
                arg=goal,
            )
            page.wait_for_function(
                "goal => document.querySelector('#focus-max')"
                ".textContent.replaceAll(',', '') === String(goal)",
                arg=goal,
            )
            assert page.locator(f".focus-cell.tile-{goal}").count() == 1
            assert "V2" in page.locator("#model-id").inner_text()
            page.locator("#history-open").click()
            page.locator(".history-item button").first.click()
            page.wait_for_function(
                "document.querySelector('#focus-title').textContent === 'REPLAY'"
            )
            page.locator("#replay-range").fill("1")
            assert page.locator(f".focus-cell.tile-{goal}").count() == 1
            assert "V2" in page.locator("#model-id").inner_text()
            assert not errors and models.verify()
        finally:
            browser.close()


def test_phase61_hard_limits_reject_unsafe_plans():
    import json

    from scripts.experiment_phase61 import validate_plan

    plan = json.loads(Path("configs/phase61-plan.json").read_text(encoding="utf-8-sig"))
    validate_plan(plan)
    for key, value in (
        ("max_training_games", 100001),
        ("max_wall_seconds", 7201),
        ("max_rss_bytes", 1073741825),
        ("max_output_bytes", 2147483649),
        ("games_per_condition", 10001),
        ("cpu_threads", 3),
    ):
        with pytest.raises(ValueError):
            validate_plan({**plan, key: value})


def test_absent_v2_checkpoint_preserves_previous_models(monkeypatch):
    from learning_2048_arena.arena import Models

    original_exists = Path.exists

    def exists(path):
        if path.as_posix().endswith("phase61-main/model-0/B/checkpoint-003000.npz"):
            return False
        return original_exists(path)

    monkeypatch.setattr(Path, "exists", exists)
    models = Models(enable_phase61=True)
    assert "V" not in models.items and {"A", "B", "C"}.issubset(models.items)
    assert models.verify()
