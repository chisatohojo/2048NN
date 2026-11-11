from pathlib import Path

import numpy as np
import pytest

from learning_2048.env import Game2048Env
from learning_2048.rules import move
from learning_2048_phase3e.inference import InferencePolicy
from learning_2048_phase4.protocol import load
from learning_2048_phase6.env import GoalEnv
from learning_2048_phase6.kernel import action_values, addresses, candidates
from learning_2048_phase6.model import load_checkpoint, rollout, save_checkpoint


@pytest.fixture(scope="module")
def weights():
    return load("B", 0).weights.copy()


def test_generic_high_tile_moves_match_game_rules():
    rng = np.random.default_rng(9900601)
    for _ in range(100):
        ranks = rng.integers(0, 15, size=16, dtype=np.int8)
        board = tuple(0 if r == 0 else 1 << int(r) for r in ranks)
        boards, scores, legal = candidates(ranks)
        for action in range(4):
            expected, gain, moved = move(board, action)
            actual = tuple(0 if r == 0 else 1 << int(r) for r in boards[action])
            assert (actual, int(scores[action]), bool(legal[action])) == (expected, gain, moved)


def test_2048_mode_matches_frozen_inference(weights):
    policy = InferencePolicy.from_model(load("B", 0), inference_bonus=4096)
    before = weights.copy()
    for seed in range(7_200_000_000_000, 7_200_000_000_005):
        old = policy.episode(seed)
        new = rollout(weights, seed, goal=2048, max_steps=2000)
        assert new["actions"] == old["actions"]
        assert new["score"] == old["score"]
        assert new["max_tile"] == old["max_tile"]
        assert new["goal_reached"] == old["won"]
    assert np.array_equal(weights, before)


def test_readonly_inference_never_changes_source(weights):
    protected = weights.copy()
    protected.flags.writeable = False
    before = protected.tobytes()
    result = rollout(protected, 9_410_000_000_000, goal=None, max_steps=4000)
    assert result["steps"] > 0
    assert not protected.flags.writeable and protected.tobytes() == before


def test_goal_env_preserves_2048_and_continues():
    board = (1024, 1024) + (0,) * 14
    for target in (2048, 4096, 8192, None):
        env = GoalEnv(goal=target)
        env.reset(seed=100)
        env.unwrapped._board = board
        obs, reward, terminated, truncated, info = env.step(3)
        assert reward == 2048 and info["reached_2048"] and info["won"]
        assert terminated is (target == 2048) and not truncated
        assert max(obs) == 2048
        if target != 2048:
            env.unwrapped._board = (2048, 2048) + (0,) * 14
            obs, reward, terminated, truncated, info = env.step(3)
            assert reward == 4096 and max(obs) == 4096 and info["reached_2048"]
            assert terminated is (target == 4096) and not truncated
            if target in (8192, None):
                env.unwrapped._board = (4096, 4096) + (0,) * 14
                obs, reward, terminated, truncated, info = env.step(3)
                assert reward == 8192 and max(obs) == 8192 and info["reached_2048"]
                assert terminated is (target == 8192) and not truncated


def test_limit_and_original_2048_parity():
    env = GoalEnv(goal=None, max_steps=1)
    original = Game2048Env(terminate_on_win=False)
    board, _ = env.reset(seed=62)
    other, _ = original.reset(seed=62)
    assert np.array_equal(board, other)
    for action in range(4):
        if move(tuple(board), action)[2]:
            break
    b, r, term, trunc, info = env.step(action)
    expected, score, _, _, _ = original.step(action)
    assert np.array_equal(b, expected) and score == r and not term and trunc
    assert info["reason"] == "limit"


def test_feature_alias_and_bonuses(weights):
    a = np.zeros(16, np.int8)
    b = a.copy()
    a[0] = 11
    b[0] = 13
    assert np.array_equal(addresses(a), addresses(b))
    board = np.zeros(16, np.int8)
    board[0] = board[1] = 11
    boards, gains, legal = candidates(board)
    q0 = action_values(weights, board, boards, gains, legal, 13, True, False, 0)
    q1 = action_values(weights, board, boards, gains, legal, 13, True, False, 8192)
    wins = [i for i in range(4) if legal[i] and max(boards[i]) >= 12]
    assert wins and all(q1[i] - q0[i] == 8192 for i in wins)
    qpaid = action_values(weights, board, boards, gains, legal, 13, True, True, 8192)
    assert all(qpaid[i] == q0[i] for i in wins)


def test_training_checkpoint_resume_bit_exact(tmp_path, weights):
    a = weights.copy()
    b = weights.copy()
    seeds = (6_200_000_000_000, 6_200_000_000_001)
    for seed in seeds:
        rollout(a, seed, goal=4096, max_steps=4000, bonus4096=8192, learning=True)
    rollout(b, seeds[0], goal=4096, max_steps=4000, bonus4096=8192, learning=True)
    path = tmp_path / "checkpoint.npz"
    save_checkpoint(path, b, {"games": 1, "next_seed": seeds[1]})
    restored, meta = load_checkpoint(path)
    assert meta["next_seed"] == seeds[1]
    rollout(restored, meta["next_seed"], goal=4096, max_steps=4000, bonus4096=8192, learning=True)
    assert np.array_equal(a, restored)
    with pytest.raises(FileExistsError):
        save_checkpoint(path, b, {"games": 1})


def test_continuation_arena_matches_research_rollout(tmp_path):
    from learning_2048_arena.arena import Game, Models, unpack_frame

    models = Models()
    seed = 8_410_000_000_005
    game = Game(0, "B", seed, models.items["B"], goal=8192, max_steps=4000)
    ref = rollout(models.items["B"]["policy"].weights, seed, goal=8192, max_steps=4000)
    while game.status == "playing":
        game.step()
    assert [unpack_frame(f)["action"] for f in game.frames[1:]] == ref["actions"]
    assert game.env.score == ref["score"]
    assert max(game.board) == ref["max_tile"]
    assert (game.status == "won") == ref["goal_reached"]
    assert models.verify()


def test_arena_high_goal_and_4096_highlight(tmp_path):
    from learning_2048_arena.arena import Arena, Models, pack_frame, unpack_frame

    arena = Arena(Models(), tmp_path, count=1)
    arena.record = False
    arena.restart("challenge", "B", goal=8192, max_steps=4000)
    game = arena.games[0]
    game.env._board = (2048, 2048) + (0,) * 14
    game.env.won = True
    game.board = game.env._board
    game.frames = [pack_frame(game.board, 0, -1)]
    game.next = {"action": 3, "direction": "左"}
    arena.step()
    assert max(game.board) == 4096 and game.status == "playing"
    assert arena.total_4096 == 1 and arena.highlight_queue[0]["event"] == "4096到達"
    arena.take_highlight()
    assert max(arena.public_highlight()["frames"][-1]["board"]) == 4096
    assert unpack_frame(game.frames[-1])["board"] == list(game.board)
    arena.restart("challenge", "B", goal=4096, max_steps=4000)
    game = arena.games[0]
    game.env._board = (2048, 2048) + (0,) * 14
    game.env.won = True
    game.board = game.env._board
    game.next = {"action": 3, "direction": "左"}
    arena.step()
    assert game.status == "won" and arena.highlight_queue[0]["event"] == "4096達成"


def test_research_model_available_and_readonly():
    from learning_2048_arena.arena import Models

    models = Models()
    if "R" not in models.items:
        pytest.skip("Optional local research checkpoint is absent")
    assert not models.items["R"]["policy"].weights.flags.writeable
    assert models.verify()


def test_high_goal_ui_control_and_research_selection(tmp_path, monkeypatch):
    from playwright.sync_api import sync_playwright

    from learning_2048_arena.arena import Arena, Models
    from learning_2048_arena.server import ArenaServer

    monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(Path(".tools/playwright").resolve()))
    models = Models()
    arena = Arena(models, tmp_path, count=1)
    with ArenaServer(arena) as server, sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        try:
            page = browser.new_page(viewport={"width": 1920, "height": 1080})
            errors = []
            page.on("pageerror", lambda exc: errors.append(str(exc)))
            page.goto(server.url, wait_until="domcontentloaded")
            page.wait_for_selector(".board-card")
            page.locator("#goal").select_option("4096")
            page.locator("#max-steps").select_option("4000")
            if "R" in models.items:
                page.locator("#family").select_option("R")
            page.locator("#restart").click()
            page.wait_for_function("document.querySelector('#goal-label').textContent === '4096'")
            assert arena.goal == 4096 and arena.max_steps == 4000
            if "R" in models.items:
                assert arena.family == "R"
            page.locator("#step").click()
            page.wait_for_function("document.querySelector('#rounds').textContent === '1'")
            assert not errors and models.verify()
        finally:
            browser.close()


def test_browser_displays_4096_highlight(tmp_path, monkeypatch):
    from playwright.sync_api import sync_playwright

    from learning_2048_arena.arena import Arena, Models
    from learning_2048_arena.server import ArenaServer

    monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(Path(".tools/playwright").resolve()))
    arena = Arena(Models(), tmp_path, count=1)
    arena.record = False
    arena.restart("challenge", "B", goal=4096, max_steps=4000)
    game = arena.games[0]
    game.env._board = (2048, 2048) + (0,) * 14
    game.env.won = True
    game.board = game.env._board
    game.next = {"action": 3, "direction": "左"}
    with ArenaServer(arena) as server, sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        try:
            page = browser.new_page()
            errors = []
            page.on("pageerror", lambda exc: errors.append(str(exc)))
            page.goto(server.url, wait_until="domcontentloaded")
            page.wait_for_selector(".board-card")
            with arena.lock:
                arena.step()
                assert arena.highlight_queue[0]["event"] == "4096達成"
            page.wait_for_function(
                "document.querySelector('#focus-kicker').textContent.includes('4096達成')"
            )
            assert not errors
        finally:
            browser.close()


def test_4096_highlight_priority_after_skipping_near_loss(tmp_path, monkeypatch):
    from playwright.sync_api import sync_playwright

    from learning_2048_arena.arena import Arena, Models
    from learning_2048_arena.server import ArenaServer

    monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(Path(".tools/playwright").resolve()))
    arena = Arena(Models(), tmp_path, count=1)
    arena.record = False
    arena.restart("challenge", "B", goal=4096, max_steps=4000)
    game = arena.games[0]
    game.board = (1024,) + (0,) * 15
    game.status = "over"
    arena.enqueue_highlight(game)
    arena.take_highlight()
    game.status = "won"
    arena.enqueue_highlight(game)
    with ArenaServer(arena) as server, sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        try:
            page = browser.new_page()
            page.goto(server.url, wait_until="domcontentloaded")
            page.wait_for_function(
                "document.querySelector('#focus-kicker').textContent.includes('1024到達後')"
            )
            page.locator("#highlight-skip").click()
            page.wait_for_function(
                "document.querySelector('#focus-kicker').textContent.includes('4096達成')"
            )
        finally:
            browser.close()


def test_missing_research_checkpoint_keeps_legacy_models_available(monkeypatch):
    from learning_2048_arena.arena import Models

    original_exists = Path.exists

    def exists(path):
        if path.as_posix().endswith("phase6-main/model-0/C/checkpoint-002000.npz"):
            return False
        return original_exists(path)

    monkeypatch.setattr(Path, "exists", exists)
    models = Models()
    assert set(models.items) == {"A", "B", "C"}
    assert models.verify()


def test_invalid_goal_configuration_is_rejected(tmp_path):
    from learning_2048_arena.arena import Arena, Models

    arena = Arena(Models(), tmp_path, count=1)
    old_seed = arena.games[0].seed
    with pytest.raises(ValueError):
        arena.restart("challenge", "B", goal=3000, max_steps=4000)
    with pytest.raises(ValueError):
        arena.restart("challenge", "B", goal=8192, max_steps=4001)
    assert arena.goal == 2048 and arena.games[0].seed == old_seed


def test_resume_budget_counts_unfinished_episode_reservation(tmp_path):
    import json

    from scripts.experiment_phase6 import existing_usage

    journal = tmp_path / "journal.jsonl"
    reservations = tmp_path / "reservations.jsonl"
    journal.write_text(
        json.dumps({"session": "s", "steps": 100, "wall_seconds": 2, "attempt_id": "completed"})
        + "\n",
        encoding="utf-8",
    )
    records = [
        {"session": "s", "attempt_id": "completed", "max_steps": 4000, "wall_seconds": 1},
        {"session": "s", "attempt_id": "unfinished", "max_steps": 4000, "wall_seconds": 3},
    ]
    reservations.write_text("".join(json.dumps(x) + "\n" for x in records), encoding="utf-8")
    assert existing_usage(journal, reservations) == (2, 4100, 3)


def test_hard_resource_limits_cannot_be_relaxed():
    import json

    from scripts.experiment_phase6 import validate_plan

    plan = json.loads(Path("configs/phase6-plan.json").read_text(encoding="utf-8-sig"))
    validate_plan(plan)
    for key, value in (
        ("maximum_training_games_including_retries", 250001),
        ("maximum_training_steps_including_retries", 100000001),
        ("maximum_session_wall_seconds", 10801),
        ("maximum_rss_bytes", 1073741825),
        ("maximum_artifact_bytes", 5368709121),
        ("cpu_threads", 3),
    ):
        altered = {**plan, key: value}
        with pytest.raises(ValueError):
            validate_plan(altered)
