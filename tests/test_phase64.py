import numpy as np
import pytest

from learning_2048_phase6.kernel import candidates
from learning_2048_phase14.kernel import choose
from learning_2048_phase61.kernel import action_values
from learning_2048_phase61.model import rollout
from learning_2048_phase64.expectimax import _chance_one, action_values_depth, decide, play


@pytest.fixture(scope="module")
def weights():
    return np.random.default_rng(42).normal(0, 1, (17, 16**4)).astype(np.float32)


def test_one_step_identical_to_original(weights):
    rng = np.random.default_rng(64)
    for _ in range(200):
        board = rng.integers(0, 8, size=16, dtype=np.int8)
        boards, gains, legal = candidates(board)
        if not legal.any():
            continue
        expected = action_values(weights, board, boards, gains, legal, 0, False, False, 0)
        tie = float(rng.random())
        action, actual, _ = decide(weights, board, depth=1, tie=tie)
        assert np.array_equal(expected, actual)
        assert action == choose(expected, legal, tie)


def test_chance_probabilities_match_explicit_sum(weights):
    after = np.array([1, 1, 2, 3, 4, 0, 0, 5, 1, 2, 3, 4, 5, 6, 7, 0], dtype=np.int8)
    expected = 0.0
    for pos in np.flatnonzero(after == 0):
        for rank, prob in ((1, 0.9), (2, 0.1)):
            board = after.copy()
            board[pos] = rank
            boards, gains, legal = candidates(board)
            q = action_values(weights, board, boards, gains, legal, 0, False, False, 0)
            expected += prob / 3 * max(q)
    actual, nodes = _chance_one(weights, after, 0, False)
    assert nodes == 6
    assert actual == pytest.approx(expected)


def test_terminal_bonus_paid_once_and_no_mutation(weights):
    board = np.array([10, 10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int8)
    before = board.copy()
    w = weights.copy()
    boards, _, legal = candidates(board)
    for depth in (1, 2, 3):
        _, q, _ = decide(w, board, depth=depth, goal=2048, paid2048=False)
        for action in range(4):
            if legal[action] and max(boards[action]) >= 11:
                assert q[action] == 2048 + 4096
    assert np.array_equal(board, before) and np.array_equal(weights, w)
    done = np.array([1, 2, 1, 2, 2, 1, 2, 1, 1, 2, 1, 2, 2, 1, 2, 1], dtype=np.int8)
    assert decide(w, done, depth=2)[0] is None


def test_depth_two_counts_and_flags(weights):
    board = np.array([10, 10, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int8)
    q0, legal, nodes = action_values_depth(weights, board, 0, False, 2)
    q1, _, _ = action_values_depth(weights, board, 0, True, 2)
    assert nodes > 1 and np.isfinite(q0[legal]).all()
    assert np.max(q0[legal] - q1[legal]) <= 4096.00001
    assert np.max(q0[legal] - q1[legal]) > 0


@pytest.mark.parametrize("goal", [None, 2048])
def test_one_step_full_game_matches_existing_policy(weights, goal):
    seed = 50_500_000_000_000
    cap = 800
    chance = np.random.default_rng(seed).random((cap + 2, 2))
    ties = np.random.default_rng(seed + 2**40).random(cap)
    actual = play(weights, chance, ties, 0 if goal is None else 11, 1)
    expected = rollout(weights, seed, goal=goal, max_steps=cap)
    assert actual[10].tolist() == expected["actions"]
    assert actual[0] == expected["score"] and actual[2] == expected["steps"]
    assert actual[3:6] == (expected["goal_reached"], expected["game_over"], expected["truncated"])


def test_spectator_search_matches_expectimax_and_keeps_weights():
    from pathlib import Path

    from learning_2048_phase61.model import load_checkpoint
    from learning_2048_phase64.spectate import decision

    path = Path("runs/phase63-main/model-0/A/checkpoint-1000000.npz")
    if not path.exists():
        pytest.skip("Research model unavailable")
    weights, _ = load_checkpoint(path)
    before = weights.copy()
    board = (2, 2, 4, 0, 0, 4, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    result = decision(weights, board, 0.25, 2048, False)
    ranks_board = np.array([0 if x == 0 else x.bit_length() - 1 for x in board], np.int8)
    action, q, _ = decide(weights, ranks_board, depth=2, goal=2048, tie=0.25)
    assert action == result["action"] and result["depth"] == 2
    for i, item in enumerate(result["choices"]):
        if item["legal"]:
            assert item["total"] == q[i]
    assert np.array_equal(weights, before)


def test_99_spectator_background_search_manual_step_and_shutdown(tmp_path):
    import time

    from learning_2048_arena.arena import Arena, Models
    from learning_2048_arena.server import ArenaServer

    models = Models(enable_phase61=True)
    if "V" not in models.items:
        pytest.skip("V2 model unavailable")
    arena = Arena(models, tmp_path, count=99)
    with ArenaServer(arena) as server:
        with arena.lock:
            server.command(
                {
                    "action": "new",
                    "mode": "challenge",
                    "family": "V",
                    "goal": 2048,
                    "search_depth": 2,
                }
            )
            server.command({"action": "step"})
        deadline = time.monotonic() + 25
        snapshots = 0
        while time.monotonic() < deadline:
            with arena.lock:
                snapshots += 1
                done = not arena.manual_pending
                if done:
                    assert all(g.moves == 1 for g in arena.games)
                    assert all(g.last_decision["depth"] == 2 for g in arena.games)
                    break
            time.sleep(0.01)
        else:
            pytest.fail("Background manual step did not complete")
        assert snapshots > 1 and not arena.running and models.verify()
        with arena.lock:
            server.command({"action": "play"})
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            with arena.lock:
                if all(g.moves >= 2 for g in arena.games):
                    server.command({"action": "pause"})
                    paused = [g.moves for g in arena.games]
                    break
            time.sleep(0.01)
        else:
            pytest.fail("Background play did not advance all 99 games")
        time.sleep(0.1)
        with arena.lock:
            assert [g.moves for g in arena.games] == paused
    assert arena.search_pool is not None
    assert not server.sim_thread.is_alive() and not server.server_thread.is_alive()


def test_browser_search_controls_and_result(tmp_path, monkeypatch):
    from pathlib import Path

    from playwright.sync_api import sync_playwright

    from learning_2048_arena.arena import Arena, Models
    from learning_2048_arena.server import ArenaServer

    models = Models(enable_phase61=True)
    monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", str(Path(".tools/playwright").resolve()))
    if "V" not in models.items:
        pytest.skip("V2 model unavailable")
    arena = Arena(models, tmp_path, count=99)
    with ArenaServer(arena) as server, sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        try:
            page = browser.new_page(viewport={"width": 1920, "height": 1080})
            errors = []
            page.on("pageerror", lambda err: errors.append(str(err)))
            page.goto(server.url, wait_until="domcontentloaded")
            page.wait_for_selector(".board-card")
            page.locator("#family").select_option("V")
            page.locator("#search-depth").select_option("2")
            page.locator("#restart").click()
            page.wait_for_function(
                "fetch('/api/state').then(r => r.json()).then(s => s.search_depth === 2)"
            )
            page.locator("#step").click()
            page.wait_for_function(
                "fetch('/api/state').then(r => r.json())"
                ".then(s => s.games.every(g => g.moves === 1))",
                timeout=25000,
            )
            page.wait_for_function("document.querySelector('#chosen').textContent.includes('2手')")
            assert page.locator(".board-card").count() == 99
            assert not errors and models.verify()
        finally:
            browser.close()
