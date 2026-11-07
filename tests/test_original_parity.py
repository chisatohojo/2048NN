"""Execute original JS in Node and compare mechanics, spawning and terminal flags."""

import hashlib
import json
import shutil
import subprocess
from itertools import product
from pathlib import Path

import numpy as np
import pytest
from test_env import ScriptedRandom
from test_rules import DEAD_BOARD

from learning_2048.env import Game2048Env
from learning_2048.rules import move, moves_available

ROOT = Path(__file__).resolve().parents[1]


def original(cases):
    node = shutil.which("node")
    if node is None:
        pytest.fail("Node.js is required for original parity tests; see README.md")
    result = subprocess.run(
        [node, str(ROOT / "tests/original_runner.cjs")],
        input=json.dumps(cases),
        text=True,
        capture_output=True,
        check=True,
        timeout=120,
    )
    return json.loads(result.stdout)


def test_vendored_sources_match_upstream_git_blob_ids():
    manifest = json.loads((ROOT / "third_party/2048/manifest.json").read_text())
    for name, expected in manifest["git_blob_sha1"].items():
        content = (ROOT / "third_party/2048" / name).read_bytes()
        actual = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
        assert actual == expected, name


def test_original_movement_exhaustive_lines_and_random_boards():
    boards = [tuple(line) + (0,) * 12 for line in product((0, 2, 4, 8, 16), repeat=4)]
    rng = np.random.default_rng(2048)
    boards += [
        tuple(int(v) for v in row)
        for row in rng.choice([0, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024], size=(1000, 16))
    ]
    cases = [
        {"board": board, "action": action, "draws": [], "moveOnly": True}
        for board in boards
        for action in range(4)
    ]
    results = original(cases)
    assert len(results) == 6500
    for case, expected in zip(cases, results, strict=True):
        board, reward, moved = move(case["board"], case["action"])
        assert list(board) == expected["board"], case
        assert reward == expected["score"], case
        assert moved == (tuple(case["board"]) != tuple(expected["board"]))
        assert not moves_available(board) == expected["over"]


def test_original_full_steps_with_identical_random_draws():
    rng = np.random.default_rng(42)
    boards = [
        tuple(int(v) for v in row)
        for row in rng.choice([0, 2, 4, 8, 16, 32, 64, 128, 512, 1024], size=(500, 16))
    ]
    boards += [(1024, 1024) + (0,) * 14, (0, 2, 4, 2) + DEAD_BOARD[4:], (2,) + (0,) * 15]
    cases = [
        {"board": board, "action": action, "draws": [0.95, 0.3], "continue": cont}
        for board in boards
        for action in range(4)
        for cont in (False, True)
        if moves_available(board)
    ]
    results = original(cases)
    assert len(results) == 3968
    for case, expected in zip(cases, results, strict=True):
        env = Game2048Env(terminate_on_win=not case["continue"])
        env.reset(seed=0)
        env._board = tuple(case["board"])
        env._np_random = ScriptedRandom(case["draws"])
        board, reward, terminated, truncated, info = env.step(case["action"])
        assert list(board) == expected["board"], case
        assert reward == info["score"] == expected["score"], case
        assert info["won"] == expected["won"], case
        assert info["game_over"] == expected["over"], case
        assert terminated == expected["terminated"] and not truncated, case
        assert expected["draws"] == (2 if info["moved"] else 0)


def test_original_initial_spawning_with_identical_random_draws():
    cases = [
        {"reset": True, "draws": draws}
        for draws in ([0.0, 0.0, 0.9, 0.999], [0.899, 0.5, 0.999, 0.2], [0.5, 0.3, 0.5, 0.3])
    ]
    for case, expected in zip(cases, original(cases), strict=True):
        env = Game2048Env()
        env._np_random = ScriptedRandom(case["draws"])
        board, info = env.reset()
        assert list(board) == expected["board"]
        assert info["score"] == expected["score"] == 0
        assert expected["draws"] == 4


def test_original_ten_complete_games_step_by_step():
    cases, traces = [], []
    for seed in range(10):
        draws = np.random.default_rng(seed).random(10000).tolist()
        env = Game2048Env()
        env._np_random = ScriptedRandom(draws)
        board, info = env.reset()
        used = 4

        def snapshot(board, info, terminated, used):
            return {
                "board": board.tolist(),
                "score": info["score"],
                "won": info["won"],
                "over": info["game_over"],
                "terminated": terminated,
                "draws": used,
            }

        trace = [snapshot(board, info, False, used)]
        actions = []
        rng = np.random.default_rng(seed + 10000)
        for _ in range(10000):
            action = int(rng.integers(4))
            actions.append(action)
            board, _, terminated, _, info = env.step(action)
            used += 2 if info["moved"] else 0
            trace.append(snapshot(board, info, terminated, used))
            if terminated:
                break
        else:
            pytest.fail("Expected complete random game")
        cases.append({"reset": True, "draws": draws, "actions": actions})
        traces.append(trace)
    assert original(cases) == traces
