import json
import subprocess
import sys

import pytest

from learning_2048.agents import RandomAgent
from learning_2048.evaluation import evaluate


def without_timings(result):
    return [{k: v for k, v in e.items() if k != "elapsed_seconds"} for e in result["episodes"]]


def test_fixed_seed_evaluation_reproduces_scores_and_endings():
    first, second = evaluate([7, 11, 19]), evaluate([7, 11, 19])
    assert json.loads(json.dumps(first)) == first
    assert without_timings(first) == without_timings(second)
    assert first["summary"]["truncated_games"] == 0
    episodes = first["episodes"]
    assert first["summary"]["mean_score"] == sum(e["score"] for e in episodes) / 3
    assert all(e["terminated"] for e in episodes)
    assert first["summary"]["elapsed_seconds"] > 0


def test_evaluation_records_truncation():
    result = evaluate([1, 2], max_steps=1)
    assert result["summary"]["truncated_games"] == 2
    assert all(e["steps"] == 1 for e in result["episodes"])


def test_random_agent_is_uniform_and_reproducible():
    a, b = RandomAgent(123), RandomAgent(123)
    actions = [a.act(None, {}) for _ in range(20000)]
    assert actions == [b.act(None, {}) for _ in actions]
    assert set(actions) == {0, 1, 2, 3}
    assert all(4700 < actions.count(i) < 5300 for i in range(4))


@pytest.mark.parametrize("seeds,max_steps", [([], 10), ([0], 0), ([-1], 10)])
def test_invalid_evaluation_config(seeds, max_steps):
    with pytest.raises(ValueError):
        evaluate(seeds, max_steps=max_steps)


def test_cli_writes_json_and_refuses_overwrite(tmp_path):
    output = tmp_path / "result.json"
    command = [
        sys.executable,
        "-m",
        "learning_2048.evaluation",
        "--games",
        "1",
        "--output",
        str(output),
    ]
    subprocess.run(command, check=True, capture_output=True, text=True)
    assert json.loads(output.read_text())["summary"]["games"] == 1
    assert subprocess.run(command, capture_output=True).returncode != 0
