import json

import numpy as np
import pytest

from scripts import experiment_phase65
from scripts.analyze_phase65 import bootstrap, model_interval, wilson


def test_wilson_and_model_interval():
    assert wilson(0, 1000)[0] == 0
    assert 0 < wilson(0, 1000)[1] < 0.005
    assert wilson(10, 1000)[0] < 0.01 < wilson(10, 1000)[1]
    result = model_interval([0.1, 0.2, 0.3, 0.4, 0.5])
    assert result["ci95_t_df4"][0] < 0.3 < result["ci95_t_df4"][1]


def test_game_cluster_bootstrap_is_reproducible():
    values = np.array([0, 0.2, 0.4, -0.2, 0.8])
    a = bootstrap(values, np.random.default_rng(3), 500)
    b = bootstrap(values, np.random.default_rng(3), 500)
    assert a == b and a["ci95_percentile"][0] <= a["mean"] <= a["ci95_percentile"][1]


def test_partial_log_must_match_fixed_seed_interleaving(tmp_path, monkeypatch):
    monkeypatch.setattr(experiment_phase65, "ROOT", tmp_path)
    plan = {"seeds": [11, 12]}
    for i, c in ((0, "A"), (0, "B"), (1, "A")):
        (tmp_path / f"{c}-{i}.jsonl").write_text(
            json.dumps({"seed": 11, "model": i, "condition": c}) + "\n", encoding="utf-8"
        )
    _, total = experiment_phase65.read_logs(plan)
    assert total == 3
    (tmp_path / "A-0.jsonl").unlink()
    with pytest.raises(ValueError):
        experiment_phase65.read_logs(plan)
