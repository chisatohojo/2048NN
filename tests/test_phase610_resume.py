import hashlib
import time

import numpy as np
import pytest
import torch

import scripts.experiment_phase610 as experiment
from learning_2048_phase66.student import load_model


def test_epoch_checkpoint_resumes_exactly(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    rng = np.random.default_rng(31)
    n = 128
    path = tmp_path / "data.npz"
    np.savez_compressed(
        path,
        boards=rng.integers(0, 6, (n, 16), dtype=np.int8),
        paid=np.zeros(n, dtype=np.bool_),
        mask=np.ones((n, 4), dtype=np.bool_),
        base=rng.normal(100, 10, (n, 4)),
        teacher=np.zeros((n, 4)),
        actions=rng.integers(0, 4, n, dtype=np.int8),
        ties=rng.random(n),
    )
    data = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    monkeypatch.setattr(experiment, "ROOT", tmp_path / "whole")
    monkeypatch.setattr(experiment, "guard", lambda *_: None)
    complete = experiment.train_one(data, 0, "B", time.monotonic(), 0)
    monkeypatch.setattr(experiment, "ROOT", tmp_path / "resume")
    calls = []

    def fail_on_second_epoch(*_):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("simulated interruption")

    monkeypatch.setattr(experiment, "guard", fail_on_second_epoch)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        experiment.train_one(data, 0, "B", time.monotonic(), 0)
    monkeypatch.setattr(experiment, "guard", lambda *_: None)
    resumed = experiment.train_one(data, 0, "B", time.monotonic(), 0)
    a, _ = load_model(complete["path"])
    b, _ = load_model(resumed["path"])
    assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
