import json
from pathlib import Path

import numpy as np
import pytest

import scripts.experiment_phase612 as experiment
from scripts.analyze_phase612_portable import scalar
from scripts.verify_phase68 import verify_frozen_manifest


def test_numpy_json_scalar_adapter():
    assert scalar(np.bool_(True)) is True
    assert scalar(np.int64(4)) == 4
    with pytest.raises(TypeError):
        scalar(object())


def test_uncommitted_compatibility_registry_is_rejected():
    path = "configs/phase68-package-compatibility.json"
    registry = json.loads(Path(path).read_text())
    verify_frozen_manifest(path, "HEAD", registry)
    registry["packages"].append("learning_2048_unapproved")
    with pytest.raises(ValueError):
        verify_frozen_manifest(path, "HEAD", registry)


def test_completed_events_are_skipped_on_resume(tmp_path, monkeypatch):
    plan = json.loads(experiment.PLAN.read_text())
    plan["source_sha256"] = {}
    plan["evaluation_seeds"] = [140000000000000]
    p = tmp_path / "plan.json"
    p.write_text(json.dumps(plan))
    root = tmp_path / "run"
    root.mkdir()
    (root / "events.jsonl").write_text(
        json.dumps({"id": "0/0/B", "elapsed": 60.0})
        + "\n"
        + json.dumps({"id": "0/0/C", "elapsed": 61.0})
        + "\n"
    )
    monkeypatch.setattr(experiment, "ROOT", root)
    monkeypatch.setattr(experiment, "PLAN", p)
    monkeypatch.setattr(experiment.subprocess, "check_output", lambda *a, **k: "")
    monkeypatch.setattr(
        experiment, "load_checkpoint", lambda *a, **k: (np.zeros((2, 2), np.float32), {})
    )
    calls = []

    def b(*args):
        calls.append("B")
        return (4, 2, 1, False, True, False, 2, np.array([0], np.int8))

    def c(*args):
        calls.append("C")
        return (4, 2, 1, False, True, False, 2, 2, 0, 0, np.array([0], np.int8))

    monkeypatch.setattr(experiment, "play2", b)
    monkeypatch.setattr(experiment, "play_selective", c)
    experiment.main()
    rows = [json.loads(s) for s in (root / "events.jsonl").read_text().splitlines()]
    assert len(rows) == 10 and len({r["id"] for r in rows}) == 10
    assert len(calls) == 10  # two compilation warmups plus eight unfinished games
    assert not (root / "active-game.json").exists() and not (root / "active.lock").exists()


def test_unresolved_game_marker_stops_safely(tmp_path, monkeypatch):
    plan = json.loads(experiment.PLAN.read_text())
    plan["source_sha256"] = {}
    p = tmp_path / "plan.json"
    p.write_text(json.dumps(plan))
    root = tmp_path / "run"
    root.mkdir()
    marker = root / "active-game.json"
    marker.write_text('{"id":"interrupted"}')
    monkeypatch.setattr(experiment, "ROOT", root)
    monkeypatch.setattr(experiment, "PLAN", p)
    monkeypatch.setattr(experiment.subprocess, "check_output", lambda *a, **k: "")
    with pytest.raises(RuntimeError, match="Unresolved interrupted game"):
        experiment.main()
    assert marker.exists() and not (root / "active.lock").exists()
