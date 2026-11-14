"""Failure injection for immutable recovery checkpointing."""

import json

import numpy as np
import pytest

from learning_2048_phase610.expectimax_fast import play2
from scripts import phase613r_store as store
from scripts.experiment_phase613r import persist_segment
from scripts.phase613_core import initial, streams
from scripts.phase613r_engine import segment


def state():
    chance, _ = streams(149000000000000)
    return {"id": "0/0", "model": 0, "seed": 149000000000000,
            "board": initial(chance).tolist(), "score": 0, "paid": False,
            "actions": [], "ranks": [], "empty": [], "scores": [], "high": [],
            "nodes": 0, "inference_seconds": 0.0, "over": False, "elapsed": 0,
            "model_sha256": "0" * 64}


def test_resume_through_real_engine_and_immutable_store(tmp_path):
    s = state()
    chance, ties = streams(s["seed"])
    weights = np.zeros((17, 65536))
    a = segment(s, weights, chance, ties, 1)
    st = store.Store(tmp_path)
    st.save(0, 0, s)
    st.save(0, 1, a)
    loaded = st.load()[-1][1]
    assert loaded == a
    if not a["over"]:
        assert segment(loaded, weights, chance, ties, 2) == segment(a, weights, chance, ties, 2)
    with pytest.raises(FileExistsError):
        st.save(0, 1, a)
    assert st.load()[-1][1] == a


@pytest.mark.parametrize("stage", ["data", "commit"])
def test_failed_write_never_replaces_previous_checkpoint(tmp_path, monkeypatch, stage):
    st = store.Store(tmp_path)
    s = state()
    st.save(0, 0, s)
    original = store.write_exclusive

    def fail(path, data):
        if path.suffix == f".{stage}":
            with path.open("xb") as f:
                f.write(data[:5])
            raise PermissionError("injected Windows write failure")
        original(path, data)

    monkeypatch.setattr(store, "write_exclusive", fail)
    with pytest.raises(PermissionError):
        st.save(0, 1, s)
    assert json.loads((tmp_path / "00000-00000.data").read_bytes()) == s
    with pytest.raises(RuntimeError):
        st.load()


def test_missing_or_tampered_reference_halts(tmp_path):
    st = store.Store(tmp_path)
    st.save(0, 0, state())
    (tmp_path / "00000-00000.data").write_text("{}")
    with pytest.raises(RuntimeError):
        st.load()


def test_runner_failure_before_commit_cannot_promote_state(tmp_path, monkeypatch):
    st = store.Store(tmp_path)
    s = state()
    chance, ties = streams(s["seed"])
    weights = np.zeros((17, 65536))
    st.save(0, 0, s)
    original = store.write_exclusive

    def fail(path, data):
        if path.suffix == ".commit" and path.name.startswith("00000-00001"):
            raise PermissionError("injected locked commit")
        original(path, data)

    monkeypatch.setattr(store, "write_exclusive", fail)
    with pytest.raises(PermissionError):
        persist_segment(st, 0, 1, s, weights, chance, ties, 1, 0)
    assert json.loads((tmp_path / "00000-00000.data").read_bytes()) == s
    with pytest.raises(RuntimeError):
        st.load()


def test_complete_segment_records_one_event_and_no_duplicate(tmp_path):
    st = store.Store(tmp_path)
    s = state()
    chance, ties = streams(s["seed"])
    weights = np.zeros((17, 65536))
    st.save(0, 0, s)
    seq = 1
    while "_event" not in s:
        s = persist_segment(st, 0, seq, s, weights, chance, ties, seq, 0)
        seq += 1
    records = st.load()
    assert sum("_event" in record[1] for record in records) == 1
    assert records[-1][1]["_event"]["steps"] == len(s["actions"])
    with pytest.raises(FileExistsError):
        st.save(0, seq-1, s)
    assert sum("_event" in record[1] for record in st.load()) == 1


def test_runner_actions_and_outcome_equal_frozen_reference(tmp_path):
    st = store.Store(tmp_path)
    s = state()
    chance, ties = streams(s["seed"])
    weights = np.zeros((17, 65536))
    reference = play2(weights, chance, ties, 0)
    st.save(0, 0, s)
    seq = 1
    while "_event" not in s:
        s = persist_segment(st, 0, seq, s, weights, chance, ties, seq, 0)
        seq += 1
    np.testing.assert_array_equal(s["actions"], reference[7])
    assert s["score"] == reference[0]
    assert s["_event"]["steps"] == reference[2]
    assert s["over"] == reference[4]
