"""Check all three planned paired initializations without training formal models."""

import numpy as np

from learning_2048_phase61.kernel import addresses
from learning_2048_phase610.expectimax_fast import value_no_indices
from scripts.phase70_support import write_json
from scripts.phase613r_store import sha
from scripts.phase720_config import read
from scripts.phase723_guard import ROOT
from scripts.phase723_learning import indices, initialize, predict

plan = read(ROOT / "plan.json")
boards = np.array([[min(17, (i + j) % 18) for j in range(16)] for i in range(18)], np.int8)
rows = []
for b in range(3):
    specs = [s for s in plan["specs"] if s["block"] == b]
    raw = [initialize(s) for s in specs]
    assert raw[0] == raw[1] and raw[2] == raw[3]
    assert np.array_equal(indices(boards), np.array([addresses(x) for x in boards]))
    values = predict(boards, raw[2], True)
    w = np.frombuffer(raw[2], np.float32).reshape(17, 65536)
    assert np.array_equal(values, np.array([value_no_indices(w, x) for x in boards]))
    local = predict(boards, raw[0], False)
    rows.append(
        {
            "block": b,
            "local_sha256": sha(raw[0]),
            "table_sha256": sha(raw[2]),
            "paired_initial_bytes_exact": True,
            "table_addresses_match_legacy": True,
            "table_values_match_legacy": True,
            "local_static_initial_values": [
                float(local.mean()),
                float(local.std()),
                float(local.min()),
                float(local.max()),
            ],
            "table_static_initial_values": [
                float(values.mean()),
                float(values.std()),
                float(values.min()),
                float(values.max()),
            ],
        }
    )
assert len({r["local_sha256"] for r in rows}) == len({r["table_sha256"] for r in rows}) == 3
write_json(
    ROOT / "initialization-audit.json",
    {
        "rows": rows,
        "formal_training_games": 0,
        "formal_evaluation_games": 0,
        "boards": "static technical rank patterns, not gameplay",
    },
)
