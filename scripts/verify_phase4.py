"""Recompute statistics and inspect saved final logs; no final game is executed."""

import json
from pathlib import Path

import numpy as np

from learning_2048_phase3b.statistics import metrics
from learning_2048_phase4.protocol import verify
from learning_2048_phase4.statistics import contrast
from learning_2048_phase14.protocol import sha, write_json


def main():
    reg = verify()
    out = Path("artifacts/phase4")
    summary = json.loads((out / "study-summary.json").read_text())
    paired = json.loads((out / "paired-differences.json").read_text())
    if any(sha(path) != h for path, h in summary["raw_sha256"].items()):
        raise AssertionError("Saved final data changed")
    root = Path("runs/phase4-final")
    data = {c: {} for c in ("A", "B", "C")}
    for c in data:
        for i in range(10):
            data[c][i] = [
                json.loads(line) for line in (root / f"{c}-{i:02d}.jsonl").read_text().splitlines()
            ]
            if metrics(data[c][i]) != summary["per_model"][str(i)][c]:
                raise AssertionError("Per-model metrics do not match saved logs")
        if metrics([e for i in range(10) for e in data[c][i]]) != summary["summaries"][c]:
            raise AssertionError("Overall metrics do not match saved logs")
    for group in paired.values():
        for result in group.values():
            if contrast(result["paired_differences"]) != result:
                raise AssertionError("Saved statistics do not reproduce")
    for metric in ("won", "score"):
        m = {c: np.array([[e[metric] for e in data[c][i]] for i in range(10)], float) for c in data}
        for name, delta in (("B_minus_A", m["B"] - m["A"]), ("C_minus_B", m["C"] - m["B"])):
            if not np.array_equal(delta, np.asarray(paired[metric][name]["paired_differences"])):
                raise AssertionError("Paired differences do not match saved logs")
    result = {
        "final_game_executions": 0,
        "saved_final_games_verified": 30000,
        "models_unchanged": len(reg["models"]),
        "prior_files_attributes": len(reg["legacy"]),
        "prior_files_content_sha": sum("sha256" in v for v in reg["legacy"].values()),
        "statistics_identical": True,
        "source_matches_preregistration": True,
    }
    write_json(out / "verification.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
