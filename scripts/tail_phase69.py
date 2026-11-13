"""Summarize the tail of per-position regret changes, without game simulation."""

import json
from pathlib import Path

import numpy as np


def main():
    result = {}
    for c in "ABCD":
        differences = []
        for i in range(5):
            with np.load(f"runs/phase69-analysis/model-{i}-{c}-fixed.npz") as f:
                q, actions = f["teacher"], f["actions"]
                idx = np.arange(len(actions))
                differences.append(q[idx, actions[:, 0]] - q[idx, actions[:, 4]])
        diff = np.concatenate(differences)
        positives = diff[diff > 1e-8]
        top_n = max(1, int(np.ceil(len(diff) * 0.01)))
        result[c] = {
            "positions": len(diff),
            "regret_change_quantiles_50_90_95_99_100": np.quantile(
                diff, [0.5, 0.9, 0.95, 0.99, 1]
            ).tolist(),
            "worsened_count": len(positives),
            "top_one_percent_all_positions_share_of_total_positive_regret": float(
                np.sort(positives)[-top_n:].sum() / positives.sum()
            ),
            "positive_regret_sum": float(positives.sum()),
            "improvement_sum": float(-diff[diff < -1e-8].sum()),
        }
    path = Path("artifacts/phase69/tail-analysis.json")
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if path.exists() and path.read_text() != payload:
        raise ValueError("Existing tail analysis differs")
    if not path.exists():
        path.write_text(payload, encoding="utf-8")
    print("Tail analysis saved or verified")


if __name__ == "__main__":
    main()
