"""Aggregate the fixed long-play ledger; never rerun evaluation games."""

import json
from pathlib import Path

import numpy as np

from scripts.analyze_phase612 import bootstrap, t_interval


def analyze(rows, expected_seeds=1000):
    # Use only complete seed blocks for model comparisons.
    n = len(rows) // 5
    rows = rows[: 5 * n]
    if not n:
        raise ValueError("No complete block")
    for k, row in enumerate(rows):
        if row["id"] != f"{k // 5}/{k % 5}":
            raise ValueError("Unexpected event ordering")
    rng = np.random.default_rng(148000000000000)
    out = {"games": len(rows), "seeds": n, "partial": n != expected_seeds,
           "over": sum(x["over"] for x in rows),
           "truncated": sum(x["truncated"] for x in rows),
           "elapsed": max(x["elapsed"] for x in rows), "rss": max(x["rss"] for x in rows),
           "inference_seconds": sum(x["inference_seconds"] for x in rows),
           "mean_score": float(np.mean([x["score"] for x in rows])),
           "mean_steps": float(np.mean([x["steps"] for x in rows])), "reach": {}}
    for horizon in (4000, 8000, 12000):
        out["reach"][str(horizon)] = {}
        for tile in (2048, 4096, 8192, 16384):
            data = np.array([[int(rows[5*j+i]["first"][str(tile)] is not None and
                                   rows[5*j+i]["first"][str(tile)] <= horizon)
                              for j in range(n)] for i in range(5)])
            result = {"count": int(data.sum()), "rate": float(data.mean()),
                      "per_model": data.mean(axis=1).tolist(),
                      "model_ci95": t_interval(data.mean(axis=1)),
                      "seed_cluster_bootstrap_ci95": bootstrap(data.mean(axis=0), rng)}
            if not data.sum():
                result["zero_seed_upper95"] = 1 - 0.05 ** (1 / n)
            out["reach"][str(horizon)][str(tile)] = result
    reached = [r for r in rows if r["first"]["8192"] is not None]
    out["after_8192"] = {"games": len(reached), "natural_over": sum(r["over"] for r in reached),
                         "censored": sum(r["truncated"] for r in reached),
                         "to_16384": sum(r["first"]["16384"] is not None for r in reached),
                         "survival_moves": [r["steps"] - r["first"]["8192"] for r in reached]}
    return out


def main():
    journal = Path("runs/phase613-independent/events.jsonl")
    rows = [json.loads(s) for s in journal.read_text().splitlines()]
    result = analyze(rows)
    target = Path("artifacts/phase613/analysis.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if target.exists() and target.read_text() != payload:
        raise ValueError("Analysis output already exists and differs")
    if not target.exists():
        target.write_text(payload, encoding="utf-8")
    print(json.dumps({"games": result["games"], "partial": result["partial"],
                      "reach": result["reach"]}))


if __name__ == "__main__":
    main()
