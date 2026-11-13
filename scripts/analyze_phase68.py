"""Analyze matched residual-policy evaluation without replaying any game."""

import json
from pathlib import Path

import numpy as np
from scipy.stats import t

from scripts.experiment_phase68 import ROOT


def main():
    rows = [json.loads(x) for x in (ROOT / "evaluation.jsonl").read_text().splitlines()]
    events = {r["id"]: r for r in rows}
    if len(events) != len(rows):
        raise ValueError("Duplicate event")
    n = 0
    for j in range(200):
        if not all(f"{i}/{j}/{c}" in events for i in range(5) for c in "ABCDEF"):
            break
        n += 1
    result = {
        "paired_game_seeds": n,
        "partial": n != 200,
        "conditions": {},
        "comparisons": {},
        "fixed_diagnostic": {},
        "events": len(rows),
        "peak_rss": max(r["rss"] for r in rows),
        "elapsed": max(r["elapsed"] for r in rows),
    }
    if not n:
        raise ValueError("No complete paired seed block")
    outcomes = {}
    for c in "ABCDEF":
        group = [[events[f"{i}/{j}/{c}"] for j in range(n)] for i in range(5)]
        flat = sum(group, [])
        moves = sum(r["steps"] for r in flat)
        diag = [json.loads((ROOT / f"diagnostic-{i}.json").read_text())[c] for i in range(5)]
        dsteps = sum(x["steps"] for x in diag)
        stats = {
            "games": len(flat),
            "score": float(np.mean([r["score"] for r in flat])),
            "median_score": float(np.median([r["score"] for r in flat])),
            "ms_per_move": sum(r["inference_seconds"] for r in flat) * 1000 / moves,
            "truncated": sum(r["truncated"] for r in flat),
            "visited_agreement": sum(r["summary"]["agreement"] for r in flat) / moves,
            "visited_regret": sum(r["summary"]["regret_sum"] for r in flat) / moves,
        }
        result["fixed_diagnostic"][c] = {
            "positions": dsteps,
            "agreement": sum(x["agreement"] for x in diag) / dsteps,
            "mean_q_regret": sum(x["regret_sum"] for x in diag) / dsteps,
        }
        for tile in (2048, 4096, 8192):
            x = np.asarray([[int(r["max_tile"] >= tile) for r in model] for model in group])
            outcomes[(c, tile)] = x
            stats[str(tile)] = {
                "rate": float(x.mean()),
                "count": int(x.sum()),
                "per_model": x.mean(axis=1).tolist(),
            }
            if x.sum() == 0:
                stats[str(tile)]["zero_seed_upper95"] = 1 - 0.05 ** (1 / n)
        result["conditions"][c] = stats
    rng = np.random.default_rng(92000000000000)
    critical = float(t.ppf(1 - 0.05 / 16, 4))
    for tile in (2048, 4096):
        for x, y in (("B", "A"), ("D", "C"), ("C", "A"), ("D", "B")):
            diff = outcomes[(x, tile)] - outcomes[(y, tile)]
            model = diff.mean(axis=1)
            mean = float(model.mean())
            width = critical * float(model.std(ddof=1)) / np.sqrt(5)
            game = diff.mean(axis=0)
            boot = np.empty(3000)
            for j in range(0, 3000, 100):
                boot[j : j + 100] = game[rng.integers(n, size=(100, n))].mean(axis=1)
            result["comparisons"][f"{x}-{y}/{tile}"] = {
                "mean": mean,
                "per_model": model.tolist(),
                "model_bonferroni8_interval": [mean - width, mean + width],
                "game_bonferroni8_interval": np.quantile(boot, [0.05 / 16, 1 - 0.05 / 16]).tolist(),
                "note": "zero observed differences yield uninformative degenerate intervals",
            }
    result["notes"] = [
        "fixed diagnostic positions identical across policies within each model",
        "game and model uncertainty intervals are separate, not joint",
        "game results are exploratory development evaluation, not independent final evaluation",
    ]
    out = Path("artifacts/phase68/analysis.json")
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if out.exists() and out.read_text() != payload:
        raise ValueError("Existing analysis differs")
    if not out.exists():
        out.write_text(payload, encoding="utf-8")
    print(json.dumps({"paired_game_seeds": n, "events": len(rows), "partial": n != 200}))


if __name__ == "__main__":
    main()
