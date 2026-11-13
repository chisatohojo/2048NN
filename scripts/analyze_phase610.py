"""Registered paired comparisons on saved Phase 6.10 event records."""

import json
from pathlib import Path

import numpy as np

from scripts.analyze_phase68_portable import StudentT

ROOT = Path("runs/phase610-main")


def main():
    rows = [json.loads(line) for line in (ROOT / "evaluation.jsonl").read_text().splitlines()]
    events = {r["id"]: r for r in rows}
    if len(rows) != len(events):
        raise ValueError("Duplicate event")
    n = 0
    for j in range(200):
        if not all(f"{i}/{j}/{c}" in events for i in range(5) for c in "ABEF"):
            break
        n += 1
    if not n:
        raise ValueError("No paired seed block")
    out = {
        "paired_seeds": n,
        "partial": n < 200,
        "conditions": {},
        "comparisons": {},
        "diagnostic": {},
        "events": len(rows),
        "peak_rss": max(r["rss"] for r in rows),
        "elapsed": max(r["elapsed"] for r in rows),
    }
    outcomes = {}
    for c in "ABEF":
        group = [[events[f"{i}/{j}/{c}"] for j in range(n)] for i in range(5)]
        flat = sum(group, [])
        moves = sum(r["steps"] for r in flat)
        stats = {
            "games": len(flat),
            "mean_score": float(np.mean([r["score"] for r in flat])),
            "median_score": float(np.median([r["score"] for r in flat])),
            "mean_steps": moves / len(flat),
            "visited_agreement": sum(r["summary"]["agreement"] for r in flat) / moves,
            "visited_regret": sum(r["summary"]["regret_sum"] for r in flat) / moves,
            "ms_per_move": sum(r["inference_seconds"] for r in flat) * 1000 / moves,
            "truncated": sum(r["truncated"] for r in flat),
        }
        for tile in (2048, 4096, 8192):
            a = np.asarray([[int(r["max_tile"] >= tile) for r in model] for model in group])
            outcomes[(c, tile)] = a
            stats[str(tile)] = {
                "rate": float(a.mean()),
                "count": int(a.sum()),
                "per_model": a.mean(axis=1).tolist(),
            }
            if a.sum() == 0:
                stats[str(tile)]["zero_seed_upper95"] = 1 - 0.05 ** (1 / n)
        out["conditions"][c] = stats
    for split in ("train", "validation"):
        cells = [json.loads((ROOT / f"diagnostic-{i}-{split}.json").read_text()) for i in range(5)]
        total = sum(x["total"] for x in cells)
        result = {
            "positions": total,
            "prevented_A_vs_B": sum(x["prevented"] for x in cells),
            "prevented_B_raw_vs_clipped": sum(x["b_clip_prevented"] for x in cells),
            "B_raw_changes": sum(x["b_raw_changes"] for x in cells),
            "max_abs_B": max(x["max_abs_b"] for x in cells),
        }
        for c in "ABE":
            result[c] = {
                "ce": sum(x[c]["ce"] * x["total"] for x in cells) / total,
                "mean_regret": sum(x[c]["summary"]["regret_sum"] for x in cells) / total,
                "agreement": sum(x[c]["summary"]["agreement"] for x in cells) / total,
                "mean_abs_residual": sum(x[c]["abs_residual_mean"] * x["total"] for x in cells)
                / total,
                "changes": sum(x[c]["changed"] for x in cells),
                "regret_worsened": sum(x[c]["degraded"] for x in cells),
                "regret_improved": sum(x[c]["improved"] for x in cells),
            }
        out["diagnostic"][split] = result
    rng = np.random.default_rng(107000000000000)
    critical = StudentT.ppf(1 - 0.05 / 8, 4)
    for tile in (2048, 4096):
        for x, y in (("B", "A"), ("B", "E")):
            diff = outcomes[(x, tile)] - outcomes[(y, tile)]
            per = diff.mean(axis=1)
            mean = float(per.mean())
            width = critical * float(per.std(ddof=1)) / np.sqrt(5)
            game = diff.mean(axis=0)
            boot = np.empty(3000)
            for j in range(0, 3000, 100):
                boot[j : j + 100] = game[rng.integers(n, size=(100, n))].mean(axis=1)
            out["comparisons"][f"{x}-{y}/{tile}"] = {
                "mean": mean,
                "per_model": per.tolist(),
                "model_bonferroni4_ci95": [mean - width, mean + width],
                "game_seed_bonferroni4_ci95": np.quantile(boot, [0.05 / 8, 1 - 0.05 / 8]).tolist(),
            }
    target = Path("artifacts/phase610/analysis.json")
    payload = json.dumps(out, indent=2, allow_nan=False) + "\n"
    if target.exists() and target.read_text() != payload:
        raise ValueError("Existing analysis differs")
    if not target.exists():
        target.write_text(payload, encoding="utf-8")
    print(json.dumps({"paired_seeds": n, "events": len(rows), "partial": n < 200}))


if __name__ == "__main__":
    main()
