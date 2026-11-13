"""Aggregate registered matched games without running further evaluation."""

import json
from pathlib import Path

import numpy as np

from scripts.analyze_phase68_portable import StudentT


def main():
    rows = [
        json.loads(x) for x in Path("runs/phase611-main/evaluation.jsonl").read_text().splitlines()
    ]
    events = {r["id"]: r for r in rows}
    if len(events) != len(rows):
        raise ValueError("Duplicate game")
    n = 0
    for j in range(200):
        if not all(f"{i}/{j}/{c}" in events for i in range(5) for c in "ABC"):
            break
        n += 1
    if not n:
        raise ValueError("No complete paired block")
    out = {
        "paired_game_seeds": n,
        "partial": n < 200,
        "event_count": len(rows),
        "conditions": {},
        "comparisons": {},
        "elapsed": max(r["elapsed"] for r in rows),
        "peak_rss": max(r["rss"] for r in rows),
    }
    tables = {c: [[events[f"{i}/{j}/{c}"] for j in range(n)] for i in range(5)] for c in "ABC"}
    for i in range(5):
        for j in range(n):
            a, b = tables["A"][i][j], tables["B"][i][j]
            if any(
                a[k] != b[k]
                for k in (
                    "score",
                    "max_tile",
                    "steps",
                    "action_sha256",
                    "nodes",
                    "over",
                    "truncated",
                )
            ):
                raise ValueError("Reference and optimized game differs")
    for c in "ABC":
        group = tables[c]
        flat = sum(group, [])
        moves = sum(r["steps"] for r in flat)
        seconds = sum(r["inference_seconds"] for r in flat)
        metrics = {
            "games": len(flat),
            "mean_score": float(np.mean([r["score"] for r in flat])),
            "median_score": float(np.median([r["score"] for r in flat])),
            "mean_steps": moves / len(flat),
            "ms_per_move": seconds * 1000 / moves,
            "nodes_per_move": sum(r["nodes"] for r in flat) / moves,
            "truncated": sum(r["truncated"] for r in flat),
            "triggers": sum(r["triggers"] for r in flat),
            "trigger_rate": sum(r["triggers"] for r in flat) / moves,
            "aborts": sum(r["aborts"] for r in flat),
            "max_nodes_per_move": max((r["max_nodes"] or 0) for r in flat),
            "max_tile_distribution": {
                str(t): sum(r["max_tile"] == t for r in flat)
                for t in sorted({r["max_tile"] for r in flat})
            },
        }
        for tile in (2048, 4096, 8192, 16384):
            x = np.array([[int(r["max_tile"] >= tile) for r in model] for model in group])
            metrics[str(tile)] = {
                "rate": float(x.mean()),
                "count": int(x.sum()),
                "per_model": x.mean(axis=1).tolist(),
            }
            if x.sum() == 0:
                metrics[str(tile)]["zero_seed_upper95"] = 1 - 0.05 ** (1 / n)
        out["conditions"][c] = metrics
    rng = np.random.default_rng(125000000000000)
    critical = StudentT.ppf(1 - 0.05 / 4, 4)
    b, c = tables["B"], tables["C"]
    xb = np.array([[int(r["max_tile"] >= 4096) for r in m] for m in b])
    xc = np.array([[int(r["max_tile"] >= 4096) for r in m] for m in c])
    diff = xc - xb
    per = diff.mean(axis=1)
    mean = float(per.mean())
    width = critical * float(per.std(ddof=1)) / np.sqrt(5)
    boot = np.empty(3000)
    for i in range(0, 3000, 100):
        boot[i : i + 100] = diff.mean(axis=0)[rng.integers(n, size=(100, n))].mean(axis=1)
    out["comparisons"]["C-B/4096"] = {
        "mean": mean,
        "per_model": per.tolist(),
        "model_bonferroni2_ci95": [mean - width, mean + width],
        "game_bonferroni2_ci95": np.quantile(boot, [0.05 / 4, 1 - 0.05 / 4]).tolist(),
    }

    def ratio(table, indices):
        return np.array(
            [
                sum(model[j]["inference_seconds"] for j in indices)
                * 1000
                / sum(model[j]["steps"] for j in indices)
                for model in table
            ]
        )

    ids = np.arange(n)
    per = ratio(c, ids) - ratio(b, ids)
    mean = float(per.mean())
    width = critical * float(per.std(ddof=1)) / np.sqrt(5)
    boot = np.empty(3000)
    for j in range(3000):
        picks = rng.integers(n, size=n)
        boot[j] = (ratio(c, picks) - ratio(b, picks)).mean()
    out["comparisons"]["C-B/ms_per_move"] = {
        "mean": mean,
        "per_model": per.tolist(),
        "model_bonferroni2_ci95": [mean - width, mean + width],
        "game_bonferroni2_ci95": np.quantile(boot, [0.05 / 4, 1 - 0.05 / 4]).tolist(),
    }
    out["notes"] = [
        "Model and game-seed intervals describe different uncertainty sources; they are not joint.",
        "C-B 4096 and time are the two Bonferroni-adjusted primary comparisons; "
        "other outcomes exploratory.",
        "Common game seeds do not imply identical trajectories when actions differ.",
    ]
    target = Path("artifacts/phase611/analysis.json")
    payload = json.dumps(out, indent=2, allow_nan=False) + "\n"
    if target.exists() and target.read_text() != payload:
        raise ValueError("Existing analysis differs")
    if not target.exists():
        target.write_text(payload, encoding="utf-8")
    print(json.dumps({"paired_game_seeds": n, "partial": n < 200, "events": len(rows)}))


if __name__ == "__main__":
    main()
