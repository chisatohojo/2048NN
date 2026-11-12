"""Reproduce fixed Phase 6.5 paired and clustered statistics from saved logs."""

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path("runs/phase65-independent")
PLAN = Path("configs/phase65-preregistration.json")
OUT = Path("artifacts/phase65")


def wilson(success, n):
    z = 1.959963984540054
    p = success / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [
        0.0 if success == 0 else max(0.0, center - half),
        1.0 if success == n else min(1.0, center + half),
    ]


def model_interval(values):
    arr = np.asarray(values, dtype=float)
    mean = float(arr.mean())
    sd = float(arr.std(ddof=1))
    margin = 2.776445105197794 * sd / math.sqrt(5)
    return {"mean": mean, "sd": sd, "ci95_t_df4": [mean - margin, mean + margin]}


def bootstrap(values, rng, samples):
    values = np.asarray(values, dtype=float)
    n = len(values)
    draws = np.empty(samples, dtype=float)
    for start in range(0, samples, 100):
        size = min(100, samples - start)
        draws[start : start + size] = values[rng.integers(n, size=(size, n))].mean(axis=1)
    return {
        "mean": float(values.mean()),
        "ci95_percentile": np.quantile(draws, [0.025, 0.975]).tolist(),
        "n_seed_clusters": n,
        "resamples": samples,
    }


def save_or_verify(path, text):
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise ValueError(f"Existing result differs: {path}")
    else:
        with path.open("x", encoding="utf-8", newline="\n") as out:
            out.write(text)


def graph(conditions):
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="800" height="360" viewBox="0 0 800 360">',
        '<rect width="800" height="360" fill="white"/>',
        '<text x="24" y="32" font-family="sans-serif" font-size="19">Phase 6.5: independent evaluation</text>',  # noqa: E501
        '<text x="175" y="60" font-family="sans-serif" font-size="12">Achievement rate (0–100%)</text>',  # noqa: E501
    ]
    for j, metric in enumerate(("rate2048", "rate4096", "rate8192")):
        y = 88 + j * 85
        lines.append(
            f'<text x="24" y="{y + 20}" font-family="sans-serif" font-size="15">{metric[4:]}</text>'
        )
        for k, (condition, color) in enumerate((("A", "#4972a8"), ("B", "#ce7b19"))):
            value = conditions[condition][metric]
            yy = y + k * 27
            lines.append(
                f'<text x="130" y="{yy + 15}" font-family="sans-serif" font-size="13">{condition}</text>'  # noqa: E501
            )
            lines.append(
                f'<rect x="175" y="{yy}" width="{max(0.4, value * 500):.2f}" height="19" fill="{color}"/>'  # noqa: E501
            )
            lines.append(
                f'<text x="{185 + value * 500:.2f}" y="{yy + 15}" font-family="sans-serif" font-size="13">{value * 100:.2f}%</text>'  # noqa: E501
            )
    lines.append(
        '<text x="24" y="346" font-family="sans-serif" font-size="12">Same 1,000 game seeds per model; A: one move, B: two-move expectimax.</text></svg>'  # noqa: E501
    )
    return "\n".join(lines) + "\n"


def main():
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    rows = {}
    for i in range(5):
        for c in "AB":
            path = ROOT / f"{c}-{i}.jsonl"
            rows[i, c] = (
                [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
                if path.exists()
                else []
            )
            for j, r in enumerate(rows[i, c]):
                if (
                    j >= len(plan["seeds"])
                    or r["seed"] != plan["seeds"][j]
                    or r["model"] != i
                    or r["condition"] != c
                    or r["rank"] != j * 10 + i * 2 + (c == "B")
                ):
                    raise ValueError("Invalid evaluation row")
    n = min(len(x) for x in rows.values())
    if n < 2:
        raise ValueError("Too few complete paired game seed clusters")
    rng = np.random.default_rng(plan["statistics"]["bootstrap_seed"])
    result = {
        "planned_game_seed_count": len(plan["seeds"]),
        "complete_paired_seed_count": n,
        "complete_games": n * 10,
        "partial": n < len(plan["seeds"]),
        "excluded_incomplete_rows": sum(len(x) - n for x in rows.values()),
        "conditions": {},
        "comparisons": {},
        "raw_sha256": {},
        "interpretation": "Model and game seed intervals are conditional and not joint.",
    }
    for c in "AB":
        models = [rows[i, c][:n] for i in range(5)]
        flat = [r for model in models for r in model]
        secs = sum(r["seconds"] for r in flat)
        condition = {
            "games": len(flat),
            "mean_score": float(np.mean([r["score"] for r in flat])),
            "median_score": float(np.median([r["score"] for r in flat])),
            "mean_steps": float(np.mean([r["steps"] for r in flat])),
            "max_tile_counts": dict(
                sorted(Counter(str(r["max_tile"]) for r in flat).items(), key=lambda x: int(x[0]))
            ),
            "truncated": sum(r["truncated"] for r in flat),
            "seconds": secs,
            "ms_per_move": secs * 1000 / sum(r["steps"] for r in flat),
            "nodes_per_move": sum(r["nodes"] for r in flat) / sum(r["steps"] for r in flat),
            "peak_rss_bytes": max(r["rss_bytes"] for r in flat),
        }
        for tile in (2048, 4096, 8192, 16384):
            a = np.array([[int(r["max_tile"] >= tile) for r in model] for model in models])
            counts = a.sum(axis=1)
            condition[f"rate{tile}"] = float(a.mean())
            condition[f"count{tile}"] = int(a.sum())
            condition[f"per_model{tile}"] = [
                {"successes": int(x), "games": n, "rate": int(x) / n, "wilson95": wilson(int(x), n)}
                for x in counts
            ]
            condition[f"model_interval{tile}"] = model_interval(a.mean(axis=1))
            if counts.sum() == 0:
                condition[f"game_seed_interval{tile}"] = {
                    "mean": 0.0,
                    "zero_success_upper95_any_model": 1 - 0.05 ** (1 / n),
                    "n_seed_clusters": n,
                }
            else:
                condition[f"game_seed_interval{tile}"] = bootstrap(
                    a.mean(axis=0), rng, plan["statistics"]["bootstrap_resamples"]
                )
        result["conditions"][c] = condition
        for i in range(5):
            p = ROOT / f"{c}-{i}.jsonl"
            result["raw_sha256"][str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    for tile in (4096, 8192):
        a = np.array([[int(r["max_tile"] >= tile) for r in rows[i, "A"][:n]] for i in range(5)])
        b = np.array([[int(r["max_tile"] >= tile) for r in rows[i, "B"][:n]] for i in range(5)])
        delta = b - a
        comparison = {
            "model_seed": model_interval(delta.mean(axis=1)),
            "per_model_difference": delta.mean(axis=1).tolist(),
        }
        if not np.any(a) and not np.any(b):
            comparison["game_seed"] = {
                "mean": 0.0,
                "ci95_percentile": None,
                "reason": "No successes in either condition",
            }
        else:
            comparison["game_seed"] = bootstrap(
                delta.mean(axis=0), rng, plan["statistics"]["bootstrap_resamples"]
            )
        result["comparisons"][f"B-A-{tile}"] = comparison
    OUT.mkdir(parents=True, exist_ok=True)
    save_or_verify(OUT / "analysis.json", json.dumps(result, indent=2, allow_nan=False) + "\n")
    save_or_verify(OUT / "rates.svg", graph(result["conditions"]))
    print(
        json.dumps(
            {
                "paired_seed_count": n,
                "partial": result["partial"],
                "4096": result["comparisons"]["B-A-4096"],
                "8192": result["comparisons"]["B-A-8192"],
            }
        )
    )


if __name__ == "__main__":
    main()
