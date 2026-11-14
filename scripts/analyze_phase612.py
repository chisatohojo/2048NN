"""Reproduce preregistered independent B/C results from completed records."""

import json
from pathlib import Path

import numpy as np

from scripts.analyze_phase68_portable import StudentT

ROOT = Path("runs/phase612-independent")


def t_interval(values):
    x = np.asarray(values, dtype=float)
    mean = float(x.mean())
    width = StudentT.ppf(0.975, 4) * float(x.std(ddof=1)) / np.sqrt(5)
    return [mean - width, mean + width]


def bootstrap(values, rng):
    x = np.asarray(values, dtype=float)
    draws = np.empty(5000)
    for i in range(0, 5000, 100):
        draws[i : i + 100] = x[rng.integers(len(x), size=(100, len(x)))].mean(axis=1)
    return np.quantile(draws, [0.025, 0.975]).tolist()


def main():
    plan = json.loads(Path("configs/phase612-preregistration.json").read_text())
    rows = [json.loads(line) for line in (ROOT / "events.jsonl").read_text().splitlines()]
    events = {r["id"]: r for r in rows}
    if len(events) != len(rows):
        raise ValueError("Duplicate event")
    n = 0
    for j in range(len(plan["evaluation_seeds"])):
        if not all(f"{j}/{i}/{c}" in events for i in range(5) for c in "BC"):
            break
        n += 1
    if not n:
        raise ValueError("No complete matched seed block")
    tables = {c: [[events[f"{j}/{i}/{c}"] for j in range(n)] for i in range(5)] for c in "BC"}
    out = {
        "matched_seed_count": n,
        "partial": n != len(plan["evaluation_seeds"]),
        "event_count": len(rows),
        "conditions": {},
        "comparisons": {},
        "elapsed": max(r["elapsed"] for r in rows),
        "peak_rss": max(r["rss"] for r in rows),
    }
    outcomes = {}
    rng = np.random.default_rng(plan["bootstrap_seed"])
    for c in "BC":
        group = tables[c]
        flat = sum(group, [])
        moves = sum(x["steps"] for x in flat)
        trig = sum(x["triggers"] for x in flat)
        aborts = sum(x["aborts"] for x in flat)
        stats = {
            "games": len(flat),
            "mean_score": float(np.mean([x["score"] for x in flat])),
            "median_score": float(np.median([x["score"] for x in flat])),
            "mean_steps": moves / len(flat),
            "inference_seconds": sum(x["inference_seconds"] for x in flat),
            "seconds_per_game": float(np.mean([x["inference_seconds"] for x in flat])),
            "ms_per_move": sum(x["inference_seconds"] for x in flat) * 1000 / moves,
            "nodes_per_move": sum(x["nodes"] for x in flat) / moves,
            "truncated": sum(x["truncated"] for x in flat),
            "triggers": trig,
            "trigger_rate": trig / moves,
            "fallbacks": aborts,
            "fallback_rate_per_trigger": aborts / trig if trig else None,
            "max_nodes": max((x["max_nodes"] or 0) for x in flat),
            "max_tile_distribution": {
                str(t): sum(x["max_tile"] == t for x in flat)
                for t in sorted({x["max_tile"] for x in flat})
            },
        }
        for tile in (2048, 4096, 8192, 16384):
            x = np.array([[int(v["max_tile"] >= tile) for v in model] for model in group])
            outcomes[(c, tile)] = x
            stats[str(tile)] = {
                "rate": float(x.mean()),
                "count": int(x.sum()),
                "per_model": x.mean(axis=1).tolist(),
                "model_ci95": t_interval(x.mean(axis=1)),
                "game_seed_bootstrap_ci95": bootstrap(x.mean(axis=0), rng),
            }
            if x.sum() == 0:
                stats[str(tile)]["zero_seed_upper95"] = 1 - 0.05 ** (1 / n)
        out["conditions"][c] = stats
    for tile in (2048, 4096, 8192):
        diff = outcomes[("C", tile)] - outcomes[("B", tile)]
        per = diff.mean(axis=1)
        out["comparisons"][f"C-B/{tile}"] = {
            "mean": float(per.mean()),
            "per_model": per.tolist(),
            "model_ci95": t_interval(per),
            "game_seed_bootstrap_ci95": bootstrap(diff.mean(axis=0), rng),
            "confirmatory": tile == 4096,
        }
    b, c = out["conditions"]["B"], out["conditions"]["C"]
    ratio = c["ms_per_move"] / b["ms_per_move"]
    extra_wins = c["4096"]["count"] - b["4096"]["count"]
    extra_seconds = c["inference_seconds"] - b["inference_seconds"]
    complete = not out["partial"]
    stable = not (ROOT / "active-game.json").exists() and c["max_nodes"] <= plan["budget"]
    ci = out["comparisons"]["C-B/4096"]["model_ci95"]
    estimate = out["comparisons"]["C-B/4096"]["mean"]
    if complete and stable and ci[0] > 0 and estimate >= 0.03 and ratio <= 4:
        decision = "GO candidate"
    elif complete and (not stable or ratio > 4 or estimate <= 0 or ci[1] <= 0):
        decision = "NO-GO candidate"
    else:
        decision = "HOLD"
    out["decision"] = {
        "classification": decision,
        "complete": complete,
        "stable": stable,
        "time_ratio_C_over_B": ratio,
        "minimum_model_ci_exceeds_zero": ci[0] > 0,
        "mean_at_least_3pp": estimate >= 0.03,
        "time_ratio_at_most_four": ratio <= 4,
        "extra_4096_successes": extra_wins,
        "extra_inference_seconds": extra_seconds,
        "extra_seconds_per_net_additional_success": extra_seconds / extra_wins
        if extra_wins > 0
        else None,
        "note": "Cost per net extra success is descriptive for the fixed games, not causal.",
    }
    out["notes"] = [
        "Only C-B/4096 is confirmatory. Other metrics and comparisons are secondary/exploratory.",
        "Model-level and game-seed-cluster intervals are distinct and not joint.",
        "Shared seed does not force the same trajectory after policies choose different actions.",
    ]
    target = Path("artifacts/phase612/analysis.json")
    payload = json.dumps(out, indent=2, allow_nan=False) + "\n"
    if target.exists() and target.read_text() != payload:
        raise ValueError("Existing analysis differs")
    if not target.exists():
        target.write_text(payload, encoding="utf-8")
    print(json.dumps({"matched_seed_count": n, "partial": out["partial"], "decision": decision}))


if __name__ == "__main__":
    main()
