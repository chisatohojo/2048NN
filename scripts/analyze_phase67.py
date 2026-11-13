"""Analyze Phase 6.7 saved trajectories and matched game-seed outcomes."""

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path("runs/phase67-main")
PLAN = Path("configs/phase67-preregistration.json")
OUT = Path("artifacts/phase67/analysis.json")


def interval(values):
    x = np.asarray(values, dtype=float)
    mean = float(x.mean())
    sd = float(x.std(ddof=1))
    w = 3.960786482770179 * sd / math.sqrt(5)
    return {"mean": mean, "sd": sd, "bonferroni_3_ci95": [mean - w, mean + w]}


def bootstrap(values, rng):
    x = np.asarray(values, dtype=float)
    draw = np.empty(3000)
    for i in range(0, 3000, 100):
        draw[i : i + 100] = x[rng.integers(len(x), size=(100, len(x)))].mean(axis=1)
    return {
        "mean": float(x.mean()),
        "bonferroni_3_percentile_ci95": np.quantile(draw, [0.05 / 6, 1 - 0.05 / 6]).tolist(),
        "n_game_seeds": len(x),
    }


def merge_summaries(rows):
    out = {"steps": 0, "agreement": 0, "regret_sum": 0.0, "regret_1024": 0, "groups": {}}
    for row in rows:
        s = row["summary"]
        for k in ("steps", "agreement", "regret_1024"):
            out[k] += s[k]
        out["regret_sum"] += s["regret_sum"]
        for name, group in s["groups"].items():
            target = out["groups"].setdefault(name, {})
            for key, val in group.items():
                bucket = target.setdefault(
                    key,
                    {"n": 0, "mismatch": 0, "regret_sum": 0.0, "regret_1024": 0, "best_q_sum": 0.0},
                )
                for k in bucket:
                    bucket[k] += val[k]
    if out["steps"]:
        out["agreement_rate"] = out["agreement"] / out["steps"]
        out["mean_regret"] = out["regret_sum"] / out["steps"]
        out["regret_1024_rate"] = out["regret_1024"] / out["steps"]
    else:
        out["agreement_rate"] = out["mean_regret"] = out["regret_1024_rate"] = None
    return out


def main():
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    rows = [json.loads(s) for s in (ROOT / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    events = {r["id"]: r for r in rows}
    if len(events) != len(rows):
        raise ValueError("Duplicate event")
    output = {
        "audit": json.loads(Path("artifacts/phase67/audit.json").read_text(encoding="utf-8")),
        "diagnostics": {},
        "dagger": {},
        "evaluation": {},
        "comparisons": {},
        "partial": False,
        "event_count": len(rows),
        "elapsed": max((r["elapsed"] for r in rows), default=0),
        "peak_rss": max((r["rss_bytes"] for r in rows), default=0),
        "notes": [
            "teacher Q regret compares actions on each policy's own visited states",
            "model-seed and game-seed intervals are separate, not joint",
        ],
    }
    for phase in ("teacher-validation", "diagnostic"):
        for c in "UC":
            group = [r for r in rows if r["phase"] == phase and r["condition"] == c]
            output["diagnostics"][f"{phase}/{c}"] = {
                "games": len(group),
                "summary": merge_summaries(group),
                "game_over_only": merge_summaries([x for x in group if x["game_over"]]),
                "mean_game_score": float(np.mean([x["score"] for x in group]))
                if phase == "diagnostic" and group
                else None,
            }
    for i in range(5):
        for round_index in (1, 2):
            group = [
                r
                for r in rows
                if r["phase"] == "dagger-data" and r["model"] == i and r["round"] == round_index
            ]
            event = events.get(f"dagger-train/{i}/{round_index}")
            output["dagger"][f"{i}/{round_index}"] = {
                "games": len(group),
                "steps": sum(r["steps"] for r in group),
                "summary": merge_summaries(group),
                "training": {k: event[k] for k in ("sha256", "history", "new_games", "seconds")}
                if event
                else None,
            }
    n = 0
    for j in range(plan["evaluation"]["games_per_model"]):
        if not all(f"evaluation/{j}/{i}/{c}" in events for i in range(5) for c in "ABCDU"):
            break
        n += 1
    output["paired_seeds"] = n
    output["partial"] = n < plan["evaluation"]["games_per_model"]
    rng = np.random.default_rng(86000000000000)
    if n:
        table = {
            c: [[events[f"evaluation/{j}/{i}/{c}"] for j in range(n)] for i in range(5)]
            for c in "ABCDU"
        }
        for c in "ABCDU":
            models = table[c]
            flat = [r for group in models for r in group]
            steps = sum(r["steps"] for r in flat)
            merged = merge_summaries(flat)
            metrics = {
                "games": len(flat),
                "mean_score": float(np.mean([r["score"] for r in flat])),
                "median_score": float(np.median([r["score"] for r in flat])),
                "mean_steps": steps / len(flat),
                "ms_per_move": sum(r["inference_seconds"] for r in flat) * 1000 / steps,
                "truncated": sum(r["truncated"] for r in flat),
                "summary": merged,
                "game_over_only": merge_summaries([r for r in flat if r["game_over"]]),
            }
            for tile in (2048, 4096, 8192):
                a = np.array([[int(r["max_tile"] >= tile) for r in model] for model in models])
                metrics[f"rate{tile}"] = float(a.mean())
                metrics[f"count{tile}"] = int(a.sum())
                metrics[f"per_model{tile}"] = a.mean(axis=1).tolist()
                if a.sum() == 0:
                    metrics[f"zero_success_upper95_{tile}"] = 1 - 0.05 ** (1 / n)
            output["evaluation"][c] = metrics
        for tile in (2048, 4096, 8192):
            m = {
                c: np.array([[int(r["max_tile"] >= tile) for r in model] for model in table[c]])
                for c in "ABCDU"
            }
            for lhs, rhs in (("D", "C"), ("C", "U"), ("B", "A")):
                delta = m[lhs] - m[rhs]
                result = {
                    "per_model": delta.mean(axis=1).tolist(),
                    "model_seed": interval(delta.mean(axis=1)),
                }
                result["game_seed"] = (
                    bootstrap(delta.mean(axis=0), rng)
                    if np.any(m[lhs]) or np.any(m[rhs])
                    else {"ci": None, "reason": "no successes"}
                )
                output["comparisons"][f"{lhs}-{rhs}/{tile}"] = result
    payload = json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if OUT.exists():
        if OUT.read_text(encoding="utf-8") != payload:
            raise ValueError("Existing analysis differs")
        print("Existing analysis verified")
    else:
        with OUT.open("x", encoding="utf-8", newline="\n") as f:
            f.write(payload)
        print("Analysis saved")
    print(json.dumps({"paired_seeds": n, "partial": output["partial"], "events": len(rows)}))


if __name__ == "__main__":
    main()
