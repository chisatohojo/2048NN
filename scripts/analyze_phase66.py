"""Aggregate saved Phase 6.6 records without running games or training."""

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path("runs/phase66-main")
PLAN = Path("configs/phase66-plan.json")
OUT = Path("artifacts/phase66/analysis.json")


def model_interval(values):
    x = np.asarray(values, dtype=np.float64)
    mean = float(x.mean())
    sd = float(x.std(ddof=1))
    width = 3.960786482770179 * sd / math.sqrt(5)
    return {"mean": mean, "sd": sd, "bonferroni_3_ci95": [mean - width, mean + width], "n": 5}


def game_interval(values, rng, resamples):
    x = np.asarray(values, dtype=np.float64)
    draws = np.empty(resamples)
    for start in range(0, resamples, 100):
        n = min(100, resamples - start)
        draws[start : start + n] = x[rng.integers(len(x), size=(n, len(x)))].mean(axis=1)
    return {
        "mean": float(x.mean()),
        "bonferroni_3_percentile_ci95": np.quantile(draws, [0.05 / 6, 1 - 0.05 / 6]).tolist(),
        "n_game_seeds": len(x),
        "resamples": resamples,
    }


def main():
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    events = [
        json.loads(line)
        for line in (ROOT / "events.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    byid = {x["id"]: x for x in events}
    if len(byid) != len(events):
        raise ValueError("Duplicate event")
    output = {
        "dataset": {},
        "students": {},
        "conditions": {},
        "comparisons": {},
        "diagnostic": {},
        "partial": False,
        "notes": [
            "model and game-seed intervals are conditional, not joint",
            "C agreement is teacher action on C-visited states; "
            "it is not teacher-on-policy agreement",
        ],
    }
    for i in range(5):
        for split in ("train", "validation"):
            rows = [
                x
                for x in events
                if x["phase"] == "data" and x["model"] == i and x["split"] == split
            ]
            steps = sum(x["steps"] for x in rows)
            output["dataset"][f"{i}/{split}"] = {
                "games": len(rows),
                "steps": steps,
                "board2048": sum(x["board2048"] for x in rows),
                "board4096": sum(x["board4096"] for x in rows),
                "board8192": sum(x["board8192"] for x in rows),
                "bytes": sum(x["bytes"] for x in rows),
                "seconds": sum(x["seconds"] for x in rows),
            }
        event = byid.get(f"student/{i}")
        if event:
            output["students"][str(i)] = {
                k: event[k] for k in ("sha256", "history", "seconds", "bytes", "data_sha256")
            }
    n = 0
    for j in range(plan["evaluation"]["games_per_model"]):
        if not all(f"eval/{j}/{i}/{c}" in byid for i in range(5) for c in "ABC"):
            break
        n += 1
    output["paired_evaluation_seeds"] = n
    output["partial"] = n < plan["evaluation"]["games_per_model"]
    rng = np.random.default_rng(76000000000000)
    if n:
        table = {
            c: [[byid[f"eval/{j}/{i}/{c}"] for j in range(n)] for i in range(5)] for c in "ABC"
        }
        for c in "ABC":
            models = table[c]
            flat = [r for model in models for r in model]
            steps = sum(r["steps"] for r in flat)
            d = {
                "games": len(flat),
                "mean_score": float(np.mean([r["score"] for r in flat])),
                "median_score": float(np.median([r["score"] for r in flat])),
                "mean_steps": steps / len(flat),
                "truncated": sum(r["truncated"] for r in flat),
                "max_tile_counts": dict(
                    sorted(
                        Counter(str(r["max_tile"]) for r in flat).items(), key=lambda a: int(a[0])
                    )
                ),
                "ms_per_move": sum(r["seconds"] for r in flat) * 1000 / steps,
                "game_seconds": sum(r["seconds"] for r in flat),
                "invalid_actions": sum(r["invalid_actions"] for r in flat),
                "agreement_seconds": sum(r["agreement_seconds"] for r in flat),
                "teacher_agreement": sum(r["agreement_steps"] for r in flat) / steps
                if c == "C"
                else None,
                "teacher_agreement_per_model": [
                    sum(r["agreement_steps"] for r in model) / sum(r["steps"] for r in model)
                    for model in models
                ]
                if c == "C"
                else None,
            }
            for tile in (2048, 4096, 8192, 16384):
                matrix = np.array([[int(r["max_tile"] >= tile) for r in group] for group in models])
                d[f"rate{tile}"] = float(matrix.mean())
                d[f"count{tile}"] = int(matrix.sum())
                d[f"per_model{tile}"] = matrix.mean(axis=1).tolist()
                if matrix.sum() == 0:
                    d[f"game_seed_ci{tile}"] = {
                        "zero_success_upper95_any_model": 1 - 0.05 ** (1 / n),
                        "n_game_seeds": n,
                    }
                else:
                    d[f"game_seed_ci{tile}"] = game_interval(matrix.mean(axis=0), rng, 3000)
            output["conditions"][c] = d
        for tile in (2048, 4096, 8192):
            matrices = {
                c: np.array([[int(r["max_tile"] >= tile) for r in model] for model in table[c]])
                for c in "ABC"
            }
            for lhs, rhs in (("B", "A"), ("C", "A"), ("C", "B")):
                delta = matrices[lhs] - matrices[rhs]
                entry = {
                    "per_model": delta.mean(axis=1).tolist(),
                    "model_seed": model_interval(delta.mean(axis=1)),
                }
                if not np.any(matrices[lhs]) and not np.any(matrices[rhs]):
                    entry["game_seed"] = {"ci": None, "reason": "no successes"}
                else:
                    entry["game_seed"] = game_interval(delta.mean(axis=0), rng, 3000)
                output["comparisons"][f"{lhs}-{rhs}/{tile}"] = entry
    diag = [r for r in events if r["phase"] == "diagnostic"]
    reached = [r for r in diag if r["first8192"] > 0]
    output["diagnostic"] = {
        "games": len(diag),
        "planned_games": 5 * plan["diagnostic"]["games_per_model"],
        "reached8192": len(reached),
        "per_model8192": [sum(r["model"] == i for r in reached) for i in range(5)],
        "reached16384": sum(r["max_tile"] >= 16384 for r in diag),
        "first8192_steps": [r["first8192"] for r in reached],
        "empty_after8192": [r["empty_after8192"] for r in reached],
        "survival_after8192": [r["survival_after8192"] for r in reached],
        "reached_game_over": sum(r["game_over"] for r in reached),
        "reached_truncated": sum(r["truncated"] for r in reached),
        "all_game_over": sum(r["game_over"] for r in diag),
        "all_truncated": sum(r["truncated"] for r in diag),
    }
    output["elapsed_seconds"] = max((r["elapsed"] for r in events), default=0)
    output["rss_peak_observed_bytes"] = max((r["rss_bytes"] for r in events), default=0)
    output["event_count"] = len(events)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if OUT.exists():
        if OUT.read_text(encoding="utf-8") != payload:
            raise ValueError("Existing analysis differs")
        print("Analysis verified")
    else:
        with OUT.open("x", encoding="utf-8", newline="\n") as f:
            f.write(payload)
        print("Analysis saved")
    print(
        json.dumps(
            {
                "paired_seeds": n,
                "partial": output["partial"],
                "diagnostic": {
                    "games": len(diag),
                    "8192": len(reached),
                    "16384": output["diagnostic"]["reached16384"],
                },
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
