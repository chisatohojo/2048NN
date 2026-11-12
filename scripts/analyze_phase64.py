"""Analyze stored Phase 6.4 logs without replaying any games."""

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path("runs/phase64-main")
PLAN = Path("configs/phase64-plan.json")
OUT = Path("artifacts/phase64/analysis.json")


def interval(values, critical):
    values = np.asarray(values, dtype=np.float64)
    mean = float(values.mean())
    sd = float(values.std(ddof=1))
    width = critical * sd / math.sqrt(len(values))
    return {"mean": mean, "sd": sd, "n": len(values), "ci95": [mean - width, mean + width]}


def main():
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    all_rows = {}
    for c in "AB":
        for i in range(5):
            for label in ("continue", "2048"):
                file = ROOT / f"{c}-{i}-{label}.jsonl"
                rows = [json.loads(x) for x in file.read_text(encoding="utf-8").splitlines()]
                if len(rows) != plan["games_per_model"]:
                    raise ValueError("Incomplete evaluation")
                for j, row in enumerate(rows):
                    if (
                        row["seed"] != plan["report_seed_start"] + j
                        or row["model"] != i
                        or row["condition"] != c
                        or row["goal"] != label
                    ):
                        raise ValueError("Invalid or duplicated row")
                all_rows[c, i, label] = rows
    output = {
        "metrics": {},
        "primary": {},
        "upper8192": {},
        "interpretation": "model and game seed intervals are conditional, not a joint interval",
    }
    for label in ("continue", "2048"):
        for c in "AB":
            model_rows = [all_rows[c, i, label] for i in range(5)]
            rows = [r for model in model_rows for r in model]
            after = [r["steps"] - r["first4096"] for r in rows if r["first4096"] > 0]
            seconds = sum(r["seconds"] for r in rows)
            output["metrics"][c + "/" + label] = {
                "games": len(rows),
                "rate2048": sum(r["first2048"] > 0 for r in rows) / len(rows),
                "rate4096": sum(r["first4096"] > 0 for r in rows) / len(rows),
                "rate8192": sum(r["first8192"] > 0 for r in rows) / len(rows),
                "mean_score": float(np.mean([r["score"] for r in rows])),
                "median_score": float(np.median([r["score"] for r in rows])),
                "mean_steps": float(np.mean([r["steps"] for r in rows])),
                "survival_after4096_mean": float(np.mean(after)) if after else None,
                "survival_after4096_median": float(np.median(after)) if after else None,
                "truncated": sum(r["truncated"] for r in rows),
                "game_over": sum(r["game_over"] for r in rows),
                "seconds": seconds,
                "ms_per_move": seconds * 1000 / sum(r["steps"] for r in rows),
                "nodes_per_move": sum(r["nodes"] for r in rows) / sum(r["steps"] for r in rows),
                "rss_peak_observed": max(r["rss_bytes"] for r in rows),
                "per_model_4096": [
                    sum(r["first4096"] > 0 for r in model) / len(model) for model in model_rows
                ],
            }
            if label == "continue":
                clusters = sum(
                    any(all_rows[c, i, label][j]["first8192"] > 0 for i in range(5))
                    for j in range(plan["games_per_model"])
                )
                output["upper8192"][c] = {
                    "successful_game_seed_clusters": clusters,
                    "total_clusters": plan["games_per_model"],
                    "upper95_bonferroni_two_conditions": 1
                    - (0.05 / 2) ** (1 / plan["games_per_model"])
                    if clusters == 0
                    else None,
                }
    model_deltas = []
    for i in range(5):
        model_deltas.append(
            sum(r["first4096"] > 0 for r in all_rows["B", i, "continue"]) / 100
            - sum(r["first4096"] > 0 for r in all_rows["A", i, "continue"]) / 100
        )
    game_deltas = []
    for j in range(100):
        game_deltas.append(
            sum(
                int(all_rows["B", i, "continue"][j]["first4096"] > 0)
                - int(all_rows["A", i, "continue"][j]["first4096"] > 0)
                for i in range(5)
            )
            / 5
        )
    output["primary"] = {
        "B_minus_A_4096_model_seed": interval(model_deltas, plan["t_df4_95"]),
        "B_minus_A_4096_game_seed": interval(game_deltas, plan["t_df99_95"]),
        "per_model_difference": model_deltas,
    }
    if OUT.exists():
        if json.loads(OUT.read_text(encoding="utf-8")) != output:
            raise ValueError("Existing analysis differs")
        print("Existing analysis verified")
    else:
        with OUT.open("x", encoding="utf-8") as out:
            json.dump(output, out, indent=2, allow_nan=False)
            out.write("\n")
        print("Analysis saved")


if __name__ == "__main__":
    main()
