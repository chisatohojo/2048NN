"""Analyze saved Phase 6.1 games, retaining seed units and source provenance."""

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path("runs/phase61-main")
OUT = Path("artifacts/phase61/analysis-v2.json")


def ci(values, critical):
    v = np.asarray(values, dtype=float)
    mean = float(np.mean(v))
    margin = float(critical * np.std(v, ddof=1) / math.sqrt(len(v)))
    return {
        "mean": mean,
        "interval_95": [mean - margin, mean + margin],
        "sample_sd": float(np.std(v, ddof=1)),
        "n": len(v),
        "values": v.tolist(),
    }


def report_rows(condition, index, goal):
    files = list(ROOT.glob(f"report-{condition}-{index}-{goal}-*.jsonl"))
    if len(files) != 1:
        raise ValueError("Expected exactly one completed report file")
    rows = [json.loads(line) for line in files[0].read_text(encoding="utf-8").splitlines()]
    if len(rows) != 200 or [r["seed"] for r in rows] != list(
        range(10_700_000_000_000, 10_700_000_000_200)
    ):
        raise ValueError("Unexpected game seed set")
    return rows


def main():
    s = json.loads(Path("artifacts/phase61/summary.json").read_text(encoding="utf-8"))
    report = s["report"]
    result = {
        "conditions": {},
        "training_seed_intervals": {},
        "game_seed_intervals": {},
        "training": {},
        "source_sha256": s["sources"],
        "audit": s["audit"],
    }
    for goal in ("continue", "2048"):
        all_rows = {c: [report_rows(c, i, goal) for i in range(5)] for c in ("initial", "A", "B")}
        for condition in all_rows:
            flat = [x for rows in all_rows[condition] for x in rows]
            result["conditions"][f"{condition}/{goal}"] = {
                "games": len(flat),
                "mean_score": float(np.mean([x["score"] for x in flat])),
                "median_score": float(np.median([x["score"] for x in flat])),
                "mean_steps": float(np.mean([x["steps"] for x in flat])),
                "rate2048": sum(x["max_tile"] >= 2048 for x in flat) / len(flat),
                "rate4096": sum(x["max_tile"] >= 4096 for x in flat) / len(flat),
                "rate8192": sum(x["max_tile"] >= 8192 for x in flat) / len(flat),
                "max_tile_counts": {
                    str(k): v for k, v in sorted(Counter(x["max_tile"] for x in flat).items())
                },
                "truncated": sum(x["truncated"] for x in flat),
                "per_model": [report[f"{condition}/{i}/{goal}"] for i in range(5)],
            }
        for metric, threshold in (("2048", 2048), ("4096", 4096), ("8192", 8192)):
            for left, right in (("B", "A"), ("A", "initial"), ("B", "initial")):
                model_values = [
                    sum(r["max_tile"] >= threshold for r in all_rows[left][i]) / 200
                    - sum(r["max_tile"] >= threshold for r in all_rows[right][i]) / 200
                    for i in range(5)
                ]
                game_values = [
                    sum(
                        (all_rows[left][i][j]["max_tile"] >= threshold)
                        - (all_rows[right][i][j]["max_tile"] >= threshold)
                        for i in range(5)
                    )
                    / 5
                    for j in range(200)
                ]
                key = f"{goal}/{metric}/{left}-{right}"
                result["training_seed_intervals"][key] = ci(model_values, 2.7764451051977987)
                r = ci(game_values, 1.971956544249395)
                del r["values"]
                result["game_seed_intervals"][key] = r
                if not any(
                    x["max_tile"] >= threshold for rows in all_rows[left] for x in rows
                ) and not any(x["max_tile"] >= threshold for rows in all_rows[right] for x in rows):
                    reason = (
                        "No observed successes in either condition; t intervals are uninformative."
                    )
                    if goal == "2048" and threshold > 2048:
                        reason = "This threshold is impossible under the 2048 stopping condition."
                    result["training_seed_intervals"][key]["interval_95"] = None
                    result["training_seed_intervals"][key]["reason"] = reason
                    result["game_seed_intervals"][key]["interval_95"] = None
                    result["game_seed_intervals"][key]["reason"] = reason
    journal = [
        json.loads(x) for x in (ROOT / "training.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    if len(journal) != 30000 or sum(x["steps"] for x in journal) != s["training_steps_executed"]:
        raise ValueError("Unexpected training journal count")
    for i in range(5):
        for c in ("A", "B"):
            rows = [x for x in journal if x["model"] == i and x["condition"] == c]
            if len(rows) != 3000 or len({x["game_index"] for x in rows}) != 3000:
                raise ValueError("Repeated or missing training episode")
            cp = ROOT / f"model-{i}" / c / "checkpoint-003000.npz"
            result["training"][f"{i}/{c}"] = {
                "games": len(rows),
                "steps": sum(x["steps"] for x in rows),
                "updates": sum(x["steps"] for x in rows),
                "training_seconds": sum(x["seconds"] for x in rows),
                "reached2048": sum(x["first2048"] >= 0 for x in rows),
                "reached4096": sum(x["first4096"] >= 0 for x in rows),
                "reached8192": sum(x["first8192"] >= 0 for x in rows),
                "game_score_sum": sum(x["score"] for x in rows),
                "learning_reward_sum": sum(x["learning_reward"] for x in rows),
                "checkpoint_bytes": cp.stat().st_size,
                "checkpoint_sha256": hashlib.sha256(cp.read_bytes()).hexdigest(),
            }
    for x in s["sources"].values():
        if hashlib.sha256(Path(x["path"]).read_bytes()).hexdigest() != x["sha256"]:
            raise ValueError("Source checkpoint changed")
    if OUT.exists():
        if json.loads(OUT.read_text(encoding="utf-8")) != result:
            raise ValueError("Existing analysis differs; not overwriting")
        print("Existing analysis verified")
    else:
        with OUT.open("x", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write("\n")
        print("Analysis saved:", OUT)


if __name__ == "__main__":
    main()
