"""Aggregate saved Phase 6 development logs and replay baseline diagnostics."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from learning_2048_phase4.protocol import load
from learning_2048_phase6.diagnostics import before_milestones

ROOT = Path("runs/phase6-main")
OUT = Path("artifacts/phase6")


def read_rows(pattern):
    matches = list(ROOT.glob(pattern))
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one matching completed report log: {pattern}")
    with matches[0].open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    if len(rows) != 100 or [x["seed"] for x in rows] != list(
        range(8_400_000_000_000, 8_400_000_000_100)
    ):
        raise ValueError("Unexpected report seed/count")
    return rows


def ci(values):
    v = np.asarray(values, dtype=float)
    if len(v) != 5:
        raise ValueError("The fixed five-pair t interval requires five values")
    mean = float(np.mean(v))
    margin = float(2.7764451051977987 * np.std(v, ddof=1) / math.sqrt(len(v)))
    return {
        "mean": mean,
        "interval_95": [mean - margin, mean + margin],
        "sample_sd": float(np.std(v, ddof=1)),
        "n": len(v),
        "values": v.tolist(),
    }


def main():
    out = OUT / "analysis.json"
    s = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    report = s["report"]
    result = {
        "comparisons": {},
        "training": {},
        "baseline_before_milestones": {},
        "report_seed_start": s["plan"]["report_seed_start"],
    }
    for goal in ("continue", "2048"):
        for metric in ("reached_2048", "reached_4096", "reached_8192", "mean_score", "mean_steps"):
            for left, right in (("B", "A"), ("C", "A"), ("C", "B")):
                values = [
                    report[f"{left}/{i}/{goal}"][metric] - report[f"{right}/{i}/{goal}"][metric]
                    for i in range(5)
                ]
                result["comparisons"][f"{goal}/{metric}/{left}-{right}"] = ci(values)
    journal = [
        json.loads(x) for x in (ROOT / "training.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    if len(journal) != s["training_games_executed"] or len(journal) != 20000:
        raise ValueError("Unexpected total training count")
    for i in range(5):
        for condition in ("B", "C"):
            records = [r for r in journal if r["model"] == i and r["condition"] == condition]
            if len(records) != 2000 or len({r["game_index"] for r in records}) != 2000:
                raise ValueError("Unexpected repeated or missing training games")
            checkpoint = ROOT / f"model-{i}" / condition / "checkpoint-002000.npz"
            result["training"][f"{i}/{condition}"] = {
                "games": len(records),
                "steps": sum(r["steps"] for r in records),
                "updates": sum(r["steps"] for r in records),
                "training_seconds": sum(r["seconds"] for r in records),
                "game_score_sum": sum(r["score"] for r in records),
                "learning_reward_sum": sum(r["learning_reward"] for r in records),
                "bonus2048_sum": sum(r["bonus2048"] for r in records),
                "bonus4096_sum": sum(r["bonus4096"] for r in records),
                "reached2048": sum(r["first2048"] >= 0 for r in records),
                "reached4096": sum(r["first4096"] >= 0 for r in records),
                "checkpoint_bytes": checkpoint.stat().st_size,
                "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            }
    b2048, b4096 = [], []
    for i in range(10):
        w = load("B", i).weights.copy()
        for row in read_rows(f"report-A-{i}-continue-*.jsonl"):
            x = before_milestones(w, row["seed"])
            if any(x[k] != row[k] for k in ("score", "max_tile", "steps")):
                raise AssertionError("Diagnostic trajectory differs from recorded result")
            if x["before2048"][0] >= 0:
                b2048.append(x["before2048"])
            if x["before4096"][0] >= 0:
                b4096.append(x["before4096"])
    for name, rows in (("2048", b2048), ("4096", b4096)):
        result["baseline_before_milestones"][name] = {
            "samples": len(rows),
            "columns": ["empty_cells", "1024_count", "2048_count", "max_position"],
            "mean_empty_cells": float(np.mean([r[0] for r in rows])) if rows else None,
            "empty_cells": [r[0] for r in rows] if len(rows) <= 20 else None,
            "max_position_counts": {str(i): sum(r[3] == i for r in rows) for i in range(16)},
        }
    for info in s["source_models"].values():
        if hashlib.sha256(Path(info["path"]).read_bytes()).hexdigest() != info["sha256"]:
            raise RuntimeError("Source model changed")
    if out.exists():
        if json.loads(out.read_text(encoding="utf-8")) != result:
            raise ValueError("Existing analysis differs; refusing to overwrite")
        print("Verified existing analysis:", out)
    else:
        with out.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        print("Saved:", out, "diagnostic samples:", len(b2048), len(b4096))


if __name__ == "__main__":
    main()
