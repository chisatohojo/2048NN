"""Conditional uncertainty over common reporting game seeds, separate from training seeds."""

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path("runs/phase6-main")
OUT = Path("artifacts/phase6/game-seed-intervals.json")


def load_rows(condition, index, goal):
    matches = list(ROOT.glob(f"report-{condition}-{index}-{goal}-*.jsonl"))
    if len(matches) != 1:
        raise ValueError("Expected one complete report")
    rows = [json.loads(x) for x in matches[0].read_text(encoding="utf-8").splitlines()]
    if [x["seed"] for x in rows] != list(range(8_400_000_000_000, 8_400_000_000_100)):
        raise ValueError("Unexpected report game seeds")
    return rows


def main():
    output = {}
    for goal in ("continue", "2048"):
        rows = {c: [load_rows(c, i, goal) for i in range(5)] for c in "ABC"}
        for threshold in (2048, 4096, 8192):
            for left, right in (("B", "A"), ("C", "A"), ("C", "B")):
                differences = [
                    sum(
                        (rows[left][i][j]["max_tile"] >= threshold)
                        - (rows[right][i][j]["max_tile"] >= threshold)
                        for i in range(5)
                    )
                    / 5
                    for j in range(100)
                ]
                mean = float(np.mean(differences))
                margin = float(1.9842169515086827 * np.std(differences, ddof=1) / math.sqrt(100))
                output[f"{goal}/{threshold}/{left}-{right}"] = {
                    "mean": mean,
                    "interval_95": [mean - margin, mean + margin],
                    "unit": "shared evaluation game seed, conditional on five models",
                    "n": 100,
                }
    if OUT.exists():
        if json.loads(OUT.read_text(encoding="utf-8")) != output:
            raise ValueError("Existing intervals differ; refusing to overwrite")
        print("Verified existing intervals:", OUT)
    else:
        with OUT.open("x", encoding="utf-8") as stream:
            json.dump(output, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
        print("Saved:", OUT)


if __name__ == "__main__":
    main()
