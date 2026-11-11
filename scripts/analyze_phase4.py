"""Aggregate the one-shot logs only; never runs or replays final games."""

import json
from pathlib import Path

import numpy as np

from learning_2048_phase3b.statistics import metrics
from learning_2048_phase4.protocol import BONUSES, FINAL_SEEDS, verify
from learning_2048_phase4.statistics import contrast
from learning_2048_phase14.protocol import sha, write_json


def analyze():
    root = Path("runs/phase4-final")
    output = Path("artifacts/phase4")
    if output.exists():
        raise FileExistsError(output)
    reg = verify()
    completion = json.loads((root / "completed.json").read_text())
    if completion != {
        "conditions": 3,
        "models": 30,
        "games": 30000,
        "exceptions": 0,
        "one_shot": True,
    }:
        raise ValueError("Final run incomplete or failed")
    data = {c: {} for c in BONUSES}
    resources = {}
    for c in BONUSES:
        seconds = steps = peak = 0
        for i in range(10):
            meta = json.loads((root / f"{c}-{i:02d}.json").read_text())
            path = root / f"{c}-{i:02d}.jsonl"
            if (
                meta["condition"] != c
                or meta["index"] != i
                or meta["games"] != 1000
                or meta["source"] != reg["models"][f"{c}/{i}"]
                or meta["raw_sha256"] != sha(path)
            ):
                raise AssertionError("Final model/log identity differs")
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            if [e.get("seed") for e in rows] != list(FINAL_SEEDS):
                raise AssertionError("Final game seeds/count/order differ")
            for e in rows:
                if (
                    e.get("event")
                    or e["invalid_actions"] != 0
                    or sum(e["action_counts"]) != e["length"]
                    or sum((e["won"], e["game_over"], e["truncated"])) != 1
                ):
                    raise AssertionError("Invalid action or outcome; do not silently omit")
            data[c][i] = rows
            seconds += meta["seconds"]
            steps += sum(e["length"] for e in rows)
            peak = max(peak, meta["peak_rss_bytes"])
        resources[c] = {
            "seconds": seconds,
            "games": 10000,
            "steps": steps,
            "peak_rss_bytes": peak,
            "milliseconds_per_game": seconds / 10,
            "microseconds_per_action": seconds / steps * 1e6,
        }
    summaries = {c: metrics([e for i in range(10) for e in data[c][i]]) for c in BONUSES}
    per_model = {str(i): {c: metrics(data[c][i]) for c in BONUSES} for i in range(10)}
    comparisons = {}
    for metric in ("won", "score"):
        matrix = {
            c: np.array([[e[metric] for e in data[c][i]] for i in range(10)], float)
            for c in BONUSES
        }
        comparisons[metric] = {
            "B_minus_A": contrast(matrix["B"] - matrix["A"]),
            "C_minus_B": contrast(matrix["C"] - matrix["B"]),
        }
    primary = comparisons["won"]["B_minus_A"]
    ci = primary["intervals"]["nominal95"]
    verdict = {
        "positive_supported": ci["seed_t"][0] > 0 and ci["crossed_bootstrap"][0] > 0,
        "practical_5pp_supported": ci["seed_t"][0] > 0.05 and ci["crossed_bootstrap"][0] > 0.05,
        "practical_5pp_excluded": ci["seed_t"][1] < 0.05 and ci["crossed_bootstrap"][1] < 0.05,
    }
    compact = {
        m: {k: {x: y for x, y in r.items() if x != "paired_differences"} for k, r in v.items()}
        for m, v in comparisons.items()
    }
    summary = {
        "preregistration_commit": json.loads((root / "started.json").read_text())[
            "preregistration_commit"
        ],
        "models": reg["models"],
        "summaries": summaries,
        "per_model": per_model,
        "comparisons": compact,
        "primary_verdict": verdict,
        "resources": resources,
        "games": 30000,
        "invalid_actions": 0,
        "exceptions": 0,
        "final_replays": 0,
        "raw_sha256": {p.as_posix(): sha(p) for p in sorted(root.glob("*")) if p.is_file()},
        "interpretation": "C uses B-trained teacher in its experience; C-B is a prespecified "
        "secondary paired cluster contrast, not independent training-seed equivalence.",
    }
    output.mkdir(parents=True)
    write_json(output / "study-summary.json", summary)
    write_json(output / "paired-differences.json", comparisons)
    print(
        json.dumps(
            {"summaries": summaries, "comparisons": compact["won"], "verdict": verdict}, indent=2
        )
    )


if __name__ == "__main__":
    analyze()
