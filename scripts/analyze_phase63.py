"""Analyze fixed Phase 6.3 comparisons with separate model/game seed uncertainty."""

import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from learning_2048_phase61.model import load_checkpoint as load_v2

ROOT = Path("runs/phase63-main")
THREE_COMPARISONS = "--three" in sys.argv
OUT = Path(
    "artifacts/phase63/analysis.json"
    if THREE_COMPARISONS
    else "artifacts/phase63/analysis-registered.json"
)


def interval(values, critical):
    values = np.asarray(values, dtype=float)
    mean = float(np.mean(values))
    margin = float(critical * np.std(values, ddof=1) / math.sqrt(len(values)))
    return {
        "mean": mean,
        "interval": [mean - margin, mean + margin],
        "n": len(values),
        "sample_sd": float(np.std(values, ddof=1)),
    }


def read_rows(condition, index, goal, plan):
    files = list(ROOT.glob(f"report-{condition}-{index}-{goal}-*.jsonl"))
    if len(files) != 1:
        raise ValueError("Expected exactly one completed evaluation log")
    rows = [json.loads(line) for line in files[0].read_text(encoding="utf-8").splitlines()]
    expected = list(
        range(plan["report_seed_start"], plan["report_seed_start"] + plan["report_games_per_model"])
    )
    if [r["seed"] for r in rows] != expected:
        raise ValueError("Evaluation seeds/count differ from plan")
    return rows


def contrast(values, comparison):
    if comparison == "C-A":
        return values["C"] - values["A"]
    if comparison == "B-A":
        return values["B"] - values["A"]
    if comparison == "C-B":
        return values["C"] - values["B"]
    raise ValueError("Unknown contrast")


def main():
    summary = json.loads(Path("artifacts/phase63/summary.json").read_text(encoding="utf-8"))
    plan = summary["plan"]
    output = {
        "conditions": {},
        "comparisons": {},
        "training": {},
        "upper_8192": {},
        "interpretation": "separate learning-seed and game-seed uncertainty; no joint interval",
    }
    for goal in ("continue", "2048"):
        rows = {c: [read_rows(c, i, goal, plan) for i in range(5)] for c in "ABC"}
        for c in "ABC":
            flat = [r for group in rows[c] for r in group]
            output["conditions"][f"{c}/{goal}"] = {
                "games": len(flat),
                "mean_score": float(np.mean([r["score"] for r in flat])),
                "median_score": float(np.median([r["score"] for r in flat])),
                "mean_steps": float(np.mean([r["steps"] for r in flat])),
                "rate2048": sum(r["max_tile"] >= 2048 for r in flat) / len(flat),
                "rate4096": sum(r["max_tile"] >= 4096 for r in flat) / len(flat),
                "rate8192": sum(r["max_tile"] >= 8192 for r in flat) / len(flat),
                "truncated": sum(r["truncated"] for r in flat),
                "max_tile_counts": {
                    str(k): v for k, v in sorted(Counter(r["max_tile"] for r in flat).items())
                },
                "per_model": [summary["report"][f"{c}/{i}/{goal}"] for i in range(5)],
            }
            if goal == "continue":
                clusters = sum(
                    any(rows[c][i][j]["max_tile"] >= 8192 for i in range(5))
                    for j in range(plan["report_games_per_model"])
                )
                output["upper_8192"][c] = {
                    "success_game_seed_clusters": clusters,
                    "game_seed_clusters": plan["report_games_per_model"],
                    "upper_95_bonferroni_3": 1 - (0.05 / 3) ** (1 / plan["report_games_per_model"])
                    if clusters == 0
                    else None,
                    "meaning": (
                        "Conditional bound on any of five fixed models reaching 8192; "
                        "assumes independent game-seed clusters."
                    ),
                }
        for threshold in (2048, 4096, 8192):
            for comparison in plan["comparison"]:
                model_values = []
                for i in range(5):
                    values = {
                        c: sum(r["max_tile"] >= threshold for r in rows[c][i]) / len(rows[c][i])
                        for c in "ABC"
                    }
                    model_values.append(contrast(values, comparison))
                game_values = []
                for j in range(plan["report_games_per_model"]):
                    values = {
                        c: sum(rows[c][i][j]["max_tile"] >= threshold for i in range(5)) / 5
                        for c in "ABC"
                    }
                    game_values.append(contrast(values, comparison))
                key = f"{goal}/{threshold}/{comparison}"
                result = {
                    "seed95": interval(model_values, plan["t_df4_95"]),
                    "seed_bonferroni95": interval(
                        model_values,
                        3.960786482770179 if THREE_COMPARISONS else plan["t_df4_bonferroni"],
                    ),
                    "game95": interval(game_values, plan["t_df199_95"]),
                    "game_bonferroni95": interval(
                        game_values,
                        2.414387844705692 if THREE_COMPARISONS else plan["t_df199_bonferroni"],
                    ),
                    "per_model_differences": model_values,
                }
                involved = (
                    "CA"
                    if comparison == "C-A"
                    else "BA"
                    if comparison == "B-A"
                    else "CB"
                )
                if not any(
                    r["max_tile"] >= threshold for c in involved for group in rows[c] for r in group
                ):
                    for name in ("seed95", "seed_bonferroni95", "game95", "game_bonferroni95"):
                        result[name]["interval"] = None
                    result["reason"] = (
                        "No observed successes in the compared conditions; "
                        "t intervals are uninformative."
                    )
                output["comparisons"][key] = result
    journal_path = ROOT / "training.jsonl"
    rows = [json.loads(line) for line in journal_path.read_text(encoding="utf-8").splitlines()]
    if (
        len(rows) != summary["training_episodes_executed"]
        or sum(r["updates"] for r in rows) != 15000000
    ):
        raise ValueError("Training journal does not match budget")
    for i in range(5):
        for c in "ABC":
            cell = [r for r in rows if r["model"] == i and r["condition"] == c]
            if len({r["episode_index"] for r in cell}) != len(cell):
                raise ValueError("Repeated training episodes; inspect logs")
            cp = ROOT / f"model-{i}" / c / "checkpoint-1000000.npz"
            _, meta = load_v2(cp)
            if (
                sum(r["updates"] for r in cell) != 1000000
                or meta["updates"] != 1000000
                or meta["episodes"] != len(cell)
                or meta["effective_updates"] != sum(r["effective_updates"] for r in cell)
            ):
                raise ValueError("Training checkpoint totals differ")
            output["training"][f"{i}/{c}"] = {
                "episodes": len(cell),
                "branch_episodes": sum(r["state_seed"] is not None for r in cell),
                "branch_updates": sum(r["updates"] for r in cell if r["state_seed"] is not None),
                "branch_seeds": len(
                    {r["branch_seed"] for r in cell if r["branch_seed"] is not None}
                ),
                "steps": sum(r["steps"] for r in cell),
                "td_updates": sum(r["updates"] for r in cell),
                "effective_updates": sum(r["effective_updates"] for r in cell),
                "board_visits": [sum(r["board_visits"][j] for r in cell) for j in range(3)],
                "tuple_visits": [sum(r["tuple_visits"][j] for r in cell) for j in range(3)],
                "board_effective_updates": [
                    sum(r["board_effective_updates"][j] for r in cell) for j in range(3)
                ],
                "tuple_effective_updates": [
                    sum(r["tuple_effective_updates"][j] for r in cell) for j in range(3)
                ],
                "bonus2048_sum": sum(r["bonus2048"] for r in cell),
                "score_gained_sum": sum(r["score_gained"] for r in cell),
                "learning_reward_sum": sum(r["learning_reward"] for r in cell),
                "training_seconds": sum(r["seconds"] for r in cell),
                "checkpoint_bytes": cp.stat().st_size,
                "checkpoint_sha256": hashlib.sha256(cp.read_bytes()).hexdigest(),
            }
    for v in summary["sources"].values():
        if hashlib.sha256(Path(v["path"]).read_bytes()).hexdigest() != v["sha256"]:
            raise ValueError("Source changed")
    if OUT.exists():
        if json.loads(OUT.read_text(encoding="utf-8")) != output:
            raise ValueError("Existing analysis differs")
        print("Existing analysis verified")
    else:
        with OUT.open("x", encoding="utf-8") as stream:
            json.dump(output, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        print("Saved", OUT)


if __name__ == "__main__":
    main()
