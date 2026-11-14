"""Summarize saved source and evaluation state distributions without new games."""

import json
from collections import Counter
from pathlib import Path

from learning_2048_phase61.model import load_checkpoint
from scripts.phase613r_store import Store


def main():
    root = Path("runs/phase616r-main")
    train_empty, eval_empty = Counter(), Counter()
    training_branches = Counter()
    for _, entry in Store(root / "train" / "records").iter_records():
        _, meta = load_checkpoint(root / "train" / entry["checkpoint"])
        for game in meta["games"]:
            p = game["prefix"]
            if p["reached"]:
                train_empty[p["empty"][-1]] += 1
            for branch in game["branches"]:
                if "updates" in branch:
                    training_branches["natural_end" if branch["terminal"] else "truncated"] += 1
                else:
                    training_branches[branch["skipped"]] += 1
    per_model = [{"arrivals": 0, "a": 0, "b": 0} for _ in range(5)]
    for _, row in Store(root / "evaluation" / "records").iter_records():
        p = row["result"]["prefix"]
        if p["reached"]:
            eval_empty[p["empty"][-1]] += 1
            model = per_model[row["model"]]
            model["arrivals"] += 1
            for c in ("A", "B"):
                model[c.lower()] += int(any(r >= 13 for r in row["result"]["branches"][c]["ranks"]))
    out = {"training_arrival_empty": dict(train_empty),
           "evaluation_arrival_empty": dict(eval_empty),
           "training_branch_endings": dict(training_branches),
           "per_model_8192": per_model,
           "note": "Arrival counts are descriptive; training and evaluation use distinct seeds."}
    target = Path("artifacts/phase616r/state-summary-v2.json")
    payload = json.dumps(out, indent=2)+"\n"
    if target.exists() and target.read_text() != payload:
        raise ValueError("Existing state summary differs")
    if not target.exists():
        target.write_text(payload, encoding="utf-8")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
