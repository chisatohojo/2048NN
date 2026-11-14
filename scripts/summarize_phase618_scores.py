"""Descriptive normal-start scores from already committed records."""

import json
from pathlib import Path

from scripts.phase613r_store import Store


def main():
    rows = [s for _, s in Store("runs/phase618-main/records").iter_records() if s["complete"]]
    if len(rows) != 2000 or any(s["id"] != f"{i//5}/{i%5}" for i, s in enumerate(rows)):
        raise ValueError("Expected 2,000 uniquely ordered completed games")
    means = {c: sum(s[c]["score"] if s["prefix"]["reached"] else s["prefix"]["score"]
                    for s in rows)/len(rows) for c in "ABCD"}
    target = Path("artifacts/phase618/normal-start-scores.json")
    with target.open("x", encoding="utf-8") as f:
        json.dump({"games": len(rows), "mean_score": means}, f, indent=2)
        f.write("\n")
    print(json.dumps(means))


if __name__ == "__main__":
    main()
