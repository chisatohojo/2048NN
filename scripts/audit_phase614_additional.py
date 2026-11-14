"""Retrospective aggregated state counts; never access saved board snapshots."""

import json
import statistics
from collections import Counter
from pathlib import Path

from scripts.phase613r_store import Store


def main():
    counts = {"success": Counter(), "failure": Counter()}
    games = Counter()
    for _, state in Store("runs/phase613r-continuation/records").iter_records():
        if "_event" not in state:
            continue
        row = state["_event"]
        if row["first"]["4096"] is None:
            continue
        group = "success" if row["first"]["8192"] is not None else "failure"
        games[group] += 1
        start = row["first"]["4096"]-1
        for rank, empty in zip(state["ranks"][start:], state["empty"][start:], strict=True):
            counts[group][f"rank{rank}/empty{empty}"] += 1
    old = json.loads(Path("artifacts/phase614/previous-audit.json").read_text())
    out = {"post_4096_games_with_arrays": dict(games),
           "state_counts_by_max_rank_and_empty": {k: dict(v) for k, v in counts.items()},
           "moves_4096_to_8192_median": statistics.median(old["moves_4096_to_8192"]),
           "survival_after_4096_median": statistics.median(old["survival_after_4096"]),
           "note": "Retrospective state counts are correlated within games; "
                   "not used for selection."}
    path = Path("artifacts/phase614/previous-distributions.json")
    with path.open("x", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(json.dumps({k: v for k, v in out.items() if k != "state_counts_by_max_rank_and_empty"}))


if __name__ == "__main__":
    main()
