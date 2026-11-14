"""Read Phase 6.13R summary and recorded arrays without accessing saved boards."""

import json
from collections import Counter
from pathlib import Path

from scripts.analyze_phase613r import combined
from scripts.phase613r_store import Store


def main():
    rows = combined()
    reach = [r for r in rows if r["first"]["4096"] is not None]
    success = [r for r in reach if r["first"]["8192"] is not None]
    empty_at_reach = {"success": Counter(), "failure": Counter()}
    observed = 0
    for _, state in Store("runs/phase613r-continuation/records").iter_records():
        if "_event" not in state:
            continue
        row = state["_event"]
        at = row["first"]["4096"]
        if at is not None:
            observed += 1
            outcome = "success" if row["first"]["8192"] is not None else "failure"
            empty_at_reach[outcome][state["empty"][at - 1]] += 1
    result = {
        "games": len(rows), "reached_4096": len(reach), "reached_8192": len(success),
        "natural_end_after_4096": sum(r["over"] for r in reach),
        "censored_after_4096": sum(r["truncated"] for r in reach),
        "moves_4096_to_8192": [r["first"]["8192"] - r["first"]["4096"] for r in success],
        "survival_after_4096": [r["steps"] - r["first"]["4096"] for r in reach],
        "exact_empty_at_4096_observed": observed,
        "exact_empty_at_4096_unavailable": len(reach) - observed,
        "empty_at_4096_by_outcome": {k: dict(v) for k, v in empty_at_reach.items()},
        "q_gap_at_4096": "not recorded",
        "warning": "Retrospective descriptive diagnosis; no model or parameter selection.",
    }
    target = Path("artifacts/phase614/previous-audit.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(json.dumps({k: v for k, v in result.items() if not isinstance(v, list)}))


if __name__ == "__main__":
    main()
