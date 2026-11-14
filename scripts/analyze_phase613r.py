"""Apply the preregistered Phase 6.13 analysis to immutable continuation records."""

import json
from pathlib import Path

from scripts.analyze_phase613 import analyze
from scripts.experiment_phase613r import ROOT, audit
from scripts.phase613r_store import Store


def combined():
    plan = json.loads(Path("configs/phase613-preregistration.json").read_text())
    rows = audit(plan)
    last_index, last_seq, last = 367, -1, None
    for ref, state in Store(ROOT / "records").iter_records():
        index, seq = ref["index"], ref["sequence"]
        if index != last_index:
            if index != last_index+1 or (last is not None and "_event" not in last):
                raise ValueError("Continuation has a gap")
            if last is not None:
                rows.append(last["_event"])
            last_seq = -1
        if seq != last_seq+1 or state["id"] != f"{index//5}/{index%5}":
            raise ValueError("Invalid continuation sequence")
        last_index, last_seq, last = index, seq, state
    if last is not None and "_event" in last:
        rows.append(last["_event"])
    return rows


def main():
    if (ROOT / "active.lock").exists():
        raise RuntimeError("Evaluation is active")
    rows = combined()
    result = analyze(rows)
    result["ledger_completed_games"] = len(rows)
    target = Path("artifacts/phase613r/analysis.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps({"games": len(rows), "matched_games": result["games"],
                      "partial": result["partial"], "reach": result["reach"]}))


if __name__ == "__main__":
    main()
