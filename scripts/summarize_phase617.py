"""Summarize diagnostic comparisons and replay saved post-divergence actions."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.analyze_phase617 import common_prefix
from scripts.phase613_core import streams
from scripts.phase613r_store import Store


def stats(values):
    x = np.asarray(values, dtype=np.float64)
    if not len(x):
        return None
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite diagnostic values")
    return {"n": len(x), "mean": float(x.mean()), "median": float(np.median(x)),
            "p05": float(np.quantile(x, .05)), "p95": float(np.quantile(x, .95)),
            "min": float(x.min()), "max": float(x.max())}


def arrival_stats(items):
    q1, q2, v1, v2, gap1, gap2, regret = [], [], [], [], [], [], []
    changed = 0
    valid = 0
    for item in items:
        c = item["comparison"]
        if c is None:
            continue
        valid += 1
        changed += c["a"] != c["b"]
        qa = [x for x in c["q1"] if x is not None]
        qb = [x for x in c["q2"] if x is not None]
        q1.extend(qa)
        q2.extend(qb)
        v1.extend(x for x in c["v1"] if x is not None)
        v2.extend(x for x in c["v2"] if x is not None)
        if len(qa) >= 2:
            gap1.append(sorted(qa)[-1]-sorted(qa)[-2])
            gap2.append(sorted(qb)[-1]-sorted(qb)[-2])
        regret.append(c["q1_regret"])
    return {"states": valid, "changed": changed, "change_rate": changed/valid if valid else None,
            "q1": stats(q1), "q2": stats(q2), "v1": stats(v1), "v2": stats(v2),
            "q1_gap": stats(gap1), "q2_gap": stats(gap2), "q1_b_regret": stats(regret)}


def main():
    root = Path("runs/phase616r-main")
    data = json.loads(Path("artifacts/phase617/diagnostics.json").read_text())
    cases = data["cases"]
    by_id = {r["id"]: r for r in cases}
    if len(by_id) != 982:
        raise ValueError("Duplicate or incomplete cases")
    outcomes = {}
    for key in ("00", "01", "10", "11"):
        group = [r for r in cases if r["outcome"] == key]
        diffs = [r for r in group if r["first_difference"] is not None]
        outcomes[key] = {"count": len(group), "first_difference": stats(
            [r["first_difference"] for r in diffs]),
            "initial_action_diff": sum(r["first_difference"] == 0 for r in diffs),
            "a_moves": stats([r["a_moves"] for r in group]),
            "b_moves": stats([r["b_moves"] for r in group]),
            "a_score": stats([r["a_score"] for r in group]),
            "b_score": stats([r["b_score"] for r in group]),
            "a_max_tiles": dict(Counter(r["a_max"] for r in group)),
            "b_max_tiles": dict(Counter(r["b_max"] for r in group)),
            "divergence_empty": dict(Counter(r["divergence"]["empty"] for r in diffs)),
            "divergence_legal": dict(Counter(r["divergence"]["legal_count"] for r in diffs))}
    selected = []
    for _, row in Store(root / "evaluation" / "records").iter_records():
        if row["id"] not in by_id:
            continue
        case = by_id[row["id"]]
        if case["outcome"] != "10" or case["first_difference"] is None:
            continue
        p = row["result"]["prefix"]
        chance, _ = streams(row["seed"])
        step = len(p["actions"])
        details = {}
        for name in ("A", "B"):
            branch = row["result"]["branches"][name]
            actions = np.array(branch["actions"], np.int8)
            details[name] = {}
            for offset in (10, 50):
                n = min(len(actions), case["first_difference"]+offset)
                board, score = common_prefix(np.array(p["board"], np.int8), actions,
                                             chance, step, n, p["score"])
                details[name][str(offset)] = {"replayed_moves": n,
                    "available_after_divergence": n-case["first_difference"],
                    "score": int(score), "empty": int(np.sum(board == 0)),
                    "max_rank": int(np.max(board))}
        selected.append({"id": row["id"], "model": row["model"],
                         "divergence": case["divergence"], "first_difference":
                         case["first_difference"], "after": details,
                         "a_final_score": case["a_score"], "b_final_score": case["b_score"],
                         "a_remaining": case["divergence"]["a_remaining"],
                         "b_remaining": case["divergence"]["b_remaining"]})
    visits = {}
    for key, v in data["visit_totals"].items():
        visits[key] = {"states": int(v[0]), "changed": int(v[1]), "change_rate": v[1]/v[0],
            "last100_change_rate": v[2]/v[3], "legal_afterstates": int(v[4]),
            "mean_v1": v[5]/v[4], "mean_v2": v[6]/v[4],
            "mean_q1": v[7]/v[4], "mean_q2": v[8]/v[4],
            "mean_abs_v_change": v[9]/v[4], "mean_q1_b_regret": v[10]/v[0],
            "mean_q1_gap": v[11]/v[13], "mean_q2_gap": v[12]/v[13],
            "mean_empty": v[14]/v[0]}
    result = {"paired": len(cases), "cells_by_model": data["cells_by_model"],
              "outcomes": outcomes, "visit_distributions": visits,
              "training_arrivals_final_weights": arrival_stats(data["arrival_train_final_weights"]),
              "evaluation_arrivals": arrival_stats(data["arrival_eval"]),
              "extreme_values": data["extreme_values"], "weight_stats": data["weight_stats"],
              "a_only_examples_count": len(selected),
              "event_sha256": data["evaluation_event_sha256"]}
    for name, obj in (("summary.json", result), ("a-only-cases.json", selected)):
        path = Path("artifacts/phase617") / name
        with path.open("x", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, allow_nan=False)
            f.write("\n")
    print(json.dumps({"paired": result["paired"], "outcomes": outcomes,
                      "visit_distributions": visits,
                      "training_arrivals": result["training_arrivals_final_weights"],
                      "evaluation_arrivals": result["evaluation_arrivals"]}))


if __name__ == "__main__":
    main()
