"""Fixed paired conditional comparison from completed checkpoint records."""

import json
from pathlib import Path

import numpy as np

from scripts.analyze_phase612 import t_interval
from scripts.phase613r_store import Store


def events():
    previous, seq, last = -1, -1, None
    rows = []
    for ref, state in Store("runs/phase614-main/records").iter_records():
        index = ref["index"]
        if index != previous:
            if index != previous+1 or (last is not None and "_event" not in last):
                raise ValueError("Missing or incomplete predecessor")
            if last is not None:
                rows.append(last["_event"])
            seq = -1
        if ref["sequence"] != seq+1 or state["id"] != f"{index//5}/{index%5}":
            raise ValueError("Invalid sequence")
        previous, seq, last = index, ref["sequence"], state
    if last is not None and "_event" in last:
        rows.append(last["_event"])
    return rows


def analyze(rows):
    n = len(rows)//5
    rows = rows[:5*n]
    if n == 0:
        raise ValueError("No complete blocks")
    for k, r in enumerate(rows):
        if r["id"] != f"{k//5}/{k%5}":
            raise ValueError("Invalid game order")
    reached = [r for r in rows if r["reached_4096"]]
    out = {"games": len(rows), "seeds": n, "partial": n != 400,
           "2048": sum(r["reached_2048"] for r in rows), "4096": len(reached),
           "conditions": {}, "elapsed": max(r["elapsed"] for r in rows),
           "max_rss": max(r["rss"] for r in rows)}
    matrix = np.zeros((5, n, 3), dtype=np.int64)
    for j in range(n):
        for i in range(5):
            r = rows[5*j+i]
            if r["reached_4096"]:
                matrix[i, j, 0] = 1
                matrix[i, j, 1] = r["branches"]["A"]["reached_8192"]
                matrix[i, j, 2] = r["branches"]["B"]["reached_8192"]
    for c, col in (("A", 1), ("B", 2)):
        branch = [r["branches"][c] for r in reached]
        moves = sum(b["steps"] for b in branch)
        wins = sum(b["reached_8192"] for b in branch)
        out["conditions"][c] = {
            "8192_count": wins, "conditional_8192_rate": wins/len(reached),
            "unconditional_8192_rate": wins/len(rows),
            "per_model_conditional": (matrix[:, :, col].sum(axis=1) /
                                      matrix[:, :, 0].sum(axis=1)).tolist(),
            "16384_count": sum(b["reached_16384"] for b in branch),
            "natural_over": sum(b["over"] for b in branch),
            "truncated": sum(b["truncated"] for b in branch),
            "mean_survival_moves": float(np.mean([b["steps"] for b in branch])),
            "median_survival_moves": float(np.median([b["steps"] for b in branch])),
            "mean_score": float(np.mean([b["score"] for b in branch])),
            "moves": moves, "nodes": sum(b["nodes"] for b in branch),
            "seconds": sum(b["seconds"] for b in branch),
            "triggers": sum(b["triggers"] for b in branch),
            "fallbacks": sum(b["fallbacks"] for b in branch),
        }
    denominator = matrix[:, :, 0].sum(axis=1)
    diff = (matrix[:, :, 2].sum(axis=1)-matrix[:, :, 1].sum(axis=1))/denominator
    rng = np.random.default_rng(154000000000000)
    totals = matrix.sum(axis=0)
    draws = np.empty(5000)
    for k in range(5000):
        sample = totals[rng.integers(n, size=n)].sum(axis=0)
        draws[k] = (sample[2]-sample[1])/sample[0]
    out["B_minus_A_conditional"] = {
        "difference": (matrix[:, :, 2].sum()-matrix[:, :, 1].sum())/matrix[:, :, 0].sum(),
        "per_model": diff.tolist(), "model_t95": [float(v) for v in t_interval(diff)],
        "seed_cluster_bootstrap95": np.quantile(draws, [0.025, 0.975]).tolist(),
    }
    return out


def main():
    if Path("runs/phase614-main/active.lock").exists():
        raise RuntimeError("Evaluation active")
    rows = events()
    result = analyze(rows)
    result["completed_events"] = len(rows)
    target = Path("artifacts/phase614/analysis.json")
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if target.exists() and target.read_text() != payload:
        raise ValueError("Existing result differs")
    if not target.exists():
        target.write_text(payload, encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
