"""Analyze committed four-way records without creating any game trajectory."""

import json
import os
import time
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np  # noqa: E402
from scipy.stats import t  # noqa: E402

from learning_2048_phase6.kernel import candidates  # noqa: E402
from learning_2048_phase61.model import load_checkpoint  # noqa: E402
from learning_2048_phase610.expectimax_fast import value_no_indices  # noqa: E402
from scripts.analyze_phase617 import visit  # noqa: E402
from scripts.experiment_phase618 import LABELS, ROOT, verify  # noqa: E402
from scripts.phase613_core import streams  # noqa: E402
from scripts.phase613r_store import Store  # noqa: E402
from scripts.phase618_policy import ALPHAS, evaluate, mixed_weights  # noqa: E402


def main():
    begin = time.monotonic()
    plan = json.loads(Path("configs/phase618-plan.json").read_text())
    verify(plan)
    rows = []
    previous = None
    for ref, state in Store(ROOT / "records").iter_records():
        if previous is not None and ref["index"] != previous[0]:
            if not previous[1]["complete"] or ref["index"] != previous[0]+1:
                raise ValueError("Incomplete predecessor or gap")
            rows.append(previous[1])
        previous = (ref["index"], state)
    if previous and previous[1]["complete"]:
        rows.append(previous[1])
    n = len(rows)//5
    rows = rows[:5*n]
    if not n:
        raise ValueError("No complete blocks")
    mats = np.zeros((5, n, 5), np.int8)
    stats = {c: {"win": 0, "win16384": 0, "over": 0, "truncated": 0,
                 "moves": 0, "score": 0, "seconds": 0., "nodes": 0,
                 "first_changed": 0, "first_count": 0, "decision_seconds": [],
                 "arrival_v": [], "arrival_gap": [], "empty_changed": [0]*17,
                 "same_board_states": 0, "same_board_changed": 0} for c in LABELS}
    models = []
    for m in plan["models"]:
        one, _ = load_checkpoint(m["stage1"]["path"])
        two, _ = load_checkpoint(m["stage2"]["path"])
        models.append([mixed_weights(one, two, alpha) for alpha in ALPHAS])
    won2048 = arrivals = 0
    for index, row in enumerate(rows):
        j, i = divmod(index, 5)
        if row["id"] != f"{j}/{i}" or row["seed"] != plan["seed_start"]+j:
            raise ValueError("Mismatched evaluation record")
        p = row["prefix"]
        won2048 += int(any(rank >= 11 for rank in p["ranks"]))
        if not p["reached"]:
            continue
        arrivals += 1
        mats[i, j, 0] = 1
        board = np.array(p["board"], np.int8)
        chance, ties = streams(row["seed"])
        step = len(p["actions"])
        after, _, _ = candidates(board)
        choices = []
        for k, c in enumerate(LABELS):
            b, w = row[c], models[i][k]
            s = stats[c]
            s["win"] += int(any(x >= 13 for x in b["ranks"]))
            mats[i, j, k+1] = int(any(x >= 13 for x in b["ranks"]))
            s["win16384"] += int(any(x >= 14 for x in b["ranks"]))
            s["over"] += int(b["over"])
            s["truncated"] += int(not b["over"] and step+len(b["actions"]) == 12000)
            s["moves"] += len(b["actions"])
            s["score"] += b["score"]
            s["seconds"] += b["seconds"]
            s["nodes"] += b["nodes"]
            if p["over"]:
                continue
            t0 = time.perf_counter()
            action, q, legal, _ = evaluate(models[i][0], w, board, True, ties[step])
            s["decision_seconds"].append(time.perf_counter()-t0)
            choices.append(action)
            s["first_count"] += 1
            s["first_changed"] += int(action != choices[0])
            legalq = np.sort(q[legal])
            if len(legalq) >= 2:
                s["arrival_gap"].append(float(legalq[-1]-legalq[-2]))
            s["arrival_v"].extend(float(value_no_indices(w, after[a]))
                                  for a in range(4) if legal[a])
            # Replay only A's stored actions, comparing both models on A-visited boards.
            acc, hist, *rest = visit(models[i][0], w, board,
                                     np.array(row["A"]["actions"], np.int8), chance, ties, step, 0)
            if rest[-1].tolist() != row["A"]["board"]:
                raise ValueError("Recorded A replay differs")
            s["same_board_states"] += int(acc[0])
            s["same_board_changed"] += int(acc[1])
            s["empty_changed"] = (np.array(s["empty_changed"])+hist).tolist()
        if index % 100 == 0:
            print(f"analyzed {index}/{len(rows)}", flush=True)
    for s in stats.values():
        times, values, gaps = s.pop("decision_seconds"), s.pop("arrival_v"), s.pop("arrival_gap")
        s.update({"conditional_8192": s["win"]/arrivals,
                  "unconditional_8192": s["win"]/len(rows),
                  "mean_survival": s["moves"]/arrivals, "mean_score": s["score"]/arrivals,
                  "seconds_per_move": s["seconds"]/max(1, s["moves"]),
                  "first_changed_rate": s["first_changed"]/max(1, s["first_count"]),
                  "same_board_change_rate": s["same_board_changed"]/max(1, s["same_board_states"]),
                  "arrival_inference_mean_ms": float(np.mean(times))*1000,
                  "arrival_inference_p95_ms": float(np.quantile(times, .95))*1000,
                  "arrival_value_mean": float(np.mean(values)),
                  "arrival_gap_mean": float(np.mean(gaps))})
    rng = np.random.default_rng(plan["bootstrap_seed"])
    draws = rng.integers(n, size=(5000, n))
    comparisons = {}
    for k, c in enumerate(LABELS[1:], 2):
        per_model = (mats[:, :, k]-mats[:, :, 1]).sum(axis=1)/mats[:, :, 0].sum(axis=1)
        mean = float(per_model.mean())
        se = float(per_model.std(ddof=1)/np.sqrt(5))
        width = float(t.ppf(1-.05/(2*3), 4)*se)
        block = mats.sum(axis=0)
        sample = block[draws].sum(axis=1)
        diffs = (sample[:, k]-sample[:, 1])/sample[:, 0]
        comparisons[c+"-A"] = {"pooled": (stats[c]["win"]-stats["A"]["win"])/arrivals,
            "per_model": per_model.tolist(), "model_bonferroni_98_33_ci": [mean-width, mean+width],
            "seed_bonferroni_98_33_ci": np.quantile(diffs, [.05/6, 1-.05/6]).tolist()}
    out = {"games": len(rows), "seed_blocks": n, "partial": n != plan["seed_count"],
           "reached2048": won2048, "reached4096": arrivals, "conditions": stats,
           "comparisons": comparisons, "analysis_seconds": time.monotonic()-begin,
           "evaluation_elapsed": rows[-1]["elapsed"],
           "max_rss": max(r.get("peak_rss", 0) for r in rows)}
    path = Path("artifacts/phase618/analysis.json")
    with path.open("x", encoding="utf-8") as f:
        json.dump(out, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
