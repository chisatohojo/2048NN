"""Read-only analysis of saved paired histories; never select new game moves."""

import hashlib
import json
import os
import time
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np  # noqa: E402
from numba import njit  # noqa: E402

from learning_2048_phase6.kernel import candidates  # noqa: E402
from learning_2048_phase14.kernel import choose, spawn  # noqa: E402
from learning_2048_phase61.kernel import value  # noqa: E402
from learning_2048_phase61.model import load_checkpoint  # noqa: E402
from learning_2048_phase610.expectimax_fast import action_values2  # noqa: E402
from scripts.phase613_core import streams  # noqa: E402
from scripts.phase613r_store import Store  # noqa: E402

ROOT = Path("runs/phase616r-main")


@njit(cache=True)
def visit(one, two, board, actions, chance, ties, start, observed_policy):
    """Replay recorded moves; compare both policies on exactly those boards."""
    board = board.copy()
    # move count, changed, changed in last 100, last 100 count, legal pairs,
    # sum(V1), sum(V2), sum(Q1), sum(Q2), sum(abs(delta V)), sum(Q1 regret),
    # sum Q gaps (1/2), gap observations, state empty sum.
    acc = np.zeros(15, np.float64)
    change_empty = np.zeros(17, np.int64)
    max_abs, extreme = -1.0, np.zeros(16, np.int8)
    extreme_action, extreme_v1, extreme_v2 = -1, 0.0, 0.0
    for j in range(len(actions)):
        q1, legal, _ = action_values2(one, board, 0, True)
        q2, legal2, _ = action_values2(two, board, 0, True)
        if not np.array_equal(legal, legal2) or not np.any(legal):
            raise ValueError("Invalid replay state")
        a1, a2 = choose(q1, legal, ties[start+j]), choose(q2, legal, ties[start+j])
        if actions[j] != (a1 if observed_policy == 0 else a2):
            raise ValueError("Saved action inconsistent with frozen policy")
        boards, _, _ = candidates(board)
        empty = int(np.sum(board == 0))
        acc[0] += 1
        acc[1] += int(a1 != a2)
        acc[14] += empty
        if a1 != a2:
            change_empty[empty] += 1
        if j >= len(actions)-100:
            acc[2] += int(a1 != a2)
            acc[3] += 1
        acc[10] += q1[a1]-q1[a2]
        top1, next1, top2, next2 = -np.inf, -np.inf, -np.inf, -np.inf
        for a in range(4):
            if not legal[a]:
                continue
            v1, v2 = value(one, boards[a]), value(two, boards[a])
            if not np.isfinite(v1) or not np.isfinite(v2):
                raise FloatingPointError("Nonfinite value")
            acc[4] += 1
            acc[5] += v1
            acc[6] += v2
            acc[7] += q1[a]
            acc[8] += q2[a]
            acc[9] += abs(v2-v1)
            if abs(v2-v1) > max_abs:
                max_abs, extreme_action, extreme_v1, extreme_v2 = abs(v2-v1), a, v1, v2
                extreme = board.copy()
            if q1[a] > top1:
                next1, top1 = top1, q1[a]
            elif q1[a] > next1:
                next1 = q1[a]
            if q2[a] > top2:
                next2, top2 = top2, q2[a]
            elif q2[a] > next2:
                next2 = q2[a]
        if np.isfinite(next1) and np.isfinite(next2):
            acc[11] += top1-next1
            acc[12] += top2-next2
            acc[13] += 1
        board = spawn(boards[actions[j]], chance[start+j+2, 0], chance[start+j+2, 1])
    return acc, change_empty, max_abs, extreme, extreme_action, extreme_v1, extreme_v2, board


@njit(cache=True)
def common_prefix(board, actions, chance, start, count, score):
    board = board.copy()
    for j in range(count):
        boards, gains, legal = candidates(board)
        if not legal[actions[j]]:
            raise ValueError("Illegal saved common action")
        score += gains[actions[j]]
        board = spawn(boards[actions[j]], chance[start+j+2, 0], chance[start+j+2, 1])
    return board, score


def compare_arrival(one, two, board, uniform):
    q1, legal, _ = action_values2(one, board, 0, True)
    q2, legal2, _ = action_values2(two, board, 0, True)
    if not np.array_equal(legal, legal2) or not np.any(legal):
        return None
    a1, a2 = int(choose(q1, legal, uniform)), int(choose(q2, legal, uniform))
    after, _, _ = candidates(board)
    values1 = [float(value(one, after[a])) if legal[a] else None for a in range(4)]
    values2 = [float(value(two, after[a])) if legal[a] else None for a in range(4)]
    return {"a": a1, "b": a2, "legal": legal.tolist(),
            "q1": [float(q1[a]) if legal[a] else None for a in range(4)],
            "q2": [float(q2[a]) if legal[a] else None for a in range(4)],
            "v1": values1, "v2": values2,
            "q1_regret": float(q1[a1]-q1[a2])}


def weight_summary(one, two):
    idx = np.arange(16**4)
    high = np.maximum.reduce([(idx//(16**k)) % 16 for k in range(4)])
    out = {}
    for name, mask in (("below4096", high < 12), ("4096_max", high == 12),
                       ("8192_max", high == 13), ("16384_max", high == 14),
                       ("saturated_32768_plus", high == 15)):
        change = (two[:, mask]-one[:, mask]).astype(np.float64).ravel()
        out[name] = {"entries": len(change), "changed": int(np.count_nonzero(change)),
                     "mean_change": float(np.mean(change)),
                     "mean_abs_change": float(np.mean(np.abs(change))),
                     "p99_abs_change": float(np.quantile(np.abs(change), 0.99)),
                     "max_abs_change": float(np.max(np.abs(change)))}
    return out


def main():
    begin = time.perf_counter()
    plan = json.loads(Path("configs/phase616r-plan.json").read_text())
    models, weight_stats = [], []
    for i in range(5):
        a, _ = load_checkpoint(plan["models"][str(i)]["path"])
        b, _ = load_checkpoint(ROOT / "train" / f"model-{i}-batch-29.npz")
        models.append((a, b))
        weight_stats.append(weight_summary(a, b))
    totals = {name: np.zeros(15, np.float64) for name in ("A", "B")}
    empties = {name: np.zeros(17, np.int64) for name in ("A", "B")}
    extremes = {"A": None, "B": None}
    cases, cells = [], [{"00": 0, "01": 0, "10": 0, "11": 0} for _ in range(5)]
    arrival_eval, arrival_train = [], []
    canonical = hashlib.sha256()
    count = 0
    for _, row in Store(ROOT / "evaluation" / "records").iter_records():
        canonical.update((json.dumps(row, sort_keys=True, separators=(",", ":"))+"\n").encode())
        p = row["result"]["prefix"]
        if not p["reached"]:
            continue
        i, seed = row["model"], row["seed"]
        one, two = models[i]
        chance, ties = streams(seed)
        step = len(p["actions"])
        board = np.array(p["board"], np.int8)
        initial = compare_arrival(one, two, board, ties[step])
        arrival_eval.append({"model": i, "board": p["board"], "comparison": initial})
        a, b = row["result"]["branches"]["A"], row["result"]["branches"]["B"]
        success_a, success_b = any(x >= 13 for x in a["ranks"]), any(x >= 13 for x in b["ranks"])
        key = f"{int(success_a)}{int(success_b)}"
        cells[i][key] += 1
        aa, bb = a["actions"], b["actions"]
        common = 0
        while common < min(len(aa), len(bb)) and aa[common] == bb[common]:
            common += 1
        changed = common < min(len(aa), len(bb))
        if not changed and len(aa) != len(bb):
            raise ValueError("Equal actions diverge in terminal state")
        entry = {"id": row["id"], "model": i, "outcome": key,
                 "a_moves": len(aa), "b_moves": len(bb), "a_score": a["score"],
                 "b_score": b["score"], "a_max": 1 << max([12]+a["ranks"]),
                 "b_max": 1 << max([12]+b["ranks"]),
                 "first_difference": common if changed else None}
        if changed:
            at, score = common_prefix(board, np.array(aa, np.int8), chance,
                                      step, common, p["score"])
            cmp = compare_arrival(one, two, at, ties[step+common])
            if cmp is None or cmp["a"] != aa[common] or cmp["b"] != bb[common]:
                raise ValueError("First differing action does not match saved policy")
            entry["divergence"] = {"board": at.tolist(), "score": int(score),
                "empty": int(np.sum(at == 0)), "max_rank": int(np.max(at)),
                "max_positions": np.flatnonzero(at == np.max(at)).tolist(),
                "legal_count": sum(cmp["legal"]), "comparison": cmp,
                "a_empty_after_10": a["empty"][common+9] if common+9 < len(aa) else None,
                "b_empty_after_10": b["empty"][common+9] if common+9 < len(bb) else None,
                "a_remaining": len(aa)-common, "b_remaining": len(bb)-common}
        cases.append(entry)
        for name, branch, which in (("A", a, 0), ("B", b, 1)):
            result = visit(one, two, board, np.array(branch["actions"], np.int8),
                           chance, ties, step, which)
            if result[-1].tolist() != branch["board"]:
                raise ValueError("Recorded final board mismatch")
            totals[name] += result[0]
            empties[name] += result[1]
            if extremes[name] is None or result[2] > extremes[name]["abs_value_change"]:
                extremes[name] = {"id": row["id"], "model": i,
                    "abs_value_change": float(result[2]), "board": result[3].tolist(),
                    "action": int(result[4]), "v1": float(result[5]), "v2": float(result[6])}
        count += 1
        if count % 100 == 0:
            print(f"paired checkpoints={count}/982 "
                  f"elapsed={time.perf_counter()-begin:.1f}s", flush=True)
    for _, entry in Store(ROOT / "train" / "records").iter_records():
        _, meta = load_checkpoint(ROOT / "train" / entry["checkpoint"])
        i = meta["model"]
        for game in meta["games"]:
            p = game["prefix"]
            if p["reached"] and not p["over"]:
                _, ties = streams(game["seed"])
                arrival_train.append({"model": i, "board": p["board"],
                    "comparison": compare_arrival(*models[i], np.array(p["board"], np.int8),
                                                  ties[len(p["actions"])])})
    if count != 982 or len(arrival_train) != 738:
        raise ValueError("Incomplete saved dataset")
    out = {"paired_checkpoints": count, "cells_by_model": cells, "cases": cases,
           "visit_accumulator_names": ["moves", "changed", "late_changed", "late_moves",
               "legal_actions", "sum_v1", "sum_v2", "sum_q1", "sum_q2", "sum_abs_v_delta",
               "sum_q1_regret", "sum_q1_gap", "sum_q2_gap", "gap_states", "sum_empty"],
           "visit_totals": {k: v.tolist() for k, v in totals.items()},
           "changed_empty_hist": {k: v.tolist() for k, v in empties.items()},
           "extreme_values": extremes, "weight_stats": weight_stats,
           "arrival_eval": arrival_eval, "arrival_train_final_weights": arrival_train,
           "evaluation_event_sha256": canonical.hexdigest(), "seconds": time.perf_counter()-begin,
           "note": "Saved action replay only; training-arrival values use final frozen weights. "
                   "Q1 regret favors Stage 1 and is not independent evidence of quality."}
    path = Path("artifacts/phase617/diagnostics.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(out, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps({"paired_checkpoints": count, "cells": cells, "seconds": out["seconds"]}))


if __name__ == "__main__":
    main()
