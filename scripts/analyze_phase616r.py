"""Aggregate fixed paired development evaluation and Stage-2 training records."""

import json
from pathlib import Path

import numpy as np

from learning_2048_phase61.model import load_checkpoint
from scripts.analyze_phase612 import t_interval
from scripts.phase613r_store import Store

ROOT = Path("runs/phase616r-main")


def records(name):
    rows = []
    for ref, item in Store(ROOT / name / "records").iter_records():
        if ref["index"] != len(rows) or ref["sequence"] != 0:
            raise ValueError("Invalid record order")
        if name == "evaluation":
            p = item["result"]["prefix"]
            compact = {"id": item["id"], "elapsed": item["elapsed"], "rss": item["rss"],
                       "prefix": {"reached": p["reached"],
                                  "reached2048": any(r >= 11 for r in p["ranks"])},
                       "branches": {}}
            for c in ("A", "B"):
                if p["reached"]:
                    b = item["result"]["branches"][c]
                    compact["branches"][c] = {"win8192": any(r >= 13 for r in b["ranks"]),
                        "win16384": any(r >= 14 for r in b["ranks"]), "over": b["over"],
                        "moves": len(b["actions"]), "score": b["score"], "nodes": b["nodes"],
                        "seconds": b["seconds"]}
            rows.append(compact)
        else:
            rows.append(item)
    return rows


def summarize(rows):
    n = len(rows)//5
    if n == 0:
        raise ValueError("No complete seed block")
    rows = rows[:5*n]
    mat = np.zeros((5, n, 3), dtype=np.int64)
    result = {"games": len(rows), "seed_blocks": n, "partial": n != 400,
              "2048": 0, "4096": 0, "A": {}, "B": {}}
    branches = {"A": [], "B": []}
    for k, row in enumerate(rows):
        j, i = divmod(k, 5)
        if row["id"] != f"{j}/{i}":
            raise ValueError("Event order differs")
        p = row["prefix"]
        result["2048"] += int(p["reached2048"])
        if p["reached"]:
            result["4096"] += 1
            mat[i, j, 0] = 1
            for col, c in ((1, "A"), (2, "B")):
                b = row["branches"][c]
                branches[c].append(b)
                mat[i, j, col] = int(b["win8192"])
    for col, c in ((1, "A"), (2, "B")):
        bs = branches[c]
        wins = int(mat[:, :, col].sum())
        result[c] = {"8192_count": wins, "conditional_8192": wins/result["4096"],
            "unconditional_8192": wins/len(rows),
            "16384_count": sum(b["win16384"] for b in bs),
            "over": sum(b["over"] for b in bs), "truncated": sum(not b["over"] for b in bs),
            "mean_survival": float(np.mean([b["moves"] for b in bs])),
            "mean_score": float(np.mean([b["score"] for b in bs])),
            "nodes": sum(b["nodes"] for b in bs), "seconds": sum(b["seconds"] for b in bs),
            "moves": sum(b["moves"] for b in bs)}
    denominator = mat[:, :, 0].sum(axis=1)
    diffs = (mat[:, :, 2].sum(axis=1)-mat[:, :, 1].sum(axis=1))/denominator
    rng = np.random.default_rng(179000000000000)
    block = mat.sum(axis=0)
    draws = np.empty(5000)
    for j in range(5000):
        sample = block[rng.integers(n, size=n)].sum(axis=0)
        draws[j] = (sample[2]-sample[1])/sample[0]
    result["B_minus_A"] = {
        "pooled": float((mat[:, :, 2].sum()-mat[:, :, 1].sum())/mat[:, :, 0].sum()),
        "per_model": diffs.tolist(), "model_t95": [float(x) for x in t_interval(diffs)],
        "seed_cluster_bootstrap95": np.quantile(draws, [0.025, 0.975]).tolist(),
        "a_only": int(np.sum((mat[:, :, 1] == 1) & (mat[:, :, 2] == 0))),
        "b_only": int(np.sum((mat[:, :, 1] == 0) & (mat[:, :, 2] == 1))),
        "both": int(np.sum((mat[:, :, 1] == 1) & (mat[:, :, 2] == 1))),
        "neither": int(mat[:, :, 0].sum()-np.sum((mat[:, :, 1] == 1) | (mat[:, :, 2] == 1)))}
    return result


def main():
    train = records("train")
    plan = json.loads(Path("configs/phase616r-plan.json").read_text())
    summaries = []
    for i in range(5):
        model_records = train[i*30:(i+1)*30]
        branches, arrivals = [], 0
        for entry in model_records:
            _, meta = load_checkpoint(ROOT / "train" / entry["checkpoint"])
            for game in meta["games"]:
                arrivals += int(game["prefix"]["reached"])
                branches.extend(b for b in game["branches"] if "updates" in b)
        features = np.sum([b["afterstate_feature_updates"] for b in branches], axis=0)
        histogram = np.sum([b["abs_td_histogram"] for b in branches], axis=0)
        model_path = ROOT / "train" / model_records[-1]["checkpoint"]
        final, _ = load_checkpoint(model_path)
        source, _ = load_checkpoint(plan["models"][str(i)]["path"])
        delta = final.astype(np.float64)-source.astype(np.float64)
        summaries.append({"model": i, "source_games": len(model_records)*10,
                          "arrivals": arrivals, "branches": len(branches),
                          "updates": sum(b["updates"] for b in branches),
                          "branch_8192": sum(b["final_max_tile"] >= 8192 for b in branches),
                          "branch_16384": sum(b["final_max_tile"] >= 16384 for b in branches),
                          "mean_arrival_empty": float(np.mean(
                              [b["initial_empty"] for b in branches])),
                          "mean_final_empty": float(np.mean([b["final_empty"] for b in branches])),
                          "game_score_sum": sum(b["game_score"] for b in branches),
                          "learning_reward_sum": sum(b["learning_reward"] for b in branches),
                          "bonus_sum": sum(b["bonus"] for b in branches),
                          "feature_updates_4096_8192_16384": features.tolist(),
                          "abs_td_histogram": histogram.tolist(),
                          "max_abs_td": max(b["max_abs_td"] for b in branches),
                          "model_bytes": model_path.stat().st_size,
                          "weight_changed_count": int(np.count_nonzero(delta)),
                          "weight_mean_abs_change": float(np.mean(np.abs(delta))),
                          "weight_max_abs_change": float(np.max(np.abs(delta))),
                          "seconds": sum(b["seconds"] for b in branches)})
    rows = records("evaluation")
    validation = records("validation")
    result = {"training": summaries, "evaluation": summarize(rows),
              "validation_games": len(validation),
              "elapsed_seconds": max(r["elapsed"] for r in rows),
              "max_rss": max(r["rss"] for r in rows+validation+train)}
    out = Path("artifacts/phase616r/analysis.json")
    payload = json.dumps(result, indent=2, allow_nan=False)+"\n"
    if out.exists() and out.read_text() != payload:
        raise ValueError("Analysis differs")
    if not out.exists():
        out.write_text(payload, encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
