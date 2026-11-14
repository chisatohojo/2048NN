"""Read-only paired analysis and conditional planning simulation; no new games."""

import json
import math
import os
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np  # noqa: E402

from scripts.analyze_phase68_portable import StudentT  # noqa: E402
from scripts.analyze_phase614 import events  # noqa: E402
from scripts.phase613r_store import Store  # noqa: E402

OUT = Path("artifacts/phase615/analysis.json")
GRID = (400, 800, 1600, 3200, 4096, 6400, 12800, 25600, 51200)
IID_GRID = (500, 1000, 2000, 4000, 8000, 16000)
REPS = 5000
SEED = 155000000000000


def matrix_from_rows(rows):
    if len(rows) != 2000:
        raise ValueError("Expected 400 complete seed blocks")
    matrix = np.zeros((400, 5, 4), dtype=np.int64)
    for k, row in enumerate(rows):
        j, i = divmod(k, 5)
        if row["id"] != f"{j}/{i}" or row["seed"] != 151000000000000+j:
            raise ValueError("Invalid seed or ID")
        if row["reached_4096"]:
            a = int(row["branches"]["A"]["reached_8192"])
            b = int(row["branches"]["B"]["reached_8192"])
            matrix[j, i, 2*a+b] = 1
    if int(matrix.sum()) != 973:
        raise ValueError("Expected 973 paired arrivals")
    return matrix


def transition_probabilities(matrix, target):
    counts = matrix.sum(axis=(0, 1)).astype(float)
    total = counts.sum()
    observed = (counts[1]-counts[2])/total
    change = target-observed
    # Preserve A's marginal and expected discordance by balancing two conversions.
    if change >= 0:
        p10 = change*total/(2*counts[2])
        p00 = change*total/(2*counts[0])
        if max(p10, p00) > 1:
            raise ValueError("Target is infeasible under fixed discordance")
        return {"direction": "increase", "p10_to_11": p10, "p00_to_01": p00}
    p01 = -change*total/(2*counts[1])
    p11 = -change*total/(2*counts[3])
    if max(p01, p11) > 1:
        raise ValueError("Target is infeasible under fixed discordance")
    return {"direction": "decrease", "p01_to_00": p01, "p11_to_10": p11}


def simulate(matrix, seeds, target, reps, rng):
    probs = transition_probabilities(matrix, target)
    categories = matrix.reshape(400, 20)
    samples = rng.multinomial(seeds, np.full(400, 1/400), size=reps)
    counts = (samples @ categories).reshape(reps, 5, 4)
    n00, n01, n10, n11 = [counts[:, :, i].copy() for i in range(4)]
    if probs["direction"] == "increase":
        x = rng.binomial(n10, probs["p10_to_11"])
        y = rng.binomial(n00, probs["p00_to_01"])
        n10 -= x
        n01 += y
    else:
        x = rng.binomial(n01, probs["p01_to_00"])
        y = rng.binomial(n11, probs["p11_to_10"])
        n01 -= x
        n10 += y
    totals = counts.sum(axis=2)
    if np.any(totals == 0):
        raise ValueError("Insufficient arrivals for one model")
    differences = (n01-n10)/totals
    means = differences.mean(axis=1)
    se = differences.std(axis=1, ddof=1)/math.sqrt(5)
    critical = StudentT.ppf(0.975, 4)
    success = np.abs(means) > critical * se
    # Report the directional benefit, excluding statistically significant harm.
    positive = success & (means > 0)
    return {"positive_power": float(positive.mean()),
            "two_sided_rejection": float(success.mean()),
            "mc_se": float(math.sqrt(positive.mean()*(1-positive.mean())/reps)),
            "per_model_mean_difference": differences.mean(axis=0).tolist()}


def iid_simulate(matrix, arrivals, target, reps, rng):
    probabilities = matrix.sum(axis=(0, 1)).astype(float)
    probabilities /= probabilities.sum()
    move = transition_probabilities(matrix, target)
    if move["direction"] == "increase":
        x = probabilities[2] * move["p10_to_11"]
        y = probabilities[0] * move["p00_to_01"]
        probabilities += np.array([-y, y, -x, x])
    else:
        x = probabilities[1] * move["p01_to_00"]
        y = probabilities[3] * move["p11_to_10"]
        probabilities += np.array([x, -x, y, -y])
    counts = rng.multinomial(arrivals, probabilities, size=reps)
    discordant = counts[:, 1] + counts[:, 2]
    z = np.divide(counts[:, 1]-counts[:, 2], np.sqrt(discordant),
                  out=np.zeros(reps), where=discordant > 0)
    power = float((z > 1.959963984540054).mean())
    return {"positive_power": power, "mc_se": math.sqrt(power*(1-power)/reps)}


def main():
    rows = events()
    matrix = matrix_from_rows(rows)
    paired = matrix.sum(axis=0)
    model_data = []
    for i in range(5):
        group = [r for r in rows if r["model"] == i and r["reached_4096"]]
        cells = paired[i].tolist()
        a_moves = sum(r["branches"]["A"]["steps"] for r in group)
        b_moves = sum(r["branches"]["B"]["steps"] for r in group)
        a_seconds = sum(r["branches"]["A"]["seconds"] for r in group)
        b_seconds = sum(r["branches"]["B"]["seconds"] for r in group)
        model_data.append({"model": i, "cells_00_01_10_11": cells, "n": sum(cells),
            "difference": (cells[1]-cells[2])/sum(cells),
            "a_ms_per_move": 1000*a_seconds/a_moves, "b_ms_per_move": 1000*b_seconds/b_moves,
            "a_seconds": a_seconds, "b_seconds": b_seconds})
    totals = paired.sum(axis=0)
    discordant = int(totals[1]+totals[2])
    k = int(min(totals[1], totals[2]))
    mcnemar = min(1.0, 2*sum(math.comb(discordant, x) for x in range(k+1))/2**discordant)
    loo = []
    for i in range(5):
        other = totals-paired[i]
        loo.append({"excluded_model": i, "n": int(other.sum()),
                    "difference": float((other[1]-other[2])/other.sum())})
    differences = np.array([m["difference"] for m in model_data])
    rng = np.random.default_rng(SEED)
    simulations = {}
    for target in (0.01, 0.02, 0.03):
        simulations[str(target)] = {"transitions": transition_probabilities(matrix, target),
            "grid": {str(n): simulate(matrix, n, target, REPS, rng) for n in GRID}}
    expected_seed_arrivals = matrix.sum()/400
    actual_elapsed = max(r["elapsed"] for r in rows)
    preflight = 120
    wall_per_game = (actual_elapsed-preflight)/len(rows)
    total_bytes = sum(p.stat().st_size for p in Path("runs/phase614-main").rglob("*")
                      if p.is_file())
    bytes_per_game = total_bytes/len(rows)
    feasible_games_time = int((7200-preflight)/wall_per_game)//5*5
    feasible_games_2gib = int((2**31)/bytes_per_game)//5*5
    prefix_seconds = 0.0
    for _, state in Store("runs/phase614-main/records").iter_records():
        if "_event" in state:
            prefix_seconds += state["prefix"]["seconds"]
    iid_rng = np.random.default_rng(SEED+1)
    iid = {str(target): {str(n): iid_simulate(matrix, n, target, REPS, iid_rng)
                         for n in IID_GRID} for target in (0.01, 0.02, 0.03)}
    result = {"seed": SEED, "replicates": REPS, "seed_grid": GRID,
        "event_count": len(rows), "arrivals": int(totals.sum()),
        "cells_00_01_10_11": totals.tolist(), "models": model_data,
        "mcnemar_exact_two_sided_naive": mcnemar,
        "mcnemar_note": "Descriptive only: ignores common-seed clustering and model uncertainty.",
        "leave_one_model_out": loo, "model_sd_difference": float(differences.std(ddof=1)),
        "model_mean_difference": float(differences.mean()), "simulations": simulations,
        "iid_reference_simulations": iid,
        "cost": {"preflight_seconds": preflight, "elapsed_seconds": actual_elapsed,
            "wall_seconds_per_game": wall_per_game, "prefix_segment_seconds": prefix_seconds,
            "a_segment_seconds": sum(x["a_seconds"] for x in model_data),
            "b_segment_seconds": sum(x["b_seconds"] for x in model_data),
            "total_checkpoint_bytes": total_bytes, "bytes_per_game": bytes_per_game,
            "arrivals_per_seed_cluster": expected_seed_arrivals,
            "games_in_2h_wall_only": feasible_games_time,
            "games_under_2gib_storage_only": feasible_games_2gib,
            "note": "Single-thread measured wall extrapolation; CPU time was not recorded."},
        "simulation_note": "Resample 400 shared seed clusters; keep five empirical models fixed. "
            "Independent random conversions keep A marginal and expected discordance fixed. "
            "Power uses positive two-sided model t test; no new games or models. "
            "Not an unconditional power guarantee or a model-population simulation. "
            "IID reference uses an uncorrected normal McNemar statistic and ignores clustering."}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(result, indent=2, allow_nan=False)+"\n"
    if OUT.exists() and OUT.read_text() != payload:
        raise ValueError("Existing output differs")
    if not OUT.exists():
        OUT.write_text(payload, encoding="utf-8")
    print(json.dumps({"models": model_data, "mcnemar": mcnemar, "loo": loo,
                      "cost": result["cost"], "simulation_power": {
                          x: {n: v["positive_power"] for n, v in y["grid"].items()}
                          for x, y in simulations.items()}}))


if __name__ == "__main__":
    main()
