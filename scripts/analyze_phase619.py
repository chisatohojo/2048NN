"""Read-only power gate using the existing Phase 6.18 paired outcomes."""

import json
import math
import os
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np  # noqa: E402

from scripts.analyze_phase68_portable import StudentT  # noqa: E402
from scripts.experiment_phase618 import verify  # noqa: E402
from scripts.phase613r_store import Store  # noqa: E402

GRID = (1000, 2000, 4000, 8000, 16000, 32000, 64000)
REPS = 5000
RNG_SEED = 263000000000000


def matrix_from_store(root, plan):
    matrix = np.zeros((400, 5, 4), np.int64)
    count = arrivals = 0
    for ref, row in Store(root).iter_records():
        if not row["complete"]:
            continue
        j, i = divmod(count, 5)
        if (ref["index"] != count or row["id"] != f"{j}/{i}"
                or row["seed"] != plan["seed_start"]+j or row["model"] != i):
            raise ValueError("Duplicate or missing record")
        if row["prefix"]["reached"]:
            a = int(any(rank >= 13 for rank in row["A"]["ranks"]))
            b = int(any(rank >= 13 for rank in row["C"]["ranks"]))
            matrix[j, i, 2*a+b] = 1
            arrivals += 1
        count += 1
    if count != 2000 or arrivals != 997:
        raise ValueError("Incomplete 6.18 data")
    return matrix


def iid_n(discordance, effect, power_z):
    # Large-sample paired test; assumes independent arrivals and fixed discordance.
    return math.ceil(((1.959963984540054*math.sqrt(discordance)
                       + power_z*math.sqrt(discordance-effect**2))/effect)**2)


def scenario(matrix, target):
    counts = matrix.sum(axis=(0, 1)).astype(float)
    total = counts.sum()
    change = target - (counts[1]-counts[2])/total
    if change >= 0:
        return {"direction": "increase", "p10_to_11": change*total/(2*counts[2]),
                "p00_to_01": change*total/(2*counts[0])}
    # The observed both-success cell is empty. This tiny correction preserves
    # discordance but shifts A's marginal by half the target adjustment.
    return {"direction": "decrease", "p01_to_10": -change*total/(2*counts[1])}


def simulate(matrix, seeds, target, reps, rng):
    probs = scenario(matrix, target)
    samples = rng.multinomial(seeds, np.full(400, 1/400), size=reps)
    counts = (samples @ matrix.reshape(400, 20)).reshape(reps, 5, 4)
    n00, n01, n10 = [counts[:, :, i].copy() for i in range(3)]
    if probs["direction"] == "increase":
        n10 -= rng.binomial(n10, probs["p10_to_11"])
        n01 += rng.binomial(n00, probs["p00_to_01"])
    else:
        x = rng.binomial(n01, probs["p01_to_10"])
        n01 -= x
        n10 += x
    differences = (n01-n10)/counts.sum(axis=2)
    means = differences.mean(axis=1)
    se = differences.std(axis=1, ddof=1)/math.sqrt(5)
    width = StudentT.ppf(.975, 4)*se
    positive = means > width
    power = float(positive.mean())
    return {"positive_power": power, "mc_se": math.sqrt(power*(1-power)/reps),
            "median_ci": [float(np.median(means-width)), float(np.median(means+width))],
            "median_half_width": float(np.median(width))}


def analyze(matrix, elapsed, bytes_used):
    cells = matrix.sum(axis=0)
    totals = cells.sum(axis=0)
    n = cells.sum(axis=1)
    effects = (cells[:, 1]-cells[:, 2])/n
    rng = np.random.default_rng(RNG_SEED)
    draws = rng.integers(400, size=(5000, 400))
    pooled = matrix.sum(axis=1)
    sampled = pooled[draws].sum(axis=1)
    seed_diffs = (sampled[:, 1]-sampled[:, 2])/sampled.sum(axis=1)
    simulations = {}
    for target in (.008, .01, .02):
        simulations[str(target)] = {
            "transition": scenario(matrix, target),
            "grid": {str(k): simulate(matrix, k, target, REPS, rng) for k in GRID},
        }
    q = float((totals[1]+totals[2])/totals.sum())
    iid = {str(target): {"80pct": iid_n(q, target, .8416212335729143),
                         "90pct": iid_n(q, target, 1.2815515655446004)}
           for target in (.008, .01, .02)}
    tcrit = StudentT.ppf(.975, 4)
    mean, sd = float(effects.mean()), float(effects.std(ddof=1))
    se = sd/math.sqrt(5)
    baseline_preflight = 120
    conservative_seconds = baseline_preflight + (elapsed-baseline_preflight)*2.5
    conservative_bytes = math.ceil(bytes_used*2.5)
    return {"games": 2000, "arrivals": int(totals.sum()),
            "cells_00_01_10_11": totals.tolist(), "model_cells": cells.tolist(),
            "model_effects": effects.tolist(), "model_sd": sd,
            "model_t95": [mean-tcrit*se, mean+tcrit*se],
            "common_seed_bootstrap95": np.quantile(seed_diffs, [.025, .975]).tolist(),
            "discordance": q, "iid_arrivals_required": iid,
            "iid_normal_start_games_required": {k: {p: math.ceil(v/.4985)
                                                       for p, v in x.items()}
                                                for k, x in iid.items()},
            "simulation": simulations, "replicates": REPS, "simulation_seed": RNG_SEED,
            "cost": {"historical_4_arm_elapsed_seconds_including_120s": elapsed,
                     "historical_4_arm_bytes": bytes_used,
                     "candidate_normal_games": 5000,
                     "expected_arrivals": 5000*997/2000,
                     "expected_branch_games": 2*5000*997/2000,
                     "four_arm_upper_proxy_seconds": conservative_seconds,
                     "four_arm_upper_proxy_bytes": conservative_bytes,
                     "note": "2.5 times measured four-arm cost with one preflight; "
                             "conservative proxy, not a CPU-time measurement."},
            "simulation_note": "Resample 400 common seed clusters with five empirical models; "
                "independent conversions preserve expected discordance, and baseline marginal "
                "except for the tiny -0.0024pp adjustment to exactly +0.8pp. "
                "Conversion probabilities are shared but model effects can shift by different "
                "amounts because their category proportions differ. Two-sided 5% five-model t, "
                "positive rejection only. Fixed-model power is conditional on empirical "
                "heterogeneity and does not imply generalization to new trained models."}


def main():
    plan = json.loads(Path("configs/phase618-plan.json").read_text())
    verify(plan)
    matrix = matrix_from_store("runs/phase618-main/records", plan)
    prior = json.loads(Path("artifacts/phase618/analysis.json").read_text())
    cells = matrix.sum(axis=(0, 1))
    if (prior["games"] != 2000 or prior["reached4096"] != int(matrix.sum())
            or prior["conditions"]["A"]["win"] != int(cells[2]+cells[3])
            or prior["conditions"]["C"]["win"] != int(cells[1]+cells[3])):
        raise ValueError("Mismatch with 6.18 analysis")
    size = sum(p.stat().st_size for p in Path("runs/phase618-main").rglob("*") if p.is_file())
    result = analyze(matrix, prior["evaluation_elapsed"], size)
    verify(plan)
    out = Path("artifacts/phase619/analysis-v2.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
