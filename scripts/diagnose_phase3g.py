"""Descriptive, paired-seed association of endpoint experience and effect differences."""

import argparse
import json
from pathlib import Path

import numpy as np

from learning_2048_phase3f.experiment import SEEDS
from learning_2048_phase14.protocol import sha, write_json


def metrics(d):
    return {
        "behavior_win_rate": d["wins"] / d["games"],
        "behavior_mean_score": d["score_sum"] / d["games"],
        "mean_steps_per_game": d["steps"] / d["games"],
        "mean_empty_cells_per_decision": sum(i * n for i, n in enumerate(d["empty_cells_hist"]))
        / d["steps"],
    }


def diagnose(artifacts):
    source = artifacts / "study-summary.json"
    s = json.loads(source.read_text())
    records = []
    for i, seed in enumerate(SEEDS):
        a = metrics(s["training"]["p0"]["per_seed"][str(seed)])
        b = metrics(s["training"]["p1"]["per_seed"][str(seed)])
        effects = {
            f"infer{bonus}": s["comparisons"]["won"][f"interaction_infer{bonus}_p1_minus_p0"][
                "learning_seed_means"
            ][i]
            for bonus in (0, 4096)
        }
        records.append(
            {
                "learning_seed": seed,
                "experience_p0": a,
                "experience_p1": b,
                "experience_p1_minus_p0": {key: b[key] - a[key] for key in a},
                "update_effect_p1_minus_p0": effects,
            }
        )
    associations = {}
    for bonus in (0, 4096):
        y = np.array([r["update_effect_p1_minus_p0"][f"infer{bonus}"] for r in records])
        for key in records[0]["experience_p1_minus_p0"]:
            x = np.array([r["experience_p1_minus_p0"][key] for r in records])
            associations[f"infer{bonus}/{key}"] = (
                float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else None
            )
    result = {
        "source_sha256": sha(source),
        "n_paired_learning_seeds": len(records),
        "records": records,
        "pearson_correlations": associations,
        "interpretation": "Exploratory descriptive association; ten paired seeds, "
        "no multiplicity correction, no causal or significance claim. "
        "Teacher changes may alter the entire experience distribution and update count.",
    }
    write_json(artifacts / "experience-associations.json", result)
    print(json.dumps(associations, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifacts", type=Path, default=Path("artifacts/phase3g"))
    diagnose(p.parse_args().artifacts)
