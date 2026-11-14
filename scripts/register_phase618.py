"""Freeze inputs before evaluation; output is created once only."""

import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    prior = json.loads(Path("configs/phase616r-plan.json").read_text())
    trained = json.loads(Path("runs/phase616r-main/trained-models.json").read_text())
    sources = list(prior["source_sha256"]) + [
        "scripts/phase618_policy.py", "scripts/gate_phase618.py",
        "scripts/experiment_phase618.py", "scripts/analyze_phase618.py",
        "scripts/register_phase618.py", "scripts/analyze_phase617.py",
        "tests/test_phase618.py", "artifacts/phase618/gate.json",
    ]
    models = []
    for i in range(5):
        stage1, stage2 = prior["models"][str(i)], trained[i]
        if sha(stage1["path"]) != stage1["sha256"] or sha(stage2["path"]) != stage2["sha256"]:
            raise ValueError("Model hash mismatch")
        models.append({"stage1": stage1, "stage2": {"path": stage2["path"],
                                                      "sha256": stage2["sha256"]}})
    plan = {"baseline": "d300f5e9297bfe1fb99f11f5ba452bf88fd2f369", "models": models,
            "source_sha256": {p: sha(p) for p in sources},
            "seed_start": 261000000000000, "seed_count": 400,
            "bootstrap_seed": 262000000000000,
            "technical_seed_range": [260100000000000, 260100000000043],
            "alphas": [0, 0.1, 0.25, 1], "max_moves": 12000,
            "threshold": prior["threshold"], "node_budget": prior["node_budget"],
            "preflight_seconds": 120,
            "limits": {"seconds": 7200, "rss_bytes": 1073741824,
                       "artifact_bytes": 2000000000, "threads": 1},
            "statistics": "Three comparisons B/C/D-A: paired five-model t and common-seed "
                          "bootstrap, both Bonferroni 98.33% intervals; 5000 draws.",
            "checkpoint": "Phase 6.13R exclusive data+commit SHA; 1000-move segments; "
                          "resume only committed consecutive records; stop on orphan or lock.",
            "selection": "Exploratory only; no model or blend changes during evaluation.",
            "rounding": "Endpoints use original float32; intermediate tables use float64 "
                        "linear interpolation before two-ply evaluation."}
    target = Path("configs/phase618-plan.json")
    with target.open("x", encoding="utf-8") as f:
        json.dump(plan, f, indent=2)
        f.write("\n")
    print(f"Wrote {target}; sha256={sha(target)}")


if __name__ == "__main__":
    main()
