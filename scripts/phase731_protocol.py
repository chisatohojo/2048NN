"""Register unchanged A continuation, fresh seeds and stability criteria before training."""
# ruff: noqa: E501 -- exact protocol scope.

import sys
from bisect import bisect_left
from pathlib import Path

import numpy as np

from learning_2048.afterstate.game import unbinary
from scripts.phase70_support import write_json
from scripts.phase613r_store import Store, sha
from scripts.phase716_config import nested_seeds
from scripts.phase717_config import prior_generated_seeds
from scripts.phase720_config import read
from scripts.phase723_learning import Learner
from scripts.phase728_run import CollectionLearner
from scripts.phase731_guard import BASE, ROOT, phase_seconds, research_seconds

START = 2**127 + 731000000000


def register():
    assert CollectionLearner.observe is Learner.observe
    hand = read("artifacts/phase729/phase730-handoff.json")
    parents = sorted((m for m in hand["models"] if m.get("arm") == "A"), key=lambda m: m["lineage"])
    assert len(parents) == 3
    history = set(prior_generated_seeds(read("configs/phase716-plan.json")))
    files = set(Path("configs").glob("*.json"))
    for pattern in ("*seed*.json", "*plan*.json", "*handoff*.json", "registration.json"):
        files.update(p for p in Path("artifacts").rglob(pattern) if "phase731" not in p.parts)
    for p in files:
        history.update(nested_seeds(read(p)))
    for n in (717, 718, 719, 720):
        plan = read(f"configs/phase{n}-plan.json")
        history.update(range(plan["technical_seed_base"], plan["technical_seed_base"] + 100000))
        for r in plan.get("lineages", []):
            history.update(range(r["seed_base"], r["seed_base"] + 10000))
    specs = []
    baseline = []
    for b, m in enumerate(parents):
        assert sha(Path(m["path"]).read_bytes()) == m["container_sha256"]
        assert sha(Path(m["checkpoint_path"]).read_bytes()) == m["checkpoint_sha256"]
        cp = read(m["checkpoint_path"])
        assert cp["complete_games"] == 3500 and cp["active"] is None and cp["collection_depth"] == 1
        learner = CollectionLearner(cp["learner"]["spec"], read("artifacts/phase723/plan.json"))
        learner.restore(cp["learner"])
        assert sha(learner.raw()) == m["model_sha256"] and learner.steps == learner.updates
        m = {**m, "spec": cp["learner"]["spec"]}
        seeds = list(range(START + b * 1000000, START + b * 1000000 + 1500))
        specs.append(
            {"id": f"phase731-A-{b}", "block": b, "depth": 1, "parent": m, "game_seeds": seeds}
        )
        write_json(
            ROOT / f"parent-addresses-{b}.json",
            {
                "hits_uint32_zlib": cp["address_hits"],
                "pattern_rank_counts": cp["pattern_rank_counts"],
                "steps": learner.steps,
            },
        )
        values, errors = [], []
        for _, r in Store(Path(m["path"]).parents[1] / "games").iter_records():
            values.extend(u["value"] for u in r["updates"])
            errors.extend(u["target"] - u["value"] for u in r["updates"])
        # Original 100-game means and errors are already sealed in Phase730's diagnosis.
        blocks = read("artifacts/phase730/training-diagnosis.json")["conditions"][m["id"]]["blocks"]
        baseline.append(
            {
                "lineage": b,
                "max_block_mean_abs_value": max(abs(r["mean_prediction"]) for r in blocks),
                "max_block_mean_abs_TD": max(r["mean_abs_TD"] for r in blocks),
                "value_quantiles": np.quantile(values, [0, 0.01, 0.5, 0.95, 0.99, 1]).tolist(),
                "abs_value_max": float(np.abs(values).max()),
                "abs_TD_quantiles": np.quantile(np.abs(errors), [0.5, 0.95, 0.99, 1]).tolist(),
                "abs_TD_max": float(np.abs(errors).max()),
                "weight_max_abs": float(
                    np.abs(np.frombuffer(unbinary(read(m["path"])["weights"]), np.float32)).max()
                ),
            }
        )
    evaluation = list(range(START + 200000000, START + 200000200))
    bootstrap = START + 300000000
    fresh = {seed for s in specs for seed in s["game_seeds"]} | set(evaluation) | {bootstrap}
    assert len(fresh) == 4701 and not fresh & history
    ordered = sorted(fresh)
    for row in read("artifacts/phase70/legacy-seed-ledger.json")["entries"]:
        for lo, hi in row["exact_recorded_intervals_inclusive"]:
            index = bisect_left(ordered, lo)
            assert index == len(ordered) or ordered[index] > hi
    stability = {
        "window_updates": 4096,
        "warn_mean_abs_value": 3 * max(r["max_block_mean_abs_value"] for r in baseline),
        "warn_mean_abs_TD": 5 * max(r["max_block_mean_abs_TD"] for r in baseline),
        "stop_mean_abs_value": max(300, 10 * max(r["max_block_mean_abs_value"] for r in baseline)),
        "stop_mean_abs_TD": max(30, 30 * max(r["max_block_mean_abs_TD"] for r in baseline)),
        "stop_point_abs_value": max(1000, 20 * max(r["abs_value_max"] for r in baseline)),
        "stop_point_abs_TD": max(1000, 20 * max(r["abs_TD_max"] for r in baseline)),
        "stop_weight_max_abs": max(500, 20 * max(r["weight_max_abs"] for r in baseline)),
        "action": "Warnings record only; stop saves full state, no clipping/reinitialization/hyperparameter change; existing1e6 prediction and time/RSS/disk limits remain",
    }
    write_json(
        ROOT / "registration.json",
        {
            "baseline": BASE,
            "specs": specs,
            "start_games": 3500,
            "finish_games": 5000,
            "milestones": [4000, 5000],
            "additional_training_games": 4500,
            "evaluation_seeds": evaluation,
            "bootstrap_seed": bootstrap,
            "bootstrap_draws": 20000,
            "primary": "5000-3500",
            "secondary": ["3500-3000", "4000-3500", "5000-4000", "5000-3000"],
            "evaluation_conditions": {
                "models": 12,
                "games": 2400,
                "games_per_model": 200,
                "depth": 2,
                "epsilon": 0,
                "weight_updates": False,
                "step_cap": 12000,
            },
            "statistics": "20000 shared-seed paired percentile95%; separate3-lineage t(df2) reference95%; one primary, secondary descriptive unadjusted",
            "learner_source_sha256": sha(Path("scripts/phase723_learning.py").read_bytes()),
            "collection_source_sha256": sha(Path("scripts/phase728_run.py").read_bytes()),
            "implementation": "Verified CollectionLearner depth1 and unchanged inherited online TD; monitoring only",
            "rng": "Restore exact parent learner/global RNG; each new game independent registered environment seed; no reseeding exploration",
            "stability": stability,
            "A_reference": baseline,
            "seed_audit": {
                "overlap": 0,
                "historical_values": len(history),
                "historical_files": len(files),
            },
            "mode_rule": "I if training+evaluation fits all gates; II if training only fits; otherwise HOLD. Freeze before formal results.",
            "safe_stop": {
                "research_seconds": 1650,
                "phase_seconds": 6500,
                "rss_bytes": 950000000,
                "artifact_bytes": 1800000000,
            },
        },
    )
    write_json(
        ROOT / "compatibility-audit.json",
        {
            "parents": 3,
            "parent_games": 3500,
            "parent_hashes_verified": True,
            "A_only": True,
            "observe_identity": True,
            "new_technical_games": 0,
        },
    )


def gate():
    training = read("artifacts/phase729/results.json")["training"]
    a = [r for n, r in training.items() if "-A-" in n]
    cpu = sum(r["incremental_cpu_seconds"] for r in a) * 3 * 2
    wall = sum(r["incremental_wall_seconds"] for r in a) * 3 * 2
    moves = sum(r["additional_steps"] for r in a) * 3 * 2
    evaluated = [
        r
        for r in read("artifacts/phase730/results.json")["conditions"].values()
        if r["model"]["arm"] in ("D", "A")
    ]
    evaluation = (
        2400
        * max(r["mean_moves"] for r in evaluated)
        * 2
        * max(r["mean_inference_ms"] for r in evaluated)
        / 1000
    )
    reserve = {"monitoring_checkpoint": 120, "all_replays_statistics": 240, "safe_stop": 150}
    research_training = research_seconds() + wall + sum(reserve.values())
    research_full = research_training + evaluation
    post = 1.2 * max(
        read(ROOT / "protection-before-resources.json")["seconds"],
        read("artifacts/phase730/protection-after-resources.json")["seconds"],
    )
    phase_training = phase_seconds() + wall + sum(reserve.values()) + post + 600
    phase_full = phase_training + evaluation
    game_bytes = sum(
        p.stat().st_size
        for s in read(ROOT / "registration.json")["specs"]
        for p in (Path(s["parent"]["path"]).parents[1] / "games").glob("*")
        if p.is_file()
    )
    replay = int(game_bytes * 6 * 1.15)
    checkpoint = (
        sum(
            Path(s["parent"]["checkpoint_path"]).stat().st_size
            + Path(s["parent"]["path"]).stat().st_size
            for s in read(ROOT / "registration.json")["specs"]
        )
        * 2
    )
    capacity = replay + checkpoint + 150000000
    eval_bytes = int(
        sum(p.stat().st_size for p in Path("runs/phase730/evaluation").rglob("*") if p.is_file())
        * 2400
        / 1800
        * 3
    )
    fits_training = research_training <= 1750 and phase_training <= 6900 and capacity <= 2 * 1024**3
    fits_full = (
        research_full <= 1750 and phase_full <= 6900 and capacity + eval_bytes <= 2 * 1024**3
    )
    mode = "I" if fits_full else "II" if fits_training else "HOLD"
    write_json(
        ROOT / "budget-gate.json",
        {
            "mode": mode,
            "passed": mode != "HOLD",
            "training_cpu_forecast_seconds": cpu,
            "training_wall_forecast_seconds": wall,
            "forecast_operations": moves,
            "growth_factor": 2,
            "evaluation2400_forecast_seconds": evaluation,
            "research_training_seconds": research_training,
            "research_full_seconds": research_full,
            "phase_training_seconds": phase_training,
            "phase_full_seconds": phase_full,
            "postflight_hash_seconds": post,
            "test_build_final_audit_seconds": 600,
            "reserves_seconds": reserve,
            "training_artifact_forecast_bytes": capacity,
            "full_artifact_forecast_bytes": capacity + eval_bytes,
            "replay_forecast_bytes": replay,
            "checkpoint_model_forecast_bytes": checkpoint,
            "rss_forecast_bytes": 750000000,
            "formal_training_results_seen": False,
            "fixed_before_formal_training": True,
        },
    )


if __name__ == "__main__":
    {"register": register, "gate": gate}[sys.argv[1]]()
