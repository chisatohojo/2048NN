"""Reconcile existing episode counts, pin frozen inputs, and gate evaluation."""

# ruff: noqa: E501
import sys
from pathlib import Path

from scripts.phase70_support import write_json
from scripts.phase613r_store import Store, sha
from scripts.phase716_config import nested_seeds
from scripts.phase720_config import read
from scripts.phase734_guard import ROOT, phase_seconds, research_seconds


def register():
    h = read("artifacts/phase733/phase734-handoff.json")
    r = read("artifacts/phase733/results.json")
    audit = []
    for name, row in r["training"].items():
        normal = high = partial = steps = updates = 0
        for _, record in Store(Path(row["checkpoint_path"]).parents[1] / "games").iter_records():
            normal += record["role"] == "normal"
            high += record["role"] == "high"
            partial += record["game"]["end_reason"] == "transition_budget"
            steps += record["game"]["step_count"]
            updates += len(record["updates"])
        assert (normal, high, steps, updates) == (
            row["normal_episodes"],
            row["high_episodes"],
            300000,
            300000,
        )
        cp = read(row["checkpoint_path"])
        assert cp["stats"]["transitions"] == 300000
        audit.append(
            {
                "id": name,
                "normal": normal,
                "high": high,
                "partial_included": partial,
                "real_transitions": steps,
                "TD_updates": updates,
                "episodes": normal + high,
            }
        )
    assert (
        sum(x["episodes"] for x in audit) == 5326 and sum(x["partial_included"] for x in audit) == 6
    )
    table_sum = 878 + 867 + 847 + 827 + 88 + 824 + 89 + 828 + 78
    assert table_sum == 5326
    write_json(
        ROOT / "reconciliation.json",
        {
            "runs": audit,
            "table_sum": table_sum,
            "saved_record_count": 5326,
            "completed_episodes": 5320,
            "partial_episodes": 6,
            "technical_included": False,
            "claimed5318_difference": 8,
            "explanation": "The posted table sums to5326, not5318. There are no8 missing/extra records. Six partial episodes are included, technical records are excluded. All6 models have exactly300000 real transitions and updates.",
        },
    )
    models = []
    for m in h["models"]:
        stage = 0 if m.get("training_games") == 5000 else 1 if m["arm"] == "A" else 2
        models.append(
            {
                **m,
                "arm": ("P", "A", "B")[stage],
                "stage_code": stage,
                "stage_label": ("parent A5000", "normal control", "curriculum")[stage],
            }
        )
    assert len(models) == 9 and {(m["lineage"], m["stage_code"]) for m in models} == {
        (b, s) for b in range(3) for s in range(3)
    }
    for m in models:
        assert (
            sha(Path(m["path"]).read_bytes()) == m["container_sha256"]
            and sha(Path(m["checkpoint_path"]).read_bytes()) == m["checkpoint_sha256"]
        )
    for p in read("artifacts/phase733/pools.json")["pools"]:
        assert len(p["pool"]) == 32
    ledger = read("artifacts/phase733/seed-usage-ledger.json")
    used = set()
    for k in ("acquisition", "training", "technical"):
        used.update(nested_seeds(ledger[k]))
    assert not used.intersection(h["evaluation_seeds"]) and h["evaluation_games_executed"] == 0
    assert read("artifacts/phase733/results.json")["independent_evaluation_games"] == 0
    write_json(
        ROOT / "registration.json",
        {
            **h,
            "models": models,
            "stage_codes": {"0": "P", "1": "A", "2": "B"},
            "stage_code_is_not_training_game_count": True,
            "source_handoff_sha256": sha(
                Path("artifacts/phase733/phase734-handoff.json").read_bytes()
            ),
            "episode_reconciliation_passed": True,
            "evaluation_seed_use_audit_passed": True,
            "leaf_history": "Unconfirmed: complete virtual leaf addresses were not retained; actual afterstates only",
            "success": "shared-seed paired95 lower>0 and all3 B-A lineage means>0; otherwise HOLD",
        },
    )


def gate():
    evaluation = read("artifacts/phase733/budget-gate.json")["evaluation1800_seconds"]
    reserve = {"replay_statistics": 240, "safe_stop": 150, "save": 60}
    research = research_seconds() + evaluation + sum(reserve.values())
    post = 1.2 * read(ROOT / "protection-before-resources.json")["seconds"]
    whole = phase_seconds() + evaluation + sum(reserve.values()) + post + 600
    write_json(
        ROOT / "budget-gate.json",
        {
            "passed": research <= 1750 and whole <= 6900,
            "evaluation_seconds": evaluation,
            "research_forecast_seconds": research,
            "phase_forecast_seconds": whole,
            "reserves": reserve,
            "postflight_hash_seconds": post,
            "test_build_audit_seconds": 600,
            "rss_forecast_bytes": 800000000,
            "artifact_forecast_bytes": 300000000,
            "models": 9,
            "games": 1800,
        },
    )


if __name__ == "__main__":
    {"register": register, "gate": gate}[sys.argv[1]]()
