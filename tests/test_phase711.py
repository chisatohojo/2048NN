"""Check fixed milestone export and paired scale analysis."""

from learning_2048.afterstate.game import binary
from learning_2048.afterstate.value import initialize
from learning_2048.gen2.live_archive import pair
from scripts import phase711_run as study
from scripts.analyze_phase711 import comparisons, tile_differences
from scripts.phase613r_store import Store, sha
from scripts.phase710_experiment import checkpoint_identity


def test_exports_exact_checkpoint_weights_without_rewriting(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "RUN", tmp_path)
    spec = {"id": "example"}
    plan = {"milestones": [2, 4]}
    identity = checkpoint_identity(plan, spec, "test")
    root = tmp_path / spec["id"]
    store = Store(root / "checkpoints")
    Store(root / "models").save(0, 0, {"id": "initial"})
    for i, completed in enumerate((2, 4)):
        store.save(
            i,
            0,
            {
                "id": f"state-{i}",
                "schema_version": 1,
                "identity": identity,
                "complete_games": completed,
                "active": None,
                "games": [{"game": {"generation": n}} for n in range(completed - 2, completed)],
                "learner": {"online": binary(initialize(i + 1)), "steps": completed * 5},
            },
        )
    study.export_milestones(plan, spec, "test")
    first = pair(root / "milestones", 2, 0)
    assert first["sha256"] == sha(initialize(1)) and first["steps"] == 10
    marker = root / "milestones" / "00002-00000.commit"
    mtime = marker.stat().st_mtime_ns
    study.export_milestones(plan, spec, "test")
    assert marker.stat().st_mtime_ns == mtime
    assert pair(root / "milestones", 4, 0)["sha256"] == sha(initialize(2))


def test_scale_analysis_uses_same_seed_and_distinguishes_depth():
    plan = {
        "evaluation_seeds": [11, 22, 33],
        "bootstrap_seed": 44,
        "bootstrap_draws": 30,
        "lineages": [{"id": name} for name in "abc"],
    }
    scores = {
        f"{name}-{age}-{depth}": {
            "score": [i * 200 + (age // 1000) * 10 + depth * 4 for i in range(3)],
            "2048": [int(age == 5000), 0, 1],
            "4096": [0, 0, 0],
        }
        for name in "abc"
        for age in (1000, 5000)
        for depth in (1, 2)
    }
    summary = comparisons(plan, scores)
    assert summary["scale_depth2"]["shared_seed_bootstrap"]["mean_difference"] == 40
    assert summary["depth_5000"]["shared_seed_bootstrap"]["mean_difference"] == 4
    assert tile_differences(plan, scores)["2048"]["by_lineage"][0]["positive"] == 1
