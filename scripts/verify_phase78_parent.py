"""Check the frozen archive and test the real 99-to-100 transition and resumption."""

from learning_2048.gen2.live_archive import pair
from learning_2048.gen2.replay import require
from learning_2048.gen2.sweep_archive import game_folder
from learning_2048.gen2.sweep_live import SweepLive
from scripts.phase70_support import write_json
from scripts.phase75_analyze import training
from scripts.phase75_run import StopRequested
from scripts.phase76_run import committed_plan as committed_parent_plan
from scripts.phase78_run import (
    ARTIFACTS,
    PARENT,
    ROOT,
    committed_plan,
    parent_checkpoint,
)
from scripts.phase78_train import ContinuationTrainer, parent_transition
from scripts.phase613r_store import encode, sha


def main():
    plan, commit = committed_plan()
    _, parent_commit = committed_parent_plan()
    parent = parent_checkpoint(plan)
    old = training(PARENT, parent[0]["plan"])
    parent = parent_checkpoint(plan, ancestry=old["ancestry"])
    require(old["transitions_verified"] == 99, "Parent history is incomplete")
    expected, roots, rng = parent_transition(*parent)
    expected_pop = [p.record() for p in expected]
    require(
        [p.generation for p in expected] == [100] * 32 and len(roots) == 32,
        "Wrong first continuation generation",
    )
    trial = {
        "population_size": 32,
        "step_cap": 8,
        "generation_seeds": [[s] for s in plan["technical_seeds"]],
    }
    technical = ROOT / "technical"
    technical.mkdir(exist_ok=True)
    a, b = technical / "uninterrupted", technical / "resumed"

    def engine(root, guard):
        return ContinuationTrainer(root, trial, SweepLive(root.name, 32, 1), guard, parent)

    complete = engine(a, lambda: None).run()
    sentinel = game_folder(b, 101) / "00101-00003.commit"

    def abort():
        if sentinel.exists():
            raise StopRequested("Technical interruption after committed game")

    try:
        engine(b, abort).run()
    except StopRequested:
        pass
    else:
        raise RuntimeError("Technical interruption did not happen")
    earlier = {
        path.relative_to(b): (path.stat().st_mtime_ns, sha(path.read_bytes()))
        for path in b.rglob("*")
        if path.is_file()
    }
    restarted = engine(b, lambda: None).run()
    require(complete == restarted, "Continuation resume digest differs")
    for relative, (mtime, checksum) in earlier.items():
        path = b / relative
        require(
            path.stat().st_mtime_ns == mtime and sha(path.read_bytes()) == checksum,
            "A committed record was written again",
        )
    for g in (100, 101):
        p, q = (pair(root / "populations", g, 0) for root in (a, b))
        require(
            all(p[k] == q[k] for k in ("population", "rng", "founders", "events")),
            "Technical population or ancestry differs",
        )
        for slot in range(32):
            p, q = (pair(game_folder(root, g), g, slot)["game"] for root in (a, b))
            require(p == q, "Technical game does not match")
    first = pair(a / "populations", 100, 0)
    require(
        first["population"] == expected_pop
        and first["rng"] == rng.bit_generator.state
        and first["founders"] == roots
        and first["transition"]["generation"] == 99,
        "First continuation checkpoint did not inherit the full expected parent state",
    )
    require(parent_checkpoint(plan) == parent, "Parent mutated during preflight")
    write_json(
        ARTIFACTS / "parent-audit.json",
        {
            "registered_source_commit": commit,
            "parent_source_commit": parent_commit,
            "parent_id": PARENT.name,
            "parent_training_games_replayed": 12800,
            "checkpoint_hashes": plan["parent_checkpoint"],
            "parent_completed_before_reproduction": True,
            "parent_founder_counts": old["generations"][-1]["diversity"]["founder_descendants"],
            "initial_child_population_sha256": sha(encode(expected_pop)),
            "initial_child_rng_sha256": sha(encode(rng.bit_generator.state)),
            "parent_unchanged": True,
            "uninterrupted_equals_resumed": True,
            "technical_games_compared": complete["games"],
            "technical_games_executed": 2 * complete["games"],
            "committed_files_preserved_on_resume": len(earlier),
        },
    )


if __name__ == "__main__":
    main()
