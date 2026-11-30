"""Check the frozen archive and test the real 499-to-500 transition and resumption."""

from collections import Counter

from learning_2048.gen2.evolution import Individual
from learning_2048.gen2.game import event
from learning_2048.gen2.live_archive import layout, pair
from learning_2048.gen2.replay import decode_game, require
from learning_2048.gen2.sweep_archive import game_folder
from learning_2048.gen2.sweep_live import SweepLive
from scripts.phase70_support import write_json
from scripts.phase71_trial import aggregate, game_id
from scripts.phase73_train import semantic_result
from scripts.phase74_train import representative
from scripts.phase75_run import StopRequested
from scripts.phase78_run import committed_plan as committed_parent_plan
from scripts.phase79_run import (
    ARTIFACTS,
    PARENT,
    ROOT,
    committed_plan,
    parent_checkpoint,
)
from scripts.phase79_train import FIRST, ContinuationTrainer, parent_transition
from scripts.phase613r_store import encode, sha


def parent_summary(parent):
    state, result, _ = parent
    g = FIRST - 1
    path = game_folder(PARENT, g)
    seeds = state["plan"]["generation_seeds"][-1]
    cap = state["plan"]["step_cap"]
    slots = [(g, slot) for slot in range(128)]
    require(layout(path.parent, path.name) == slots, "Parent boundary game gap")
    rows = []
    for _, slot in slots:
        row = pair(path, g, slot)
        game = row["game"]
        member = state["population"][slot // 4]
        require(
            row["id"] == game_id(g, slot)
            and row["genome_sha256"] == member["sha256"]
            and game["generation"] == g
            and game["individual_id"] == member["id"]
            and game["seed"] == seeds[slot % 4],
            "Frozen boundary game identity differs",
        )
        decode_game(game, cap)
        rows.append(row)
    historical = pair(PARENT / "results", g - 1, 0)["report"]["historical_best"]
    population = [Individual.restore(member) for member in state["population"]]
    _, report, events, best = aggregate(population, rows, seeds, historical)
    require(
        semantic_result(result)
        == semantic_result(
            {
                "report": report,
                "events": [*events, event("generation_evaluated", generation=g)],
                "representative": representative(best, cap),
            }
        ),
        "Parent fitness does not match its saved games",
    )


def main():
    plan, commit = committed_plan()
    _, parent_commit = committed_parent_plan()
    parent = parent_checkpoint(plan)
    parent_summary(parent)
    expected, roots, rng = parent_transition(*parent)
    expected_pop = [p.record() for p in expected]
    require(
        [p.generation for p in expected] == [FIRST] * 32 and len(roots) == 32,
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
    sentinel = game_folder(b, FIRST + 1) / "00501-00003.commit"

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
    for g in (FIRST, FIRST + 1):
        p, q = (pair(root / "populations", g, 0) for root in (a, b))
        require(
            all(p[k] == q[k] for k in ("population", "rng", "founders", "events")),
            "Technical population or ancestry differs",
        )
        for slot in range(32):
            p, q = (pair(game_folder(root, g), g, slot)["game"] for root in (a, b))
            require(p == q, "Technical game does not match")
    first = pair(a / "populations", FIRST, 0)
    require(
        first["population"] == expected_pop
        and first["rng"] == rng.bit_generator.state
        and first["founders"] == roots
        and first["transition"]["generation"] == FIRST - 1,
        "First continuation checkpoint did not inherit the full expected parent state",
    )
    require(parent_checkpoint(plan) == parent, "Parent mutated during preflight")
    write_json(
        ARTIFACTS / "parent-audit.json",
        {
            "registered_source_commit": commit,
            "parent_source_commit": parent_commit,
            "parent_id": PARENT.name,
            "parent_boundary_games_replayed": 128,
            "checkpoint_hashes": plan["parent_checkpoint"],
            "parent_completed_before_reproduction": True,
            "parent_founder_counts": dict(Counter(parent[2].values())),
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
