"""Validate new game tapes and summarize the combined 500-generation lineage."""

import json
import math
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import mean

from learning_2048.gen2.evolution import new_rng
from learning_2048.gen2.game import event
from learning_2048.gen2.live_archive import layout, pair
from learning_2048.gen2.replay import decode_game, require
from learning_2048.gen2.sweep_archive import game_folder, generation_index
from scripts.phase70_support import write_json
from scripts.phase71_trial import aggregate, game_id, lineage
from scripts.phase73_train import semantic_result
from scripts.phase74_train import representative
from scripts.phase75_analyze import diversity, paired_delta, record_updates, summary
from scripts.phase75_run import check_evaluation
from scripts.phase76_analyze import read_probes
from scripts.phase78_guard import ARTIFACTS, bytes_used
from scripts.phase78_run import GENERATIONS, PARENT, RUN, champions, load_plan, parent_checkpoint
from scripts.phase78_train import FIRST, LAST, advance, parent_transition
from scripts.phase613r_store import encode, sha


def historic_growth():
    return json.loads(Path("artifacts/phase76", PARENT.name, "growth.json").read_bytes())


def elite_history(rows, present, records):
    elite = next((p for p in present if p["operation"] == "elite"), None)
    if elite is None:
        return None
    previous = next((p for p in rows if p["operation"] == "elite"), None)
    return {
        "parent_id": elite["parent_id"],
        "weight_changed": None if previous is None else elite["sha256"] != previous["sha256"],
        "founder": records[elite["id"]],
    }


def note_founders(roots, generation, history):
    for name, count in Counter(roots.values()).items():
        row = history.setdefault(
            name, {"first_generation": generation, "last_generation": generation, "peak": count}
        )
        row["last_generation"] = generation
        row["peak"] = max(row["peak"], count)


def high_tilegames(rows, cap):
    selected = []
    for row in rows:
        game = row["game"]
        if game["max_tile"] < 1024:
            continue
        step = next(m["step"] for m in game["milestones"] if m["tile"] == game["max_tile"])
        frames = decode_game(game, cap)
        selected.append(
            {
                "id": row["id"],
                "generation": game["generation"],
                "individual_id": game["individual_id"],
                "score": game["score"],
                "max_tile": game["max_tile"],
                "step": step,
                "before": frames[max(0, step - 1)],
                "after": frames[step],
            }
        )
    return selected


def summarize_parent(old, cap):
    if "founder_history" in old:
        return old["founder_history"], old["high_tile_games"]
    inherited_history = {}
    old_people = {}
    for p in old["ancestry"]:
        parent_id = p["parent_id"]
        old_people[p["id"]] = old_people[parent_id] if parent_id else f"founder:{p['id']}"
    previous = []
    for r in old["generations"]:
        g = r["generation"]
        people = [p for p in old["ancestry"] if p["generation"] == g]
        mapping = {p["id"]: old_people[p["id"]] for p in people}
        note_founders(mapping, g, inherited_history)
        r["elite"] = elite_history(previous, people, mapping)
        previous = people
    high_tiles = []
    for row in old["generations"]:
        if row["reached"]["1024"]:
            g = row["generation"]
            high_tiles.extend(
                high_tilegames(
                    [pair(game_folder(PARENT, g), g, s) for s in range(128)],
                    cap,
                )
            )
    return inherited_history, high_tiles


def extend_summary(plan, parent, old, probes, *, root=RUN, parent_id=PARENT.name, first=FIRST):
    keys = layout(root, "results")
    last = first + len(keys) - 1
    require(keys == [(g, 0) for g in range(first, last + 1)], "Continuation generation gap")
    population, roots, rng = parent_transition(*parent)
    previous_records = parent[0]["population"]
    reference = old["generations"]
    require(
        len(reference) == first and reference[-1]["generation"] == first - 1,
        "Parent summaries do not end at the continuation boundary",
    )
    founders, high_tiles = summarize_parent(old, plan["step_cap"])
    record_log = old["score_and_tile_records"]
    running = {
        "score": record_log["score"][-1]["score"],
        "tile": record_log["tile"][-1]["tile_reached"],
    }
    digest = sha256()
    new, ancestry = [], old["ancestry"]
    for g, _ in keys:
        saved = pair(root / "populations", g, 0)
        result = pair(root / "results", g, 0)
        expected = [p.record() for p in population]
        expected_events = [event("generation_transition", generation=g), *lineage(population)]
        require(
            saved["generation"] == g
            and saved["plan"] == plan
            and saved["population"] == expected
            and saved["rng"] == rng.bit_generator.state
            and saved["founders"] == roots
            and saved["events"] == expected_events,
            "Continuation ancestry, genome, event or RNG mismatch",
        )
        digest.update(encode({k: saved[k] for k in ("population", "rng", "events", "founders")}))
        path = game_folder(root, g)
        seeds = plan["generation_seeds"][g - first]
        slots = [(g, n) for n in range(128)]
        require(layout(path.parent, path.name) == slots, "Continuation tape gap")
        rows = []
        for _, slot in slots:
            row = pair(path, g, slot)
            person = expected[slot // 4]
            game = row["game"]
            require(
                row["id"] == game_id(g, slot)
                and game["generation"] == g
                and game["individual_id"] == person["id"]
                and row["genome_sha256"] == person["sha256"]
                and game["seed"] == seeds[slot % 4],
                "Continuation game identity mismatch",
            )
            decode_game(game, plan["step_cap"])
            digest.update(encode(game))
            rows.append(row)
        assessments, report, events, best = aggregate(population, rows, seeds, running["score"])
        expected_result = {
            "report": report,
            "events": [*events, event("generation_evaluated", generation=g)],
            "representative": representative(best, plan["step_cap"]),
        }
        require(semantic_result(result) == semantic_result(expected_result), "Generation summary")
        require(
            pair(root / "index", g, 0) == generation_index(saved, result, rows, seeds),
            "Replay index mismatch",
        )
        digest.update(encode(semantic_result(result)))
        ancestry.extend(
            {
                **{k: p[k] for k in ("id", "generation", "parent_id", "operation", "sha256")},
                "founder_id": roots[p["id"]],
            }
            for p in expected
        )
        prior = {p.parent_id: roots[p.id] for p in population if p.parent_id is not None}
        diag, expected_roots = diversity(population, assessments, expected, prior, probes)
        require(
            roots
            == {
                ident: name if name.startswith("founder:") else f"founder:{name}"
                for ident, name in expected_roots.items()
            },
            "Founder reconstruction differs",
        )
        note_founders(roots, g, founders)
        high_tiles.extend(high_tilegames(rows, plan["step_cap"]))
        record_updates(rows, record_log, running)
        fitness = [p["fitness"] for p in assessments.values()]
        sizes = {
            category: sum(
                (root / category / f"{g:05d}-00000.{suffix}").stat().st_size
                for suffix in ("data", "commit")
            )
            for category in ("populations", "results", "index")
        }
        sizes["games"] = bytes_used(path)
        new.append(
            {
                "generation": g,
                **summary([r["game"] for r in rows]),
                "fitness": fitness,
                "mean_fitness": mean(fitness),
                "diversity": diag,
                "founders": roots,
                "elite": elite_history(previous_records, expected, roots),
                "generation_seconds": result["report"]["generation_seconds"],
                "bytes_by_kind": sizes,
                "generation_bytes": sum(sizes.values()),
                "historical_best_score": running["score"],
                "representative_game": report["representative_game_id"],
            }
        )
        previous_records = expected
        if g < last:
            population, roots = advance(population, assessments, rng, roots)
        if (g + 1) % 10 == 0:
            print(f"Audited through generation {g}", flush=True)
    final = pair(root / "final", 0, 0)
    if final is not None:
        require(
            final["last_generation"] == last
            and final["games"] == sum(r["games"] for r in new)
            and final["equivalence_sha256"] == digest.hexdigest()
            and final["last_population_sha256"] == sha(encode([p.record() for p in population]))
            and final["last_rng"] == rng.bit_generator.state,
            "Continuation digest or final population mismatch",
        )
    return {
        "schema_version": 1,
        "parent_id": parent_id,
        "generations": reference + new,
        "first_new_generation": first,
        "last_verified_generation": last,
        "new_transitions_verified": len(new),
        "training_sha256": digest.hexdigest(),
        "score_and_tile_records": record_log,
        "high_tile_games": high_tiles,
        "founder_history": founders,
        "ancestry": ancestry,
    }


def independent(
    plan,
    final,
    *,
    root=RUN,
    select=champions,
    primary=(99, 499),
    comparisons=((0, 499), (0, 99), *((99, g) for g in GENERATIONS[2:-1])),
    tiles=(512, 1024, 2048),
):
    selection, _ = select(plan)
    require(pair(root / "champions", 0, 0) == selection, "Frozen independent selection mismatch")
    seeds = plan["independent_seeds"]
    indices = new_rng(plan["bootstrap_seed"]).integers(
        0, len(seeds), size=(plan["bootstrap_replicates"], len(seeds))
    )
    metrics, evaluation = {}, []
    reference = None
    digest = sha256()
    for info in selection["champions"]:
        g = info["generation"]
        name = f"{g:05d}"
        require(
            layout(root / "independent", name) == [(g, slot) for slot in range(len(seeds))],
            "Independent comparison game gap",
        )
        games, boards = [], []
        for slot, seed in enumerate(seeds):
            row = pair(root / "independent" / name, g, slot)
            check_evaluation(row, info, slot, seed)
            game = row["game"]
            boards.append(decode_game(game, plan["step_cap"])[0]["board"])
            digest.update(encode(game))
            games.append(game)
        if reference is None:
            reference = boards
        else:
            require(boards == reference, "Independent starting boards differ")
        evaluation.append({**info, **summary(games, tiles)})
        metrics[g] = {
            "score": [r["score"] for r in games],
            "log1p_score": [math.log1p(r["score"]) for r in games],
            "moves": [r["step_count"] for r in games],
            **{f"reach_{tile}": [r["max_tile"] >= tile for r in games] for tile in tiles},
        }
    require(
        final["independent_sha256"] == digest.hexdigest()
        and final["champions_sha256"] == sha(encode(selection)),
        "Independent evaluation digest differs",
    )
    differences = {}
    for left, right in (primary, *comparisons):
        delta = {
            name: paired_delta(values, metrics[right][name], indices)
            for name, values in metrics[left].items()
        }
        differences[f"{right}_minus_{left}"] = {
            **delta,
            "relative_improvement": delta["score"]["mean_difference"]
            / mean(metrics[left]["score"]),
            "primary": (left, right) == primary,
        }
    return {
        "schema_version": 1,
        "champions": evaluation,
        "comparison": differences,
        "seed_order": list(map(str, seeds)),
        "per_seed": metrics,
        "shared_seed_initial_boards_verified": len(reference),
        "independent_sha256": digest.hexdigest(),
    }


def verify_partial(plan, growth, *, root=RUN, first=FIRST, last=LAST, select=champions):
    """Verify sealed games if a budget stops the study before the final marker."""
    verified = growth["last_verified_generation"]
    pending = verified + 1
    count = 0
    if pending <= last:
        path = game_folder(root, pending)
        keys = layout(path.parent, path.name)
        if keys:
            state = pair(root / "populations", pending, 0)
            seeds = plan["generation_seeds"][pending - first]
            require(keys == [(pending, slot) for slot in range(len(keys))], "Partial game gap")
            for g, slot in keys:
                row = pair(path, g, slot)
                person = state["population"][slot // 4]
                game = row["game"]
                require(
                    game["generation"] == g
                    and row["id"] == game_id(g, slot)
                    and row["genome_sha256"] == person["sha256"]
                    and game["seed"] == seeds[slot % 4],
                    "Partial game identity differs",
                )
                decode_game(game, plan["step_cap"])
                count += 1
    expected = pair(root / "champions", 0, 0)
    evaluations = {}
    if expected is not None:
        reference, _ = select(plan)
        require(reference == expected, "Partial evaluation selection differs")
        for info in expected["champions"]:
            g = info["generation"]
            folder = f"{g:05d}"
            keys = layout(root / "independent", folder)
            require(keys == [(g, slot) for slot in range(len(keys))], "Partial evaluation gap")
            for _, slot in keys:
                row = pair(root / "independent" / folder, g, slot)
                check_evaluation(row, info, slot, plan["independent_seeds"][slot])
                decode_game(row["game"], plan["step_cap"])
            evaluations[str(g)] = len(keys)
    return {
        "last_completed_generation": verified,
        "completed_continuation_games": 128 * max(0, verified - first + 1),
        "next_generation_verified_games": count,
        "independent_games_by_generation": evaluations,
        "registered_primary_reported": False,
    }


def main():
    plan = load_plan()
    parent = parent_checkpoint(plan)
    probes, _ = read_probes()
    growth = extend_summary(plan, parent, historic_growth(), probes)
    final = pair(RUN / "study-final", 0, 0)
    if final is not None:
        require(
            growth["last_verified_generation"] == LAST
            and final["training_sha256"] == growth["training_sha256"],
            "Study marker differs from training",
        )
        write_json(ARTIFACTS / "independent.json", independent(plan, final))
    else:
        write_json(ARTIFACTS / "partial-progress.json", verify_partial(plan, growth))
    write_json(ARTIFACTS / "growth.json", growth)


if __name__ == "__main__":
    main()
