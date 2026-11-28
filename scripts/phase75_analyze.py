"""Verify saved game traces, then summarize the Phase 7.5 archive."""

import hashlib
import math
import time
from collections import Counter
from statistics import mean, median

import numpy as np

from learning_2048.gen2.evolution import Individual, initial_population, new_rng, next_population
from learning_2048.gen2.game import event
from learning_2048.gen2.live_archive import layout, pair
from learning_2048.gen2.network import DTYPE, Policy
from learning_2048.gen2.replay import decode_game, require
from learning_2048.gen2.sweep_archive import SweepArchive, game_folder, generation_index
from learning_2048.rules import move
from scripts.phase70_support import write_json
from scripts.phase71_trial import aggregate, game_id, lineage
from scripts.phase73_train import semantic_result
from scripts.phase74_train import representative
from scripts.phase75_run import ARTIFACTS, GENERATIONS, RUN, champions, check_evaluation, load_plan
from scripts.phase613r_store import encode, sha

TILES = (256, 512, 1024, 2048, 4096)


def summary(games, thresholds=TILES):
    scores = [g["score"] for g in games]
    tiles = Counter(g["max_tile"] for g in games)
    moves = [g["step_count"] for g in games]
    return {
        "games": len(games),
        "mean_score": mean(scores),
        "median_score": median(scores),
        "best_score": max(scores),
        "mean_log1p_score": mean(map(math.log1p, scores)),
        "scores": scores,
        "max_tile": max(tiles),
        "max_tile_distribution": dict(sorted(tiles.items())),
        "reached": {t: sum(n for m, n in tiles.items() if m >= t) for t in thresholds},
        "reach_rate": {
            t: sum(n for m, n in tiles.items() if m >= t) / len(games) for t in thresholds
        },
        "mean_moves": mean(moves),
        "steps": sum(moves),
        "natural_ends": sum(g["end_reason"] == "natural_game_over" for g in games),
        "step_caps": sum(g["end_reason"] == "step_cap" for g in games),
    }


def quantiles(values):
    return [float(x) for x in np.quantile(values, [0, 0.25, 0.5, 0.75, 1])]


def diversity(people, stats, records, last_roots, probes):
    rows = np.array([np.frombuffer(p.genome, dtype=DTYPE) for p in people], dtype=np.float64)
    left, right = np.triu_indices(len(people), 1)
    # Subtract vectors before squaring so identical genomes have exact zero distance.
    distances = [float(np.linalg.norm(rows[i] - rows[j])) for i, j in zip(left, right, strict=True)]
    fingerprints = Counter(p["sha256"] for p in records)
    roots = {p.id: last_roots[p.parent_id] if p.parent_id else p.id for p in people}
    founders = Counter(roots.values())
    roles = {}
    directions = []
    for person in people:
        role = roles.setdefault(person.operation, [])
        role.append(stats[person.id])
        policy = Policy(person.genome)
        directions.append([policy.choose(board, legal) for board, legal in probes])
    choices = np.asarray(directions)
    parental_counts = Counter(p.parent_id for p in people if p.operation == "mutation")
    elite = next((p for p in people if p.operation == "elite"), None)
    data = {
        "pairs": len(distances),
        "mean_l2_distance": mean(distances),
        "l2_min_q1_median_q3_max": quantiles(distances),
        "unique_genome_hashes": len(fingerprints),
        "duplicate_individuals_beyond_first": len(people) - len(fingerprints),
        "individuals_in_duplicate_groups": sum(n for n in fingerprints.values() if n > 1),
        "genetically_identical_pairs": sum(n * (n - 1) // 2 for n in fingerprints.values()),
        "selected_mutation_parents": dict(sorted(parental_counts.items())),
        "distinct_mutation_parents": len(parental_counts),
        "founder_descendants": dict(sorted(founders.items())),
        "max_founder_share": max(founders.values()) / len(people),
        "founder_share_square_sum": sum((n / len(people)) ** 2 for n in founders.values()),
        "elite": ({"id": elite.id, "parent": elite.parent_id, "founder": roots[elite.id]})
        if elite
        else None,
        "scores_by_origin": {
            role: {
                "individuals": len(rows),
                "mean_score": mean(x["mean_score"] for x in rows),
                "mean_fitness": mean(x["fitness"] for x in rows),
                "max_tile": max(x["max_tile"] for x in rows),
            }
            for role, rows in sorted(roles.items())
        },
        "fixed_boards": len(probes),
        "fixed_board_action_disagreement": float(np.mean(choices[left] != choices[right])),
    }
    return data, roots


def record_updates(rows, records, running):
    for row in rows:
        game = row["game"]
        common = {
            "id": row["id"],
            "generation": game["generation"],
            "individual_id": game["individual_id"],
            "score": game["score"],
            "max_tile": game["max_tile"],
        }
        if game["score"] > running["score"]:
            running["score"] = game["score"]
            records["score"].append({**common, "step": game["step_count"]})
        start = {"tile": max(game["start"]["board"]), "step": 0}
        for milestone in [start, *game["milestones"]]:
            if milestone["tile"] > running["tile"]:
                running["tile"] = milestone["tile"]
                records["tile"].append(
                    {**common, "tile_reached": milestone["tile"], "step": milestone["step"]}
                )


def pair_bytes(folder, g, slot):
    return sum(
        (folder / f"{g:05d}-{slot:05d}.{extension}").stat().st_size
        for extension in ("data", "commit")
    )


def training(root, plan):
    count = len(plan["generation_seeds"])
    generations = [(g, 0) for g in range(count)]
    for kind in ("populations", "results", "index"):
        require(layout(root, kind) == generations, f"Unexpected {kind} layout")
    require(
        sorted(p.name for p in (root / "games").iterdir()) == [f"{g:05d}" for g in range(count)],
        "Unexpected game shards",
    )
    records = {"score": [], "tile": []}
    running = {"score": -1, "tile": 0}
    digest = hashlib.sha256()
    summaries, roots, probes = [], {}, []
    rng = new_rng(plan["evolution_seed"])
    people = initial_population(plan["population_size"], rng)
    history_best = 0
    global_actions = Counter()
    ancestry = []
    for g, seeds in enumerate(plan["generation_seeds"]):
        state = pair(root / "populations", g, 0)
        result = pair(root / "results", g, 0)
        expected_events = lineage(people)
        if g:
            expected_events.insert(0, event("generation_transition", generation=g))
        require(
            state["generation"] == g
            and state["plan"] == plan
            and state["population"] == [person.record() for person in people]
            and state["rng"] == rng.bit_generator.state
            and state["events"] == expected_events,
            f"Genomes, ancestry, or evolutionary RNG mismatch at generation {g}",
        )
        people = [Individual.restore(r) for r in state["population"]]
        ancestry.extend(
            {
                **{k: r[k] for k in ("id", "generation", "parent_id", "operation", "sha256")},
                "changed_parameters": r["changed_parameters"],
            }
            for r in state["population"]
        )
        digest.update(encode({key: state[key] for key in ("population", "rng", "events")}))
        folder = game_folder(root, g)
        slots = [(g, slot) for slot in range(len(people) * len(seeds))]
        require(
            layout(folder.parent, folder.name) == slots, f"Invalid game layout at generation {g}"
        )
        rows = []
        game_bytes = 0
        for _, slot in slots:
            row = pair(folder, g, slot)
            game = row["game"]
            person = state["population"][slot // len(seeds)]
            require(
                row["id"] == game_id(g, slot)
                and game["generation"] == g
                and game["individual_id"] == person["id"]
                and row["genome_sha256"] == person["sha256"]
                and game["seed"] == seeds[slot % len(seeds)],
                "Training archive game identity mismatch",
            )
            frames = decode_game(game, plan["step_cap"])
            global_actions.update(frame["action"] for frame in frames[1:])
            if g == slot == 0:
                for frame in frames[:65:4]:
                    board = tuple(frame["board"])
                    legal = [move(board, action)[2] for action in range(4)]
                    if any(legal):
                        probes.append((board, legal))
            digest.update(encode(game))
            game_bytes += pair_bytes(folder, g, slot)
            rows.append(row)
        stats, report, events, best = aggregate(people, rows, seeds, history_best)
        stored = semantic_result(result)
        verified = {
            "report": report,
            "events": events + [event("generation_evaluated", generation=g)],
            "representative": representative(best, plan["step_cap"]),
        }
        require(stored == semantic_result(verified), f"Summary mismatch at generation {g}")
        require(
            pair(root / "index", g, 0) == generation_index(state, result, rows, seeds),
            "Archive index mismatch",
        )
        digest.update(encode(stored))
        history_best = report["historical_best"]
        diag, roots = diversity(people, stats, state["population"], roots, probes)
        record_updates(rows, records, running)
        fitness = [stats[p.id]["fitness"] for p in people]
        sizes = {
            kind: pair_bytes(root / kind, g, 0) for kind in ("populations", "results", "index")
        }
        summaries.append(
            {
                "generation": g,
                **summary([r["game"] for r in rows]),
                "game_bytes": game_bytes,
                "generation_bytes": game_bytes + sum(sizes.values()),
                "bytes_by_kind": sizes,
                "fitness": fitness,
                "mean_fitness": mean(fitness),
                "fitness_min_q1_median_q3_max": quantiles(fitness),
                "generation_seconds": result["report"]["generation_seconds"],
                "representative_game": report["representative_game_id"],
                "historical_best_score": history_best,
                "diversity": diag,
            }
        )
        if g + 1 < count:
            people = next_population(people, stats, rng)
        if (g + 1) % 10 == 0:
            print(f"audited training generations={g + 1}", flush=True)
    final = pair(root / "final", 0, 0)
    require(
        final["generations"] == count
        and final["games"] == sum(row["games"] for row in summaries)
        and final["equivalence_sha256"] == digest.hexdigest()
        and final["last_population_sha256"] == sha(encode([p.record() for p in people]))
        and final["last_rng"] == rng.bit_generator.state,
        "Final study training checkpoint mismatch",
    )
    return {
        "schema_version": 1,
        "generations": summaries,
        "transitions_verified": count - 1,
        "score_and_tile_records": records,
        "training_sha256": digest.hexdigest(),
        "actions_up_right_down_left": [global_actions[i] for i in range(4)],
        "ancestry": ancestry,
    }


def paired_delta(control, treated, indices):
    differ = np.asarray(treated, dtype=np.float64) - np.asarray(control, dtype=np.float64)
    ci = np.quantile(differ[indices].mean(axis=1), [0.025, 0.975])
    return {
        "pairs": len(differ),
        "mean_difference": float(differ.mean()),
        "interval_95": list(map(float, ci)),
        "positive": int(np.count_nonzero(differ > 0)),
        "ties": int(np.count_nonzero(differ == 0)),
        "negative": int(np.count_nonzero(differ < 0)),
    }


def independent(root, plan):
    selection, _ = champions(root, plan)
    seeds = plan["independent_seeds"]
    rng = new_rng(plan["bootstrap_seed"])
    indices = rng.integers(0, len(seeds), size=(plan["bootstrap_replicates"], len(seeds)))
    compare, control, champions_rows = [], None, []
    digest = hashlib.sha256()
    evaluation = root / "independent"
    require(
        sorted(p.name for p in evaluation.iterdir()) == [f"{g:05d}" for g in GENERATIONS],
        "Invalid independent shards",
    )
    initial_boards = None
    rows_by_seed = {}
    for info in selection["champions"]:
        g = info["generation"]
        folder = f"{g:05d}"
        keys = [(g, slot) for slot in range(len(seeds))]
        require(layout(evaluation, folder) == keys, "Independent evaluation archive gap")
        games, boards = [], []
        for slot, seed in enumerate(seeds):
            row = pair(evaluation / folder, g, slot)
            check_evaluation(row, info, slot, seed)
            game = row["game"]
            frames = decode_game(game, plan["step_cap"])
            boards.append(frames[0]["board"])
            games.append(game)
            digest.update(encode(game))
        if initial_boards is None:
            initial_boards = boards
        else:
            require(initial_boards == boards, "Common-seed initial boards diverged")
        row = {**info, **summary(games, TILES[:-1])}
        metrics = {
            "score": [game["score"] for game in games],
            "log1p_score": [math.log1p(game["score"]) for game in games],
            "moves": [game["step_count"] for game in games],
            **{
                f"reach_{tile}": [game["max_tile"] >= tile for game in games] for tile in TILES[:-1]
            },
        }
        if control is None:
            control = metrics
        else:
            compare.append(
                {
                    "generation_minus_0": g,
                    "primary": g == 99,
                    **{
                        key: paired_delta(control[key], values, indices)
                        for key, values in metrics.items()
                    },
                }
            )
        champions_rows.append(row)
        rows_by_seed[str(g)] = [
            {k: game[k] for k in ("score", "max_tile", "step_count", "end_reason")}
            for game in games
        ]
        print(f"audited independent g={g} games={len(seeds)}", flush=True)
    final = pair(root / "study-final", 0, 0)
    require(
        final["independent_sha256"] == digest.hexdigest()
        and final["champions_sha256"] == sha(encode(selection))
        and final["independent_games"] == len(seeds) * len(GENERATIONS),
        "Independent evaluation digest mismatch",
    )
    return {
        "schema_version": 1,
        "champions": champions_rows,
        "comparison": compare,
        "seed_order": list(map(str, seeds)),
        "per_seed": rows_by_seed,
        "bootstrap_replicates": len(indices),
        "independent_sha256": digest.hexdigest(),
    }


def archive_performance(root, plan, records):
    def milliseconds(fn):
        started = time.perf_counter_ns()
        fn()
        return (time.perf_counter_ns() - started) / 1_000_000

    archive = SweepArchive(root, plan)
    catalog = [milliseconds(lambda: archive.catalog(100)) for _ in range(3)]
    one = [milliseconds(lambda: archive.catalog(100, 99, 1)) for _ in range(3)]
    examples = [records["generations"][g]["representative_game"] for g in GENERATIONS]
    replays = {
        ident: milliseconds(lambda ident=ident: archive.game(ident, 100)) for ident in examples
    }
    return {
        "catalog_100_generations_ms": catalog,
        "latest_summary_ms": one,
        "representative_roundtrips_ms": replays,
        "run_file_bytes": sum(p.stat().st_size for p in root.rglob("*") if p.is_file()),
    }


def main():
    plan = load_plan()
    whole = pair(RUN / "study-final", 0, 0)
    require(whole is not None, "Study has not finished")
    growth = training(RUN, plan)
    require(whole["training_sha256"] == growth["training_sha256"], "Training digest mismatch")
    write_json(ARTIFACTS / "growth.json", growth)
    write_json(ARTIFACTS / "independent.json", independent(RUN, plan))
    write_json(ARTIFACTS / "archive-performance.json", archive_performance(RUN, plan, growth))


if __name__ == "__main__":
    main()
