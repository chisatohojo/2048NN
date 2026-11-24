"""Single-worker live runner using Phase 7.1 policies and immutable checkpoint pairs."""

import hashlib
import time

from learning_2048.gen2.evolution import (
    Individual,
    evaluate_individual,
    initial_population,
    new_rng,
    next_population,
)
from learning_2048.gen2.game import event, play
from learning_2048.gen2.live_archive import layout, pair
from learning_2048.gen2.network import genome_hash
from learning_2048.gen2.replay import decode_game, require, version
from scripts.phase71_trial import aggregate, game_id, lineage
from scripts.phase613r_store import Store, encode, sha


def semantic_result(result):
    report = {
        k: v
        for k, v in result["report"].items()
        if k not in ("generation_seconds", "mean_game_ms", "mean_inference_us")
    }
    return {
        "report": report,
        "events": result["events"],
        "representative": result["representative"],
    }


def person_view(individual):
    return {
        "id": individual.id,
        "parent_id": individual.parent_id,
        "operation": individual.operation,
        "frame": None,
        "stats": None,
        "games": 0,
    }


class Trainer:
    def __init__(self, root, plan, live, guard, gap_ms=0):
        self.root, self.plan, self.live = root, plan, live
        self.guard = guard
        self.gap = gap_ms / 1000
        self.timer = 0.0
        self.checkpoint_count = 0
        self.checkpoint_seconds = 0.0
        self.stores = {
            name: Store(root / name) for name in ("populations", "games", "results", "final")
        }

    def save(self, name, generation, slot, value):
        start = time.perf_counter()
        self.stores[name].save(generation, slot, value)
        duration = time.perf_counter() - start
        self.checkpoint_count += 1
        self.checkpoint_seconds += duration
        self.live.emit(
            "checkpoint_committed",
            generation=generation,
            checkpoint=f"{name}/{value['id']}",
            update={
                "checkpoint": f"{name}/{value['id']}",
                "checkpoint_count": self.checkpoint_count,
                "checkpoint_seconds": self.checkpoint_seconds,
            },
        )
        return duration

    def load(self, kind, generation, slot=0):
        row = pair(self.root / kind, generation, slot)
        if row is not None and kind != "games":
            version(row)
        return row

    def snapshot_population(self, people, rng, g, elapsed, transition):
        events = lineage(people)
        if g:
            events.insert(0, event("generation_transition", generation=g))
        checkpoint = {
            "id": f"generation-{g}",
            "schema_version": 1,
            "generation": g,
            "plan": self.plan,
            "population": [p.record() for p in people],
            "rng": rng.bit_generator.state,
            "events": events,
            "cumulative_seconds": elapsed,
            "transition": transition,
        }
        self.save("populations", g, 0, checkpoint)
        if transition is not None:
            self.live.emit(
                "next_generation_created",
                generation=g,
                transition=transition,
                update={"transition": transition},
            )
        for item in events:
            fields = {
                k: v
                for k, v in item.items()
                if k not in ("schema_version", "type", "individual_id")
            }
            if "seed" in fields and fields["seed"] is not None:
                fields["seed"] = str(fields["seed"])
            self.live.emit(item["type"], person=item.get("individual_id"), **fields)
        return checkpoint

    def inspect_layout(self, total, slots):
        populations = layout(self.root, "populations")
        results = layout(self.root, "results")
        games = layout(self.root, "games")
        require(populations == [(g, 0) for g in range(len(populations))], "Population gap")
        require(results == [(g, 0) for g in range(len(results))], "Result gap")
        require(games == [divmod(i, slots) for i in range(len(games))], "Game gap")
        require(
            len(results) <= len(populations) <= min(len(results) + 1, total), "Invalid boundary"
        )
        require(len(results) * slots <= len(games) <= len(populations) * slots, "Missing games")
        finals = layout(self.root, "final")
        require(finals in ([], [(0, 0)]), "Invalid final checkpoint")
        require(not finals or len(results) == total, "Premature final checkpoint")
        return len(results), len(games)

    def check_row(self, row, g, slot, individual, seed):
        game = row["game"]
        version(game)
        require(
            row["id"] == game_id(g, slot)
            and game["generation"] == g
            and row["genome_sha256"] == genome_hash(individual.genome)
            and game["individual_id"] == individual.id
            and game["seed"] == seed,
            "Game does not match committed schedule",
        )

    def run(self):
        batches = self.plan["generation_seeds"]
        size = self.plan["population_size"]
        slots = size * len(batches[0])
        total = len(batches)
        committed, saved_games = self.inspect_layout(total, slots)
        rng = new_rng(self.plan["evolution_seed"])
        population = initial_population(size, rng)
        trace_hash = hashlib.sha256()
        history_best, elapsed = 0, 0.0
        transition = None
        self.live.emit(
            "archive_index",
            update={"completed_generations": committed, "completed_games": saved_games},
        )
        for g, seeds in enumerate(batches):
            self.live.boundary(self.guard)
            state = self.load("populations", g)
            if state is None:
                state = self.snapshot_population(population, rng, g, elapsed, transition)
            require(
                state["plan"] == self.plan
                and state["generation"] == g
                and state["population"] == [p.record() for p in population]
                and state["rng"] == rng.bit_generator.state,
                "Population, RNG or experiment checkpoint mismatch",
            )
            population = [Individual.restore(p) for p in state["population"]]
            trace_hash.update(
                encode(
                    {
                        "population": state["population"],
                        "rng": state["rng"],
                        "events": state["events"],
                    }
                )
            )
            elapsed = max(elapsed, state["cumulative_seconds"])
            started = time.monotonic()
            before_generation = elapsed
            self.timer = 0.0
            rows = []
            cards = [person_view(p) for p in population]
            if g >= committed:
                self.live.emit(
                    "generation_started",
                    generation=g,
                    update={
                        "generation": g,
                        "individuals": cards.copy(),
                        "evaluated": 0,
                        "generation_best": 0,
                        "max_tile": 0,
                        "active": None,
                        "checkpoint": f"populations/generation-{g}",
                        "elapsed": elapsed,
                        "record_individual": None,
                        "historical_best": history_best,
                    },
                )
            prior_gen = 0.0
            for i, individual in enumerate(population):
                for index, seed in enumerate(seeds):
                    slot = i * len(seeds) + index
                    row = self.load("games", g, slot)
                    if row is None:
                        self.timer += self.live.boundary(self.guard)
                        row = self.run_game(
                            g,
                            slot,
                            seed,
                            individual,
                            before_generation,
                            prior_gen,
                            started,
                            cards,
                            i,
                        )
                    else:
                        self.check_row(row, g, slot, individual, seed)
                        if g * slots + slot < saved_games:
                            prior_gen = max(prior_gen, row["generation_seconds"])
                    elapsed = max(elapsed, row["cumulative_seconds"])
                    trace_hash.update(encode(row["game"]))
                    rows.append(row)
                    final = row["game"]
                    cards[i] = {
                        **cards[i],
                        "games": index + 1,
                        "frame": {
                            "board": final["finish"]["board"],
                            "score": final["score"],
                            "max_tile": final["max_tile"],
                            "step": final["step_count"],
                            "game_id": row["id"],
                        },
                    }
                result = evaluate_individual(
                    individual, [row["game"] for row in rows[-len(seeds) :]], seeds
                )
                cards[i] = {**cards[i], "stats": result}
                if g >= committed:
                    self.live.emit(
                        "individual_evaluated",
                        person=individual.id,
                        stats=result,
                        update={"evaluated": i + 1, "individuals": cards.copy()},
                    )
            if g >= committed:
                self.timer += self.live.boundary(self.guard)
            assessments, report, events, best = aggregate(population, rows, seeds, history_best)
            history_best = report["historical_best"]
            saved = self.load("results", g)
            frames = decode_game(best["game"], self.plan["step_cap"])
            representative = {
                "game_id": best["id"],
                "frames": [
                    event(
                        "board_move", step=i, **{k: v for k, v in frame.items() if k != "max_tile"}
                    )
                    for i, frame in enumerate(frames[1:], 1)
                ],
            }
            report["generation_seconds"] = prior_gen + time.monotonic() - started - self.timer
            result = {
                "id": f"result-{g}",
                "schema_version": 1,
                "report": report,
                "events": events + [event("generation_evaluated", generation=g)],
                "representative": representative,
            }
            if saved is None:
                self.save("results", g, 0, result)
                elapsed = max(elapsed, before_generation + report["generation_seconds"] - prior_gen)
            else:
                require(
                    semantic_result(saved) == semantic_result(result), "Result checkpoint mismatch"
                )
                result = saved
            trace_hash.update(encode(semantic_result(result)))
            next_group = next_population(population, assessments, rng) if g + 1 < total else []
            transition = {
                "generation": g,
                "next_generation": g + 1 if next_group else None,
                "mean_score": report["mean_score"],
                "best_score": report["best_score"],
                "top": sorted(
                    report["assessments"], key=lambda x: (-x["fitness"], x["individual_id"])
                )[:4],
                "children": [person_view(p) for p in next_group],
            }
            if g >= committed:
                public = {**transition, "children": []}
                self.live.emit(
                    "generation_summary",
                    generation=g,
                    transition=public,
                    update={
                        "completed_generations": g + 1,
                        "transition": public,
                        "historical_best": history_best,
                        "elapsed": elapsed,
                    },
                )
            if next_group:
                population = next_group
        final = {
            "id": "final",
            "schema_version": 1,
            "generations": total,
            "games": total * slots,
            "equivalence_sha256": trace_hash.hexdigest(),
            "last_population_sha256": sha(encode([p.record() for p in population])),
            "last_rng": rng.bit_generator.state,
            "plan": self.plan,
        }
        saved_final = self.load("final", 0)
        if saved_final is not None:
            require(saved_final == final, "Final checkpoint mismatch")
        else:
            self.save("final", 0, 0, final)
        self.live.emit(
            "archive_complete",
            update={
                "generation": total - 1,
                "completed_generations": total,
                "completed_games": total * slots,
                "transition": transition,
                "elapsed": elapsed,
                "historical_best": history_best,
                "individuals": cards,
                "evaluated": size,
                "generation_best": report["best_score"],
                "max_tile": report["max_tile"],
            },
        )

    def run_game(self, g, slot, seed, individual, elapsed, prior_gen, started, cards, i):
        started_game = time.monotonic()
        ident = game_id(g, slot)
        active = {"individual_id": individual.id, "game_id": ident, "frame": None}
        self.live.emit(
            "game_started",
            person=individual.id,
            game_id=ident,
            seed=str(seed),
            update={"active": active, "checkpoint": "ゲーム評価中"},
        )
        score = maximum = 0

        def on_frame(frame):
            nonlocal score, maximum
            max_tile = max(frame["board"])
            core = {k: frame[k] for k in ("board", "score", "step")}
            core["max_tile"] = max_tile
            self.live.emit(
                "board_update",
                person=individual.id,
                game_id=ident,
                frame=core,
                update={"active": {**active, "frame": core}},
            )
            if core["score"] != score:
                score = core["score"]
                self.live.emit("score_updated", person=individual.id, game_id=ident, score=score)
            if max_tile > maximum:
                maximum = max_tile
                self.live.emit("tile_reached", person=individual.id, game_id=ident, tile=maximum)

        game, timing = play(individual, seed, self.plan["step_cap"], frame_sink=on_frame)
        net = time.monotonic() - started - self.timer
        row = {
            "id": ident,
            "game": game,
            "genome_sha256": genome_hash(individual.genome),
            "timing": timing,
            "cumulative_seconds": elapsed + net,
            "generation_seconds": prior_gen + net,
        }
        self.live.emit(
            "game_saving", person=individual.id, update={"active": None, "checkpoint": "保存中"}
        )
        self.save("games", g, slot, row)
        cards[i] = {
            **cards[i],
            "frame": {
                "board": game["finish"]["board"],
                "score": game["score"],
                "max_tile": game["max_tile"],
                "step": game["step_count"],
                "game_id": ident,
            },
            "games": cards[i]["games"] + 1,
        }
        data = self.live.data
        update = {
            "active": None,
            "individuals": cards.copy(),
            "completed_games": g * self.live.size * len(self.plan["generation_seeds"][g])
            + slot
            + 1,
            "elapsed": row["cumulative_seconds"],
            "generation_best": max(data["generation_best"], game["score"]),
            "max_tile": max(data["max_tile"], game["max_tile"]),
        }
        if game["score"] > data["historical_best"]:
            update.update(historical_best=game["score"], record_individual=individual.id)
            self.live.emit(
                "record_updated", person=individual.id, game_id=ident, score=game["score"]
            )
        self.live.emit(
            "game_finished",
            person=individual.id,
            game_id=ident,
            score=game["score"],
            end_reason=game["end_reason"],
            update=update,
        )
        delay = max(0.0, self.gap - (time.monotonic() - started_game))
        if delay:
            time.sleep(delay)
            self.timer += delay
        return row
