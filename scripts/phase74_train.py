"""Single-coordinator evolution with phase-7.1 sequential and interleaved engines."""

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
from learning_2048.gen2.replay import decode_game, require
from learning_2048.gen2.sweep import GameSlot, eligible_slot, fixed_schedule
from learning_2048.gen2.sweep_archive import game_folder, generation_index
from scripts.phase71_trial import aggregate, game_id
from scripts.phase73_train import Trainer, person_view, semantic_result
from scripts.phase613r_store import encode, sha, write_exclusive


class TimedStore:
    def __init__(self, root, metrics):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.metrics = metrics

    def save(self, index, sequence, obj):
        b = time.perf_counter_ns()
        payload = encode(obj)
        encoded = time.perf_counter_ns()
        digest = sha(payload)
        hashed = time.perf_counter_ns()
        stem = f"{index:05d}-{sequence:05d}"
        data = self.root / f"{stem}.data"
        ref = self.root / f"{stem}.commit"
        write_exclusive(data, payload)
        write_exclusive(
            ref,
            encode(
                {
                    "data": data.name,
                    "sha256": digest,
                    "index": index,
                    "sequence": sequence,
                    "id": obj["id"],
                }
            ),
        )
        self.metrics["encode_ns"] += encoded - b
        self.metrics["hash_ns"] += hashed - encoded
        self.metrics["write_verify_ns"] += time.perf_counter_ns() - hashed
        self.metrics["commits"] += 1


def representative(row, cap):
    frames = decode_game(row["game"], cap)
    return {
        "game_id": row["id"],
        "frames": [
            event("board_move", step=i, **{k: v for k, v in frame.items() if k != "max_tile"})
            for i, frame in enumerate(frames[1:], 1)
        ],
    }


class SweepTrainer(Trainer):
    def __init__(self, root, plan, live, guard, width, reference=False):
        super().__init__(root, plan, live, guard)
        self.width, self.reference = width, reference
        self.metrics = dict.fromkeys(
            (
                "encode_ns",
                "hash_ns",
                "write_verify_ns",
                "commits",
                "index_ns",
                "trace_encode_ns",
                "game_compute_ns",
                "inference_ns",
            ),
            0,
        )
        self.stores = {name: TimedStore(root / name, self.metrics) for name in self.stores}
        self.saved_elapsed = 0

    def run(self):
        batches = self.plan["generation_seeds"]
        size = self.plan["population_size"]
        result_keys = layout(self.root, "results")
        pop_keys = layout(self.root, "populations")
        complete = len(result_keys)
        require(result_keys == [(g, 0) for g in range(complete)], "Result gap")
        require(
            pop_keys == [(g, 0) for g in range(len(pop_keys))]
            and complete <= len(pop_keys) <= min(complete + 1, len(batches)),
            "Checkpoint gap",
        )
        final_keys = layout(self.root, "final")
        require(
            final_keys in ([], [(0, 0)]) and (not final_keys or complete == len(batches)),
            "Invalid final checkpoint",
        )
        games = self.root / "games"
        require(
            all(
                p.is_dir() and p.name == f"{int(p.name):05d}" and int(p.name) < len(pop_keys)
                for p in games.iterdir()
            ),
            "Unknown generation shard",
        )
        rng = new_rng(self.plan["evolution_seed"])
        population = initial_population(size, rng)
        digest = hashlib.sha256()
        history_best = 0
        transition = None
        self.live.emit("archive_index", update={"completed_generations": complete})
        for g, seeds in enumerate(batches):
            self.live.boundary(self.guard)
            state = self.load("populations", g)
            if state is None:
                state = self.snapshot_population(population, rng, g, self.saved_elapsed, transition)
            require(
                state["plan"] == self.plan
                and state["generation"] == g
                and state["population"] == [p.record() for p in population]
                and state["rng"] == rng.bit_generator.state,
                "Population checkpoint mismatch",
            )
            population = [Individual.restore(p) for p in state["population"]]
            digest.update(encode({k: state[k] for k in ("population", "rng", "events")}))
            self.saved_elapsed = max(self.saved_elapsed, state["cumulative_seconds"])
            batch = SweepGeneration(self, g, population, seeds, history_best)
            if g >= complete:
                batch.evaluate()
            require(len(batch.rows) == size * len(seeds), "Missing committed evaluations")
            ordered = [batch.rows[slot] for slot in range(size * len(seeds))]
            for row in ordered:
                digest.update(encode(row["game"]))
            assessments, report, events, best = aggregate(population, ordered, seeds, history_best)
            saved = self.load("results", g)
            report["generation_seconds"] = batch.elapsed()
            result = {
                "id": f"result-{g}",
                "schema_version": 1,
                "report": report,
                "events": events + [event("generation_evaluated", generation=g)],
                "representative": representative(best, self.plan["step_cap"]),
            }
            if saved is None:
                self.save("results", g, 0, result)
                index_started = time.perf_counter_ns()
                index = generation_index(state, result, ordered, seeds)
                TimedStore(self.root / "index", self.metrics).save(g, 0, index)
                self.metrics["index_ns"] += time.perf_counter_ns() - index_started
                self.saved_elapsed = batch.base + report["generation_seconds"]
            else:
                require(semantic_result(saved) == semantic_result(result), "Result mismatch")
                result = saved
                self.saved_elapsed = max(
                    self.saved_elapsed,
                    batch.base + max(row["generation_seconds"] for row in ordered),
                )
            digest.update(encode(semantic_result(result)))
            history_best = report["historical_best"]
            next_group = (
                next_population(population, assessments, rng) if g + 1 < len(batches) else []
            )
            transition = {
                "generation": g,
                "next_generation": g + 1 if next_group else None,
                "mean_score": report["mean_score"],
                "best_score": report["best_score"],
                "top": sorted(
                    report["assessments"], key=lambda p: (-p["fitness"], p["individual_id"])
                )[:4],
                "children": [person_view(p) for p in next_group],
            }
            if g >= complete:
                self.live.emit(
                    "generation_summary",
                    generation=g,
                    update={
                        "completed_generations": g + 1,
                        "transition": {**transition, "children": []},
                        "elapsed": self.saved_elapsed,
                        "active_games": [],
                    },
                )
            if next_group:
                population = next_group
        final = {
            "id": "final",
            "schema_version": 1,
            "generations": len(batches),
            "games": sum(len(b) * size for b in batches),
            "equivalence_sha256": digest.hexdigest(),
            "last_population_sha256": sha(encode([p.record() for p in population])),
            "last_rng": rng.bit_generator.state,
            "plan": self.plan,
        }
        saved_final = self.load("final", 0)
        if saved_final is None:
            self.save("final", 0, 0, final)
        else:
            require(saved_final == final, "Final checkpoint mismatch")
        self.live.emit(
            "archive_complete",
            update={
                "generation": len(batches) - 1,
                "completed_generations": len(batches),
                "completed_games": final["games"],
                "active_games": [],
                "transition": transition,
                "elapsed": self.saved_elapsed,
                "generation_best": report["best_score"],
                "historical_best": history_best,
                "max_tile": report["max_tile"],
                "individuals": batch.cards.copy(),
                "evaluated": size,
                "write_metrics": self.metrics.copy(),
            },
        )


class SweepGeneration:
    def __init__(self, trainer, g, population, seeds, historical):
        self.trainer, self.g, self.population, self.seeds = trainer, g, population, seeds
        self.live = trainer.live
        self.size = len(population)
        self.seed_count = len(seeds)
        self.base = trainer.saved_elapsed
        self.historical = historical
        self.started = time.monotonic()
        self.sleep_seconds = self.prior = 0.0
        self.generation_best = self.maximum = 0
        self.sequence = 0
        self.active = {}
        self.rows = {}
        self.cards = [person_view(p) for p in population]
        self.genomes = [genome_hash(p.genome) for p in population]
        self.folder = game_folder(trainer.root, g)
        self.games = TimedStore(self.folder, trainer.metrics)
        self.progress = trainer.root / "progress" / f"{g:05d}"
        for generation, slot in layout(self.folder.parent, self.folder.name):
            require(
                generation == g and 0 <= slot < self.size * self.seed_count, "Invalid game entry"
            )
            row = pair(self.folder, g, slot)
            person, seed = self.get_task(slot)
            trainer.check_row(row, g, slot, person, seed)
            self.rows[slot] = row
            self.prior = max(self.prior, row["generation_seconds"])
            self.update_card(slot, row, notify=False)

    def get_task(self, slot):
        return self.population[slot // self.seed_count], self.seeds[slot % self.seed_count]

    def elapsed(self):
        return self.prior + time.monotonic() - self.started - self.sleep_seconds

    def restore_progress(self):
        records = layout(self.progress.parent, self.progress.name)
        require(records == [(self.g, i) for i in range(len(records))], "Progress checkpoint gap")
        self.sequence = len(records)
        dispatch = (
            range(self.size * self.seed_count)
            if self.trainer.reference
            else fixed_schedule(self.size, self.seed_count)
        )
        todo = [i for i in dispatch if i not in self.rows]
        if not records:
            return todo
        snap = pair(self.progress, self.g, self.sequence - 1)
        saved_slots = set(snap["committed"])
        require(
            snap["schema_version"] == 1
            and snap["generation"] == self.g
            and saved_slots <= self.rows.keys()
            and snap["width"] == self.trainer.width,
            "Progress state mismatch",
        )
        active_records = {item["slot"]: item for item in snap["active"]}
        combined = [*saved_slots, *snap["waiting"], *active_records]
        require(
            sorted(combined) == list(range(self.size * self.seed_count))
            and len(active_records) <= self.trainer.width
            and snap["waiting"]
            == [
                slot for slot in dispatch if slot not in saved_slots and slot not in active_records
            ],
            "Misscheduled progress",
        )
        elapsed = snap["generation_seconds"]
        self.prior = max(self.prior, elapsed)
        for slot, item in active_records.items():
            if slot not in self.rows:
                individual, seed = self.get_task(slot)
                self.active[slot] = GameSlot(
                    slot, individual, seed, self.trainer.plan["step_cap"], item
                )
        return [slot for slot in todo if slot not in self.active]

    def boundary(self, waiting):
        with self.live.condition:
            if self.live.desired in ("STOPPED", "PAUSED"):
                snap = {
                    "schema_version": 1,
                    "id": f"progress-{self.g}-{self.sequence}",
                    "generation": self.g,
                    "width": self.trainer.width,
                    "generation_seconds": self.elapsed(),
                    "committed": sorted(self.rows),
                    "waiting": waiting.copy(),
                    "active": [item.checkpoint() for _, item in sorted(self.active.items())],
                }
                TimedStore(self.progress, self.trainer.metrics).save(self.g, self.sequence, snap)
                self.sequence += 1
                self.live.emit("progress_committed", update={"checkpoint": snap["id"]})
            self.sleep_seconds += self.live.boundary(self.trainer.guard)

    def evaluate(self):
        waiting = self.restore_progress()
        self.live.emit(
            "generation_started",
            generation=self.g,
            update={
                "generation": self.g,
                "individuals": self.cards.copy(),
                "active_games": [],
                "evaluated": sum(p["stats"] is not None for p in self.cards),
                "generation_best": self.generation_best,
                "historical_best": self.historical,
                "max_tile": self.maximum,
                "record_individual": None,
                "completed_games": self.g * self.size * self.seed_count + len(self.rows),
                "elapsed": self.base + self.elapsed(),
            },
        )
        cap = self.trainer.plan["step_cap"]
        while waiting or self.active:
            self.boundary(waiting)
            tick = time.monotonic()
            if self.trainer.reference:
                slot = waiting.pop(0)
                person, seed = self.get_task(slot)
                game, timing = play(person, seed, cap)
                self.finish(slot, game, timing)
                continue
            while len(self.active) < self.trainer.width:
                index = eligible_slot(waiting, self.active, self.seed_count)
                if index is None:
                    break
                slot = waiting.pop(index)
                person, seed = self.get_task(slot)
                self.active[slot] = GameSlot(slot, person, seed, cap)
                self.live.emit("game_started", person=person.id, game_id=game_id(self.g, slot))
            for slot, active in sorted(self.active.items()):
                active.advance()
                if active.done:
                    del self.active[slot]
                    started = time.perf_counter_ns()
                    game = active.record()
                    self.trainer.metrics["trace_encode_ns"] += time.perf_counter_ns() - started
                    self.finish(
                        slot,
                        game,
                        {
                            "game_ns": active.compute_ns,
                            "inference_ns": active.inference_ns,
                        },
                    )
            frames = [
                {
                    "id": s.individual.id,
                    "game_id": game_id(self.g, slot),
                    "frame": {**s.frame(), "game_id": game_id(self.g, slot)},
                }
                for slot, s in sorted(self.active.items())
            ]
            self.live.emit(
                "board_update",
                update={
                    "active_games": frames,
                    "elapsed": self.base + self.elapsed(),
                },
                count=len(frames),
            )
            speed = self.live.speed
            if speed:
                delay = 1 / speed - (time.monotonic() - tick)
                if delay > 0:
                    started = time.monotonic()
                    time.sleep(delay)
                    self.sleep_seconds += time.monotonic() - started
        self.boundary(waiting)

    def update_card(self, slot, row, notify=True):
        game = row["game"]
        i = slot // self.seed_count
        card = self.cards[i]
        start = i * self.seed_count
        subset = [
            self.rows[x]["game"] for x in range(start, start + self.seed_count) if x in self.rows
        ]
        stats = (
            evaluate_individual(self.population[i], subset, self.seeds)
            if (len(subset) == self.seed_count)
            else None
        )
        self.cards[i] = {
            **card,
            "games": len(subset),
            "stats": stats,
            "frame": {
                "board": game["finish"]["board"],
                "score": game["score"],
                "step": game["step_count"],
                "max_tile": game["max_tile"],
                "game_id": row["id"],
            },
        }
        self.generation_best = max(self.generation_best, game["score"])
        self.maximum = max(self.maximum, game["max_tile"])
        record = game["score"] > self.historical
        self.historical = max(self.historical, game["score"])
        if notify:
            update = {
                "completed_games": self.g * self.size * self.seed_count + len(self.rows),
                "evaluated": sum(p["stats"] is not None for p in self.cards),
                "generation_best": self.generation_best,
                "historical_best": self.historical,
                "max_tile": self.maximum,
                "individuals": self.cards.copy(),
                "active_games": [
                    p for p in self.live.data["active_games"] if p["id"] != card["id"]
                ],
                "checkpoint": row["id"],
            }
            if record:
                update["record_individual"] = card["id"]
            self.live.emit("game_finished", person=card["id"], update=update, game_id=row["id"])

    def finish(self, slot, game, timing):
        row = {
            "id": game_id(self.g, slot),
            "game": game,
            "timing": timing,
            "genome_sha256": self.genomes[slot // self.seed_count],
            "generation_seconds": self.elapsed(),
        }
        self.games.save(self.g, slot, row)
        self.trainer.metrics["game_compute_ns"] += timing["game_ns"]
        self.trainer.metrics["inference_ns"] += timing["inference_ns"]
        self.rows[slot] = row
        self.update_card(slot, row)
