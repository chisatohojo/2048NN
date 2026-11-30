"""Continue the validated sequential engine from an evaluated parent checkpoint."""

import time
from hashlib import sha256

from learning_2048.gen2.game import event
from learning_2048.gen2.live_archive import layout, pair
from learning_2048.gen2.replay import require
from learning_2048.gen2.sweep_archive import generation_index
from scripts.phase71_trial import aggregate
from scripts.phase73_train import semantic_result
from scripts.phase74_train import SweepGeneration, TimedStore, representative
from scripts.phase78_train import (
    ContinuationTrainer as Phase78Trainer,
)
from scripts.phase78_train import (
    advance,
    parent_transition,
    transition_event,
)
from scripts.phase613r_store import encode, sha

FIRST = 500
LAST = 899


class ContinuationTrainer(Phase78Trainer):
    def run(self):
        batches = self.plan["generation_seeds"]
        last = FIRST + len(batches) - 1
        completed = layout(self.root, "results")
        states = layout(self.root, "populations")
        stop = FIRST + len(completed)
        require(
            completed == [(g, 0) for g in range(FIRST, stop)]
            and states == [(g, 0) for g in range(FIRST, FIRST + len(states))]
            and len(completed) <= len(states) <= min(len(completed) + 1, len(batches)),
            "Continuation checkpoint gap",
        )
        require(
            all(
                path.is_dir()
                and path.name == f"{int(path.name):05d}"
                and FIRST <= int(path.name) < FIRST + len(states)
                for path in (self.root / "games").iterdir()
            ),
            "Unknown game shard in continuation",
        )
        population, self.founders, rng = parent_transition(*self.parent)
        parent_report = self.parent[1]["report"]
        high_score = parent_report["historical_best"]
        transition = transition_event(FIRST - 1, parent_report, population)
        digest = sha256()
        for g, seeds in enumerate(batches, FIRST):
            self.live.boundary(self.guard)
            state = self.load("populations", g)
            if state is None:
                state = self.snapshot_population(population, rng, g, self.saved_elapsed, transition)
            require(
                state["plan"] == self.plan
                and state["generation"] == g
                and state["population"] == [p.record() for p in population]
                and state["founders"] == self.founders
                and state["rng"] == rng.bit_generator.state,
                "Continuation population, founders or RNG mismatch",
            )
            digest.update(
                encode({k: state[k] for k in ("population", "rng", "events", "founders")})
            )
            self.saved_elapsed = max(self.saved_elapsed, state["cumulative_seconds"])
            batch = SweepGeneration(self, g, population, seeds, high_score)
            if g >= stop:
                batch.evaluate()
            count = len(population) * len(seeds)
            require(len(batch.rows) == count, "Missing new training games")
            ordered = [batch.rows[slot] for slot in range(count)]
            for row in ordered:
                digest.update(encode(row["game"]))
            scores, report, events, best = aggregate(population, ordered, seeds, high_score)
            report["generation_seconds"] = batch.elapsed()
            result = {
                "id": f"result-{g}",
                "schema_version": 1,
                "report": report,
                "events": events + [event("generation_evaluated", generation=g)],
                "representative": representative(best, self.plan["step_cap"]),
            }
            saved = self.load("results", g)
            if saved is None:
                self.save("results", g, 0, result)
            else:
                require(semantic_result(saved) == semantic_result(result), "Result mismatch")
                result = saved
            index = generation_index(state, result, ordered, seeds)
            existing = pair(self.root / "index", g, 0)
            if existing is None:
                index_start = time.perf_counter_ns()
                TimedStore(self.root / "index", self.metrics).save(g, 0, index)
                self.metrics["index_ns"] += time.perf_counter_ns() - index_start
            else:
                require(existing == index, "Continuation replay index mismatch")
            self.saved_elapsed = batch.base + result["report"]["generation_seconds"]
            high_score = report["historical_best"]
            digest.update(encode(semantic_result(result)))
            children = []
            if g < last:
                children, self.founders = advance(population, scores, rng, self.founders)
                population = children
            transition = transition_event(g, report, children)
            if g >= stop:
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
        final = {
            "id": "final",
            "schema_version": 1,
            "first_generation": FIRST,
            "last_generation": last,
            "generations": len(batches),
            "games": sum(len(batch) for batch in batches) * self.plan["population_size"],
            "equivalence_sha256": digest.hexdigest(),
            "last_population_sha256": sha(encode([p.record() for p in population])),
            "last_rng": rng.bit_generator.state,
            "plan": self.plan,
        }
        saved = self.load("final", 0, 0)
        if saved is None:
            self.save("final", 0, 0, final)
        else:
            require(saved == final, "Continuation final checkpoint mismatch")
        return final
