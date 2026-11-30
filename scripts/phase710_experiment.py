"""Transactional training and immutable per-game evaluation records."""

import time

from learning_2048.afterstate.game import Game, binary, evaluate_game, neural, unbinary
from learning_2048.afterstate.training import Learner
from learning_2048.afterstate.value import checksum, unpack
from learning_2048.gen2.live_archive import layout, pair
from learning_2048_phase6.kernel import candidates
from scripts.phase613r_store import Store, encode, sha
from scripts.phase710_config import StopRequested, controls, require


def seal(root, index, value):
    previous = pair(root, index, 0)
    if previous is None:
        Store(root).save(index, 0, value)
    else:
        require(previous == value, f"Immutable record differs: {root}/{index}")


def model_record(raw, name, stage, identity):
    return {
        "schema_version": 1,
        "id": f"{name}-{stage}",
        "sha256": checksum(raw),
        "weights": binary(raw),
        "identity": identity,
    }


def checkpoint_identity(plan, spec, source):
    return sha(encode({"plan": plan, "lineage": spec, "source": source}))


def checkpoint_rows(root, identity):
    previous = 0
    for ordinal, (ref, row) in enumerate(Store(root / "checkpoints").iter_records()):
        complete = row["complete_games"]
        require(
            ref["index"] == ordinal
            and ref["sequence"] == 0
            and row["schema_version"] == 1
            and row["identity"] == identity
            and complete == previous + len(row["games"])
            and [g["game"]["generation"] for g in row["games"]] == list(range(previous, complete)),
            "Training checkpoint chain differs",
        )
        previous = complete
        yield ref, row


def train(root, plan, spec, source, guard, *, hook=None, progress=True):
    identity = checkpoint_identity(plan, spec, source)
    learner = Learner(spec, plan)
    schedule = spec["game_seeds"]
    completed, serial = 0, 0
    game = None
    games, updates = [], []
    started = time.perf_counter()
    seal(root / "models", 0, model_record(learner.initial, spec["id"], "initial", identity))
    previous = None
    for ref, row in checkpoint_rows(root, identity):
        previous = row
        serial = ref["index"] + 1
    if previous is not None:
        learner.restore(previous["learner"])
        completed = previous["complete_games"]
        if previous["active"] is not None:
            game = Game.restore(previous["active"])
            require(game.seed == schedule[completed] and not game.done, "Invalid active game")

    def save():
        nonlocal serial
        Store(root / "checkpoints").save(
            serial,
            0,
            {
                "schema_version": 1,
                "id": f"{spec['id']}-checkpoint-{serial}",
                "identity": identity,
                "complete_games": completed,
                "active": game.snapshot() if game else None,
                "learner": learner.snapshot(),
                "weight_l2_from_initial": learner.weight_distance(),
                "games": games,
                "updates": updates,
            },
        )
        serial += 1
        games.clear()
        updates.clear()

    try:
        while completed < len(schedule):
            guard()
            if game is None:
                game = Game(schedule[completed], plan["step_cap"])
            choices = candidates(game.board)
            while not game.done:
                if len(game.tape) % 128 == 0:
                    guard()
                if hook is not None:
                    hook(learner, game)
                action = learner.act(choices)
                after, choices = game.apply(action, choices)
                update = learner.observe(after, game.board)
                if update is not None:
                    updates.append(update)
            games.append(
                {
                    "game": game.record(spec["id"], completed),
                    "cumulative_steps": learner.steps,
                    "updates": learner.updates,
                    "random_actions": learner.random_actions,
                    "buffer_size": learner.replay.size,
                    "syncs": learner.syncs,
                }
            )
            completed += 1
            game = None
            if completed % plan["checkpoint_games"] == 0 or completed == len(schedule):
                save()
                if progress:
                    print(
                        f"{spec['id']} games={completed}/{len(schedule)} steps={learner.steps}"
                        f" updates={learner.updates}",
                        flush=True,
                    )
    except StopRequested:
        if game is not None or games:
            save()
        raise
    final = model_record(learner.online.weights(), spec["id"], "final", identity)
    seal(root / "models", 1, final)
    return {
        "games": completed,
        "steps": learner.steps,
        "updates": learner.updates,
        "syncs": learner.syncs,
        "random_actions": learner.random_actions,
        "seconds": time.perf_counter() - started,
        "initial_sha256": checksum(learner.initial),
        "final_sha256": final["sha256"],
    }


def neural_models(root, spec):
    name = spec["id"]
    initial, final = (pair(root / name / "models", i, 0) for i in (0, 1))
    require(initial["identity"] == final["identity"], "Initial and final model identity differs")
    for row, stage in ((initial, "initial"), (final, "final")):
        raw = unbinary(row["weights"])
        require(
            row["id"] == f"{name}-{stage}" and checksum(raw) == row["sha256"],
            "Model checkpoint identity or hash differs",
        )
        yield f"{name}-{stage}-1", neural(unpack(raw), 1), row["sha256"]
        if stage == "final":
            yield f"{name}-{stage}-2", neural(unpack(raw), 2), row["sha256"]


def conditions(root, plan, specs):
    for spec in specs:
        yield from neural_models(root, spec)
    yield from controls(plan)


def evaluate(root, seeds, cap, condition_rows, guard, *, warm=False):
    measurements = {}
    for name, decide, weight_sha in condition_rows:
        condition = root / name
        keys = layout(root, name)
        require(
            keys == [(i, 0) for i in range(len(keys))] and len(keys) <= len(seeds),
            "Evaluation game sequence differs",
        )
        if warm:
            example = Game(seeds[0], cap)
            decide(example.board, candidates(example.board), example.rng)
        steps = 0
        started = time.perf_counter()
        for slot, seed in enumerate(seeds):
            guard()
            row = pair(condition, slot, 0)
            if row is None:
                row = {
                    "schema_version": 1,
                    "id": f"{name}-{slot:04d}",
                    "model_sha256": weight_sha,
                    **evaluate_game(Game(seed, cap), name, slot, decide, guard),
                }
                Store(condition).save(slot, 0, row)
            game = row["game"]
            require(
                row["model_sha256"] == weight_sha
                and row["id"] == f"{name}-{slot:04d}"
                and game["individual_id"] == name
                and game["generation"] == slot
                and game["seed"] == seed,
                "Evaluation record identity differs",
            )
            steps += game["step_count"]
        measurements[name] = {
            "model_sha256": weight_sha,
            "games": len(seeds),
            "steps": steps,
            "seconds": time.perf_counter() - started,
        }
        print(f"{name} evaluated games={len(seeds)} steps={steps}", flush=True)
    return measurements
