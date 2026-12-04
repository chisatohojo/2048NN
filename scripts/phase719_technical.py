"""Bitwise output, optimizer, complete training and interrupted-resume evidence."""

import subprocess
import time
from bisect import bisect_left
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import psutil
import torch

from learning_2048.afterstate import local_fast, local_value
from learning_2048.afterstate.game import unbinary
from learning_2048.afterstate.search import choose
from learning_2048.afterstate.training import input_features, target_values
from learning_2048.gen2.live_archive import pair
from learning_2048_phase6.kernel import candidates
from scripts import phase717_learning as runner
from scripts.phase70_support import write_json
from scripts.phase613r_store import sha
from scripts.phase710_config import StopRequested, require
from scripts.phase716_config import nested_seeds, read
from scripts.phase716_learning import LocalLearner, local_search
from scripts.phase716_technical import check_exact, compare_state, samples
from scripts.phase717_config import prior_generated_seeds
from scripts.phase717_technical import clock_check
from scripts.phase718_study import lineage, registered
from scripts.phase719_guard import ROOT, RUN
from scripts.phase719_learning import FastLocalLearner
from scripts.phase719_profile import configure, fixture


def bitwise(left, right):
    a, b = np.asarray(left), np.asarray(right)
    require(
        a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes(),
        "Bitwise comparison failed",
    )


def seeds(config, plan):
    history = set(prior_generated_seeds(read(Path("configs/phase716-plan.json"))))
    files = [p for p in Path("configs").glob("*.json") if p.name != "phase719-plan.json"]
    files += [p for p in Path("artifacts").rglob("*seed*.json") if ROOT not in p.parents]
    for path in files:
        history.update(nested_seeds(read(path)))
    p717 = read(Path("configs/phase717-plan.json"))
    for row in p717["pairs"]:
        base = row["seed_base"]
        history.update(range(base + 1, base + 5))
        history.update(range(base + 100, base + 100 + p717["training_seed_prefix_capacity"]))
    for prior_plan in (p717, plan):
        base = prior_plan["technical_seed_base"]
        history.update(range(base, base + 100000))
    new = lineage("phase719-technical-local", config["technical_seed_base"], 24)
    values = [new[k] for k in ("initialization_seed", "exploration_seed", "sampling_seed")]
    values += new["game_seeds"]
    require(len(set(values)) == 27 and not history.intersection(values), "Technical seed collision")
    intervals = [
        i
        for r in read(Path("artifacts/phase70/legacy-seed-ledger.json"))["entries"]
        for i in r["exact_recorded_intervals_inclusive"]
    ]
    ordered = sorted(values)
    for lo, hi in intervals:
        index = bisect_left(ordered, lo)
        require(index == len(ordered) or ordered[index] > hi, "Legacy seed collision")
    completion = read(Path("artifacts/phase718/completion-audit.json"))
    require(
        completion["formal_training_games"] == completion["formal_evaluation_games"] == 0,
        "Formal seed use needs investigation",
    )
    require(not Path("runs/phase718/study").exists(), "Unexpected prior formal data")
    write_json(
        ROOT / "seed-audit.json",
        {
            "overlap": 0,
            "technical_values": values,
            "history_values": len(history),
            "history_files": len(files),
            "legacy_intervals": len(intervals),
            "formal_plan_sha256": sha(Path("configs/phase718-plan.json").read_bytes()),
            "formal_seeds_retained": True,
            "prior_formal_games": 0,
        },
    )
    return new


def numerical(spec, plan):
    saved = fixture()
    boards = np.array(saved["boards"], np.int8)
    weights = [
        unbinary(saved["initial"]),
        unbinary(saved["state"]["online"]),
        local_value.initialize(spec["initialization_seed"]),
    ]
    comparisons = 0
    for raw in weights:
        arrays = local_value.unpack(raw)
        ids = np.minimum(boards[:, local_value.PATTERNS], 17).astype(np.int64)
        ids += np.arange(4) * 18
        bitwise(ids, local_fast.pattern_ids(boards))
        a, b = [f(boards, *arrays[:2]) for f in (local_value.first_layer, local_fast.first_layer)]
        bitwise(a, b)
        bitwise(np.tanh(a), np.tanh(b))
        bitwise(np.tanh(a).reshape(128, 272), np.tanh(b).reshape(128, 272))
        for count in (1, 128):
            bitwise(
                local_value.predict(boards[:count], arrays),
                local_fast.predict(boards[:count], arrays),
            )
        for board in boards:
            choices = candidates(board)
            for depth in (1, 2):
                old, new = [f(choices, arrays, depth) for f in (local_search, local_fast.search)]
                bitwise(old[0], new[0])
                require(
                    old[1:] == new[1:] and choose(old[0], choices[2]) == choose(new[0], choices[2]),
                    "Search tree or best action changed",
                )
                comparisons += 1
    old, new = LocalLearner(spec, plan), FastLocalLearner(spec, plan)
    for learner in (old, new):
        learner.restore(saved["state"])
    active = input_features(boards)
    bitwise(
        old.online.local_features(active).detach().numpy(),
        new.online.local_features(active).detach().numpy(),
    )
    a, b = [target_values(x.target, boards) for x in (old, new)]
    bitwise(a.numpy(), b.numpy())
    for learner, targets in ((old, a), (new, b)):
        loss = torch.nn.functional.huber_loss(learner.online(active), targets, delta=1.0)
        learner.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        learner.measured_loss = loss.detach().numpy()
    bitwise(old.measured_loss, new.measured_loss)
    for a, b in zip(old.online.parameters(), new.online.parameters(), strict=True):
        bitwise(a.grad.numpy(), b.grad.numpy())
    for learner in (old, new):
        learner.optimizer.step()
    compare_state(old.snapshot(), new.snapshot())
    return {
        "bitwise": True,
        "weight_sets": 3,
        "boards": 128,
        "search_comparisons": comparisons,
        "action_changes": 0,
        "checks": [
            "pattern_ids",
            "local_preactivation",
            "local_output",
            "concatenated",
            "afterstate_values",
            "all_q_values",
            "neural1",
            "neural2",
            "td_target",
            "loss",
            "gradients",
            "updated_weights",
            "adam",
        ],
        "tolerance_used_for_old_new": 0,
    }


@contextmanager
def implementation(learner_type, durations):
    original_type = runner.LEARNERS["local"]
    original_game = runner.Training.play_game

    def play_game(engine, clock, hook):
        started = time.perf_counter_ns()
        result = original_game(engine, clock, hook)
        durations.append(time.perf_counter_ns() - started)
        return result

    runner.LEARNERS["local"] = learner_type
    runner.Training.play_game = play_game
    try:
        yield
    finally:
        runner.LEARNERS["local"] = original_type
        runner.Training.play_game = original_game


def train_one(stage, learner_type, plan, spec, source, guard, hook=None):
    path = RUN / "technical" / stage / spec["id"]
    durations = []
    with implementation(learner_type, durations):
        started = time.perf_counter()
        receipt = runner.train(path, plan, spec, source, guard, hook=hook)
        seconds = time.perf_counter() - started
    return {"receipt": receipt, "seconds_including_save": seconds, "game_ns": durations}


def main():
    configure()
    config = read(Path("configs/phase719-plan.json"))
    plan, _ = registered()
    spec = seeds(config, plan)
    source = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    started = time.perf_counter()
    from scripts import phase718_guard

    phase718_guard.ROOT, phase718_guard.RUN = ROOT, RUN
    prior = phase718_guard.spent(exclude="research-technical")

    def guard():
        require(
            prior + time.perf_counter() - started < config["technical_wall_limit_seconds"],
            "Predeclared technical allocation exhausted",
        )

    calibration = clock_check()
    proof = numerical(spec, plan)
    # Save implementation identity separately without changing legacy learner/model schemas.
    write_json(
        ROOT / "implementation.json",
        {
            "id": local_fast.IMPLEMENTATION,
            "source": source,
            "files": {
                p: sha(Path(p).read_bytes())
                for p in (
                    "src/learning_2048/afterstate/local_fast.py",
                    "scripts/phase719_learning.py",
                )
            },
            "old_model_schema_unchanged": True,
            "default_unchanged": True,
        },
    )
    normal = {}
    # Warm each implementation without consuming any experiment game or sampling RNG.
    boards = np.array(fixture()["boards"], np.int8)
    for learner_type in (LocalLearner, FastLocalLearner):
        learner = learner_type(spec, plan)
        target_values(learner.target, boards)
        learner.online(input_features(boards)).sum().backward()
        learner.act(candidates(boards[0]))
    for stage, learner_type in (("old", LocalLearner), ("continuous", FastLocalLearner)):
        normal[stage] = train_one(stage, learner_type, plan, spec, source, guard)

    def interrupt(slot, game, _clock):
        if [slot, len(game.tape)] == config["technical_interrupt"]:
            raise StopRequested("Phase 7.19 controlled active-game pause")

    split = RUN / "technical/split" / spec["id"]
    if pair(split / "clock-end", 0, 0) is None:
        try:
            train_one("split", FastLocalLearner, plan, spec, source, guard, interrupt)
        except StopRequested as exc:
            require(str(exc) == "Phase 7.19 controlled active-game pause", "Unexpected pause")
        else:
            raise RuntimeError("Controlled pause boundary not reached")
    resumed = train_one("split", FastLocalLearner, plan, spec, source, guard)
    data = [
        samples(RUN / "technical" / stage, plan, spec, source)
        for stage in ("old", "continuous", "split")
    ]
    check_exact(data[0], data[1])
    check_exact(data[1], data[2])
    pause = pair(split / "clock-end", 0, 0)
    continuation = pair(split / "clock-start", 1, 0)
    require(
        pause["cpu_ns"] == continuation["cpu_base_ns"]
        and pause["wall_ns"] == continuation["wall_base_ns"],
        "Cumulative clocks changed",
    )
    checkpoint = pair(split / "checkpoints", 0, 0)
    require(
        checkpoint["active"] is not None and pause["cpu_ns"] >= checkpoint["cpu_ns"] > 0,
        "Active checkpoint or confirmed CPU time missing",
    )
    # Preserve 25-game checkpoint cadence. Attribute final sealing overhead evenly to blocks.
    block_costs = {}
    for key, row in normal.items():
        times = row["game_ns"]
        require(len(times) == 24, "Unexpected repeated or missing game")
        overhead = row["seconds_including_save"] - sum(times) / 1e9
        block_costs[key] = [sum(times[i : i + 8]) / 1e9 + overhead / 3 for i in (0, 8, 16)]
    ratios = [b / a for a, b in zip(block_costs["old"], block_costs["continuous"], strict=True)]
    games, updates, state = data[1]
    seconds = normal["continuous"]["seconds_including_save"]
    result = {
        "source": source,
        "calibration": calibration,
        "numerical": proof,
        "exact_training_and_resume": True,
        "technical_games": 72,
        "games_per_run": 24,
        "updates_each": len(updates),
        "block_costs_seconds": block_costs,
        "training_new_old_ratios": ratios,
        "training_ratio": max(ratios),
        "runs": normal,
        "resumed": resumed,
        "paused_cpu_ns": pause["cpu_ns"],
        "paused_wall_ns": pause["wall_ns"],
        "games_per_second": 24 / seconds,
        "moves_per_second": state["steps"] / seconds,
        "updates_per_second": state["updates"] / seconds,
        "steps_each": state["steps"],
        "cpu_time_carried_exact": True,
        "rss_bytes": psutil.Process().memory_info().rss,
        "technical_2048": sum(g["max_tile"] >= 2048 for g in games),
        "technical_4096": sum(g["max_tile"] >= 4096 for g in games),
        "all_72_replayed": True,
    }
    write_json(ROOT / "technical.json", result)
    print(
        f"72 replays bitwise; updates={len(updates)}, training ratio={max(ratios):.4f}", flush=True
    )


if __name__ == "__main__":
    main()
