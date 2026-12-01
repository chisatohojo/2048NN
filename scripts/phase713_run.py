"""Registered paired behavior-depth study, technical gate and resume entry point."""

import argparse
import json
import signal
import subprocess
import time
from pathlib import Path

import numpy as np
import psutil
import torch

from learning_2048.afterstate.game import Game, neural, unbinary
from learning_2048.afterstate.search import action_values, choose
from learning_2048.afterstate.training import Learner, target_values
from learning_2048.afterstate.value import unpack
from learning_2048.gen2.game import replay
from learning_2048.gen2.live_archive import pair
from learning_2048_phase6.kernel import candidates
from scripts.phase70_support import write_json
from scripts.phase71_trial import exclusive_run
from scripts.phase76_run import registration
from scripts.phase78_guard import bytes_used
from scripts.phase613r_store import Store, encode, sha
from scripts.phase710_config import StopRequested, frozen, require
from scripts.phase710_experiment import evaluate, seal, train
from scripts.phase711_run import registered as prior_registration
from scripts.phase712_replay import replay as restore_tape
from scripts.phase713_learning import BehaviorLearner, final_parameters, train_behavior

BASE = "efb13ec482d49f2f9308af78e2cb01f933e2c4c4"
ROOT = Path("runs/phase713")
ARTIFACTS = Path("artifacts/phase713")
RUN = ROOT / "phase713-paired-depth"
TECH = ROOT / "technical"
PLAN = Path("configs/phase713-plan.json")

FROZEN = (
    "network",
    "parameters",
    "reward_scale",
    "step_cap",
    "epsilon",
    "learning_rate",
    "batch",
    "capacity",
    "warmup",
    "update_every",
    "sync_every",
    "checkpoint_games",
    "potential_bound",
    "gradient_bound",
)


def read(path):
    return json.loads(path.read_bytes())


def registered():
    plan, commit = frozen(PLAN)
    prior, _ = prior_registration()
    require(all(plan[k] == prior[k] for k in FROZEN), "Frozen TD settings differ")
    require(
        plan["baseline"] == BASE
        and len(plan["pairs"]) == 3
        and all(len(r["game_seeds"]) == 1000 for r in plan["pairs"])
        and len(plan["evaluation_seeds"]) == 200,
        "Invalid plan",
    )
    for file in (Path(__file__), Path("scripts/phase713_learning.py")):
        raw = subprocess.check_output(
            ["git", "show", f"{commit}:{file.resolve().relative_to(Path.cwd()).as_posix()}"]
        )
        require(
            file.read_bytes().replace(b"\r\n", b"\n") == raw, f"Registered source differs: {file}"
        )
    return plan, commit


def spec_for(template, depth):
    return {**template, "id": f"phase713-depth{depth}-{template['pair']}", "behavior_depth": depth}


def specs(plan):
    return [spec_for(template, depth) for template in plan["pairs"] for depth in (1, 2)]


class Budget:
    def __init__(self, plan, epoch):
        self.limits = plan["limits"]
        self.epoch = epoch
        self.phase_epoch = read(ARTIFACTS / "session.json")["start_epoch"]
        self.stage = "tech"
        self.peak = self.last_disk = 0
        self.interrupted = False
        self.process = psutil.Process()

    @property
    def elapsed(self):
        return time.time() - self.epoch

    def interrupt(self, *_):
        self.interrupted = True

    def __call__(self):
        now = time.time()
        if self.interrupted or self.elapsed >= self.limits[f"{self.stage}_soft"]:
            raise StopRequested(f"Safe cumulative cutoff during {self.stage}")
        if now - self.phase_epoch >= self.limits["whole_soft"]:
            raise StopRequested("Whole-phase cutoff")
        self.peak = max(self.process.memory_info().rss, self.peak)
        if self.peak >= self.limits["rss_soft"]:
            raise StopRequested("Python RSS cutoff")
        if now - self.last_disk >= 10:
            size = bytes_used(ROOT, ARTIFACTS)
            capacity = self.limits["artifact_soft"]
            if self.stage != "evaluation":
                capacity -= self.limits["reserve_eval_bytes"]
            if size >= capacity:
                raise StopRequested("Artifact cutoff")
            self.last_disk = now


def deterministic_archive(path, cap):
    played, updates, latest = [], [], None
    for _, row in Store(path / "checkpoints").iter_records():
        latest = row
        for wrapped in row["games"]:
            game = wrapped["game"]
            replay(game, cap)
            played.append({k: v for k, v in wrapped.items() if k != "action_ns"})
        updates.extend(row["updates"])
    return played, updates, latest


def check_actions(plan, template):
    plan_greedy = {**plan, "epsilon": 0}
    check_plan = {**plan, "epsilon": 1}
    forced = BehaviorLearner(spec_for(template, 2), plan_greedy)
    a = Learner(spec_for(template, 1), check_plan)
    b = BehaviorLearner(spec_for(template, 2), check_plan)
    game = Game(template["game_seeds"][0], plan["step_cap"])
    board = game.board
    initial_rng = game.rng.bit_generator.state
    rng = np.random.default_rng(plan["technical_board_seed"])
    boards = [board, *rng.integers(0, 11, size=(64, 16), dtype=np.int8)]
    comparisons = 0
    for position in boards:
        options = candidates(position)
        if not options[2].any():
            continue
        q, legal, _, _ = action_values(position, forced.parameters, 2)
        require(forced.act(options) == choose(q, legal), "B action differs from reference")
        require(a.act(options) == b.act(options), "Epsilon draw differs")
        comparisons += 1
    require(game.rng.bit_generator.state == initial_rng, "Behavior consumed game RNG")
    require(
        a.exploration.bit_generator.state == b.exploration.bit_generator.state,
        "Epsilon RNG differs",
    )
    terminal = np.array([1, 2, 3, 4, 2, 3, 4, 1, 3, 4, 1, 2, 4, 1, 2, 3], np.int8)
    terminal_q, legal, nodes, leaves = action_values(terminal, forced.parameters, 2)
    require(
        choose(terminal_q, legal) is None and (nodes, leaves) == (1, 0), "Terminal search differs"
    )
    require(float(target_values(forced.target, terminal[None])[0]) == 0, "Terminal TD differs")
    return comparisons


def check_identical_td(plan, template, archive):
    a, b = [BehaviorLearner(spec_for(template, d), plan) for d in (1, 2)]
    identical = 0
    for _, checkpoint in Store(archive / "checkpoints").iter_records():
        for row in checkpoint["games"]:
            pre, after, _, _, _ = restore_tape(row["game"], plan["step_cap"])
            for previous, spawned in zip(after, pre[1:], strict=True):
                left, right = a.observe(previous, spawned), b.observe(previous, spawned)
                require(left == right, "Same observed transitions yielded different updates")
                if left is not None:
                    identical += 1
                    if identical == plan["paired_td_validation_updates"]:
                        require(a.snapshot() == b.snapshot(), "A/B TD state differs")
                        require(
                            a.replay.counters() == b.replay.counters(), "Sampled replay differs"
                        )
                        return identical
    raise RuntimeError("Insufficient real technical transitions to compare A/B TD")


def run_technical(plan, source, budget):
    template = plan["technical"]
    comparisons = check_actions(plan, template)
    a, b = spec_for(template, 1), spec_for(template, 2)
    at, bt = TECH / "depth1", TECH / "depth2"
    # Exercise the frozen legacy loop on the first 24 matched technical games.
    parity = {**a, "game_seeds": a["game_seeds"][:24]}
    old, new = TECH / "legacy-check", TECH / "depth1-check"
    train(old, plan, parity, source, budget, progress=False)
    train_behavior(new, plan, parity, source, budget)
    x, y, last_x = deterministic_archive(old, plan["step_cap"])
    u, v, last_y = deterministic_archive(new, plan["step_cap"])
    require(
        x == u and bool(y) and y == v and last_x["learner"] == last_y["learner"], "A parity failed"
    )

    measured = {
        "1": train_behavior(at, plan, a, source, budget),
        "2": train_behavior(bt, plan, b, source, budget),
    }
    require(
        measured["1"]["initial_sha256"] == measured["2"]["initial_sha256"],
        "Technical initial weights differ",
    )
    require(all(m["updates"] > 0 for m in measured.values()), "Technical updates missing")
    same_transition_updates = check_identical_td(plan, template, at)

    resumable = {**b, "game_seeds": b["game_seeds"][:24]}
    full, partial = TECH / "uninterrupted-check", TECH / "resume-check"
    train_behavior(full, plan, resumable, source, budget)

    def interrupt(_done, game, learner):
        if learner.updates >= 2 and len(game.tape) >= 7:
            raise StopRequested("Technical interruption")

    interrupted = pair(partial / "checkpoints", 0, 0)
    if interrupted is None:
        try:
            train_behavior(partial, plan, resumable, source, budget, hook=interrupt)
            raise RuntimeError("Technical interruption missed")
        except StopRequested as error:
            if str(error) != "Technical interruption":
                raise
    interrupted = pair(partial / "checkpoints", 0, 0)
    require(
        interrupted["active"] is not None and interrupted["learner"]["updates"] >= 2,
        "Technical checkpoint did not preserve a mid-game trained state",
    )
    train_behavior(partial, plan, resumable, source, budget)
    x, y, last_x = deterministic_archive(full, plan["step_cap"])
    u, v, last_y = deterministic_archive(partial, plan["step_cap"])
    require(
        x == u and bool(y) and y == v and last_x["learner"] == last_y["learner"],
        "B restart differs",
    )
    require(last_x["batch_tiles"] == last_y["batch_tiles"], "Resumed batch count differs")

    evaluations = []
    entries = []
    for label, folder in (("1", at), ("2", bt)):
        model = pair(folder / "models", 1, 0)
        entries.append((label, neural(unpack(unbinary(model["weights"])), 2), model["sha256"]))
        played, _, last = deterministic_archive(folder, plan["step_cap"])
        require(len(played) == len(template["game_seeds"]), "Technical records incomplete")
        require(
            last["learner"]["steps"] == sum(r["game"]["step_count"] for r in played),
            "Virtual replay transition detected",
        )
        require(
            last["batch_tiles"]["sampled"] == last["learner"]["updates"] * plan["batch"],
            "Batch measurement invalid",
        )
        evaluations.append(len(played))
    timed = evaluate(
        TECH / "evaluation", plan["technical_evaluation_seeds"], plan["step_cap"], entries, budget
    )
    for name in timed:
        for slot in range(len(plan["technical_evaluation_seeds"])):
            replay(pair(TECH / "evaluation" / name, slot, 0)["game"], plan["step_cap"])
    gate = project(plan, measured, timed, budget.elapsed)
    write_json(
        ARTIFACTS / "technical-gate.json",
        {
            **gate,
            "source": source,
            "training_profiles": measured,
            "evaluation_profiles": timed,
            "technical_seconds": budget.elapsed,
            "peak_python_rss_bytes": budget.peak,
            "reference_boards": comparisons,
            "legacy_parity_games": 24,
            "legacy_parity_updates": len(deterministic_archive(old, plan["step_cap"])[1]),
            "resume_parity_games": 24,
            "technical_replayed_training": sum(evaluations) + 96,
            "technical_replayed_evaluation": len(timed) * len(plan["technical_evaluation_seeds"]),
            "terminal_td": 0,
            "identical_A_B_TD_updates": same_transition_updates,
        },
    )
    print("Technical gate:", gate, flush=True)


def project(plan, train_metrics, eval_metrics, elapsed):
    config = plan["projection"]
    train = {}
    for depth, row in train_metrics.items():
        length = max(
            config["training_floor_moves"][depth],
            row["steps"] / row["games"] * config["length_margin"],
        )
        train[depth] = 3000 * length * row["seconds"] / row["steps"] * config["timing_margin"]
    eval_time = 1200 * max(
        max(config["eval_floor_moves"], row["steps"] / row["games"] * config["length_margin"])
        * row["seconds"]
        / row["steps"]
        * config["timing_margin"]
        for row in eval_metrics.values()
    )
    disk = sum(row["bytes"] / row["games"] * 3000 for row in train_metrics.values())
    disk = int(disk * config["disk_margin"] + config["extra_bytes"])
    projected = elapsed + sum(train.values()) + eval_time + config["reserve_seconds"]
    passed = (
        sum(train.values()) <= config["train_ceiling_seconds"]
        and elapsed + sum(train.values()) <= plan["limits"]["train_soft"]
        and eval_time <= config["eval_ceiling_seconds"]
        and projected <= plan["limits"]["evaluation_soft"]
        and disk < plan["limits"]["artifact_soft"]
    )
    return {
        "passed": passed,
        "train_seconds_by_depth": train,
        "evaluation_seconds": eval_time,
        "total_with_reserve_seconds": projected,
        "projected_bytes": disk,
    }


def run_study(plan, source, budget):
    proof = read(ARTIFACTS / "technical-gate.json")
    require(proof["passed"] and proof["source"] == source, "Technical projection HOLD")
    entries, models, costs = [], {}, {}
    for spec in specs(plan):
        name = spec["id"]
        folder = RUN / name
        receipt = pair(folder / "profile", 0, 0)
        if receipt is None:
            result = train_behavior(folder, plan, spec, source, budget)
            receipt = {"id": f"{name}-profile", "costs": result}
            seal(folder / "profile", 0, receipt)
        costs[name] = receipt["costs"]
        weights, hash_value = final_parameters(RUN, plan, spec, source)
        models[name] = hash_value
        entries.append((name, neural(weights, 2), hash_value))
    for entry in plan["pairs"]:
        a, b = [costs[spec_for(entry, i)["id"]] for i in (1, 2)]
        require(a["initial_sha256"] == b["initial_sha256"], "Paired initial weights differ")
    require(
        len({costs[spec_for(p, 1)["id"]]["initial_sha256"] for p in plan["pairs"]}) == 3,
        "Independent pairs share weights",
    )
    require(sum(row["games"] for row in costs.values()) == 6000, "Missing training games")
    identity = {"source": source, "plan": sha(encode(plan))}
    seal(RUN / "selected", 0, {"id": "selection-frozen", "models": models, **identity})
    budget.stage = "evaluation"
    budget()
    evaluation = evaluate(
        RUN / "evaluation", plan["evaluation_seeds"], plan["step_cap"], entries, budget
    )
    budget()
    require(sum(row["games"] for row in evaluation.values()) == 1200, "Missing evaluation games")
    seal(
        RUN / "final",
        0,
        {
            "id": "study-final",
            **identity,
            "models": models,
            "training_games": 6000,
            "evaluation_games": 1200,
            "train": costs,
            "evaluation": evaluation,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    plan, source = registered()
    require(read(ARTIFACTS / "protection-before.json")["unchanged"], "Preflight assets unverified")
    require(
        read(Path("artifacts/phase712/tests.json"))["tests"] == 634, "Baseline tests unverified"
    )
    with exclusive_run(ROOT / "study.lock"):
        if pair(RUN / "final", 0, 0):
            return
        stamp = registration(
            ROOT / "registration.json", {"source": source, "plan": sha(encode(plan))}
        )
        budget = Budget(plan, stamp["epoch"])
        signal.signal(signal.SIGINT, budget.interrupt)
        if hasattr(signal, "SIGBREAK"):
            signal.signal(signal.SIGBREAK, budget.interrupt)
        status = "error"
        try:
            if not (ARTIFACTS / "technical-gate.json").exists():
                budget()
                TECH.mkdir(parents=True, exist_ok=True)
                run_technical(plan, source, budget)
            if not read(ARTIFACTS / "technical-gate.json")["passed"]:
                status = "HOLD"
                return
            budget.stage = "evaluation" if pair(RUN / "selected", 0, 0) else "train"
            budget()
            run_study(plan, source, budget)
            status = "complete"
        except StopRequested as error:
            status = str(error)
            raise SystemExit(status) from error
        finally:
            write_json(
                ARTIFACTS / f"segment-{time.time_ns()}.json",
                {
                    "status": status,
                    "cumulative_seconds": budget.elapsed,
                    "peak_python_rss_bytes": budget.peak,
                },
            )


if __name__ == "__main__":
    main()
