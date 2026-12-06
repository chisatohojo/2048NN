"""Frozen Phase 7.20 handoff verification and evaluation-only execution."""

import json
import signal
import sys
import time
from pathlib import Path

import psutil
import torch

from learning_2048.afterstate.game import Game, evaluate_game, legacy, unbinary
from learning_2048.afterstate.local_fast import search
from learning_2048.afterstate.local_value import unpack
from learning_2048.afterstate.search import choose
from learning_2048.gen2.live_archive import pair
from learning_2048_phase61.model import load_checkpoint
from scripts.phase70_support import write_json
from scripts.phase71_trial import exclusive_run
from scripts.phase613r_store import Store, sha
from scripts.phase710_config import StopRequested
from scripts.phase720_config import read
from scripts.phase721_guard import BASE, ROOT, RUN, phase_seconds, research_seconds

HANDOFF = Path("artifacts/phase720/phase721-handoff.json")
EVALUATION = RUN / "evaluation"


def verify():
    handoff = read(HANDOFF)
    assert read("artifacts/phase720/completion-audit.json")["formal_training_games"] == 9000
    assert not handoff["evaluation_started"] and handoff["evaluation_games_executed"] == 0
    assert len(handoff["local_models"]) == 9 and len(handoff["evaluation_seeds"]) == 200
    assert len(handoff["fixed_first_generation_models"]) == 5
    config = handoff["evaluation_conditions"]
    assert all(
        config[key] == value
        for key, value in {
            "games_per_condition": 200,
            "total_conditions": 14,
            "total_evaluation_games": 2800,
            "depth": 2,
            "epsilon": 0,
            "weight_updates": False,
            "step_cap": 12000,
            "bootstrap_draws": 20000,
        }.items()
    )
    for model in handoff["all_twelve_models"]:
        raw = Path(model["path"]).read_bytes()
        assert sha(raw) == model["container_sha256"]
        assert sha(unbinary(json.loads(raw)["weights"])) == model["model_sha256"]
    for model in handoff["fixed_first_generation_models"]:
        assert sha(Path(model["path"]).read_bytes()) == model["sha256"]
    assert (
        sha(json.dumps(handoff["evaluation_seeds"]).encode())
        == read("artifacts/phase720/seed-audit.json")["evaluation_seeds_sha256"]
    )
    return handoff


def conditions(handoff):
    rows = []
    for model in handoff["local_models"]:
        params = unpack(unbinary(read(model["path"])["weights"]))

        def decide(_board, choices, _rng, params=params):
            q, nodes, leaves = search(choices, params, 2)
            return choose(q, choices[2]), nodes, leaves

        rows.append((model["id"], decide, model["model_sha256"]))
    for index, model in enumerate(handoff["fixed_first_generation_models"]):
        weights, _ = load_checkpoint(Path(model["path"]))
        weights.flags.writeable = False
        rows.append((f"legacy-{index}", legacy(weights), model["sha256"]))
    return rows


def gate(handoff):
    assert read(ROOT / "protection-before.json")["unchanged"]
    assert read(ROOT / "phase720-before.json")["unchanged"]
    prior = read("artifacts/phase719/technical-gate.json")
    local = prior["local_evaluation_seconds"] * 1.25
    first = prior["first_generation_seconds"] * 1.25
    reserve = 180
    post = (
        sum(
            read(ROOT / name)["seconds"]
            for name in ("protection-before-retry-resources.json", "phase720-before-resources.json")
        )
        * 1.4
    )
    research = research_seconds() + local + first + reserve
    whole = phase_seconds() + local + first + reserve + post + 900
    result = {
        "passed": research <= 1750
        and whole <= 6900
        and 700_000_000 <= 1024**3
        and 400_000_000 <= 2 * 1024**3,
        "local_seconds": local,
        "first_generation_seconds": first,
        "research_forecast_seconds": research,
        "phase_forecast_seconds": whole,
        "replay_and_safe_stop_seconds": reserve,
        "postflight_hash_seconds": post,
        "final_audit_seconds": 900,
        "rss_forecast_bytes": 700_000_000,
        "artifact_forecast_bytes": 400_000_000,
        "handoff_sha256": sha(HANDOFF.read_bytes()),
        "baseline": BASE,
        "conditions": 14,
        "evaluation_games": 2800,
        "training_games": 0,
    }
    write_json(ROOT / "budget-gate.json", result)
    print(json.dumps(result), flush=True)


def evaluate(handoff):
    cpu_started = time.process_time_ns()
    wall_started = time.perf_counter_ns()
    assert read(ROOT / "budget-gate.json")["passed"]
    assert read(ROOT / "tests.json")["tests"] == 666
    stopped = False
    last_disk = 0

    def interrupt(*_):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGINT, interrupt)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, interrupt)

    def guard():
        nonlocal last_disk
        if stopped or research_seconds() >= 1650 or phase_seconds() >= 6500:
            raise StopRequested("Phase 7.21 safe stop")
        if psutil.Process().memory_info().rss >= 950_000_000:
            raise StopRequested("RSS safe stop")
        if time.monotonic() - last_disk >= 10:
            from scripts.phase78_guard import bytes_used

            if bytes_used(ROOT, RUN) >= 1_800_000_000:
                raise StopRequested("Artifact safe stop")
            last_disk = time.monotonic()

    with exclusive_run(RUN / "evaluation.lock"):
        for name, decide, checksum in conditions(handoff):
            for slot, seed in enumerate(handoff["evaluation_seeds"]):
                guard()
                old = pair(EVALUATION / name, slot, 0)
                if old is not None:
                    assert old["model_sha256"] == checksum and old["game"]["seed"] == seed
                    continue
                started = time.perf_counter()
                cpu = time.process_time()
                result = evaluate_game(Game(seed, 12000), name, slot, decide, guard)
                Store(EVALUATION / name).save(
                    slot,
                    0,
                    {
                        **result,
                        "schema_version": 1,
                        "id": f"{name}-{slot:04d}",
                        "model_sha256": checksum,
                        "seconds": time.perf_counter() - started,
                        "cpu_seconds": time.process_time() - cpu,
                        "handoff_sha256": sha(HANDOFF.read_bytes()),
                    },
                )
            print(f"{name}: 200/200 evaluated", flush=True)
    records = list(Store(RUN / "evaluation-clock").iter_records())
    prior = records[-1][1] if records else {"cpu_ns": 0, "wall_ns": 0}
    Store(RUN / "evaluation-clock").save(
        len(records),
        0,
        {
            "id": f"evaluation-clock-{len(records)}",
            "cpu_ns": prior["cpu_ns"] + time.process_time_ns() - cpu_started,
            "wall_ns": prior["wall_ns"] + time.perf_counter_ns() - wall_started,
        },
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    handoff = verify()
    if sys.argv[1] == "verify":
        write_json(
            ROOT / "handoff-audit.json",
            {
                "matched": True,
                "models": 14,
                "seeds": 200,
                "handoff_sha256": sha(HANDOFF.read_bytes()),
                "previous_evaluation_games": 0,
            },
        )
    elif sys.argv[1] == "gate":
        gate(handoff)
    else:
        assert sys.argv[1] == "evaluate"
        evaluate(handoff)
