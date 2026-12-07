"""Preregistered frozen factorial evaluation; immutable games and resumable active tape."""

import signal
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import torch

from learning_2048.afterstate.game import Game, binary, unbinary
from learning_2048.afterstate.search import choose
from learning_2048_phase6.kernel import candidates
from scripts.phase70_support import write_json
from scripts.phase71_trial import exclusive_run
from scripts.phase613r_store import Store, sha
from scripts.phase720_config import read
from scripts.phase723_learning import search
from scripts.phase725_guard import BASE, ROOT, RUN, phase_seconds, research_seconds

HANDOFF = Path("artifacts/phase724/phase725-handoff.json")
EVALUATION = RUN / "evaluation"
STOP = False


def verify():
    h = read(HANDOFF)
    plan = read("artifacts/phase723/plan.json")
    assert read("artifacts/phase724/closure.json")["formal_training_games"] == 6000
    assert not h["evaluation_started"] and h["evaluation_games_executed"] == 0
    assert h["evaluation_seeds"] == plan["evaluation_seeds"]
    assert len(set(h["evaluation_seeds"])) == 200 and len(h["models"]) == 12
    assert h["depth"] == 2 and h["epsilon"] == 0 and not h["weight_updates"]
    assert h["step_cap"] == 12000 and h["bootstrap_draws"] == 20000
    assert h["primary"] == plan["primary"] and h["multiplicity"] == plan["multiplicity"]
    assert sha(Path("scripts/phase723_learning.py").read_bytes()) == h["source_learner_sha256"]
    ledger = read("artifacts/phase724/seed-usage-audit.json")
    assert ledger["evaluation_seeds_unused"] and ledger["evaluation_games_executed"] == 0
    used = {seed for s in plan["specs"] for seed in s["game_seeds"]}
    tech = set(read("artifacts/phase723/technical-amendment.json")["game_seeds"])
    tech.add(read("artifacts/phase723/seed-ledger.json")["discarded_unsealed_seed"])
    assert not set(h["evaluation_seeds"]) & (used | tech)
    assert [m["spec"] for m in h["models"]] == plan["specs"]
    for m in h["models"]:
        payload = Path(m["path"]).read_bytes()
        assert sha(payload) == m["container_sha256"]
        assert sha(unbinary(read(m["path"])["weights"])) == m["model_sha256"]
        p = Path(m["checkpoint_path"])
        assert sha(p.read_bytes()) == m["checkpoint_sha256"]
        cp = read(p)
        assert cp["complete_games"] == 500 and cp["active"] is None
        assert cp["learner"]["spec"] == m["spec"]
        assert all(k in cp for k in ("torch_rng", "python_rng", "numpy_global_rng"))
        assert (cp["learner"]["replay"] is not None) == m["spec"]["replay"]
    return h


def gate():
    verify()
    old = read("artifacts/phase723/budget-gate.json")
    costs = old["evaluation_seconds"]
    core = sum(costs.values())
    reserve = {"journals": 60, "statistics": 60, "replays": 90, "safe_stop": 120}
    research = research_seconds() + core + sum(reserve.values())
    post = read(ROOT / "protection-before-resources.json")["seconds"] * 1.4
    whole = phase_seconds() + core + sum(reserve.values()) + post + 600
    rss, disk = 700000000, 200000000
    checks = {
        "research": research <= 1750,
        "phase": whole <= 6900,
        "rss": rss <= 1024**3,
        "artifacts": disk <= 2 * 1024**3,
    }
    write_json(
        ROOT / "budget-gate.json",
        {
            "baseline": BASE,
            "passed": all(checks.values()),
            "checks": checks,
            "evaluation_seconds_by_cell": costs,
            "local_1200_seconds": costs["A"] + costs["B"],
            "tuple_1200_seconds": costs["C"] + costs["D"],
            "research_forecast_seconds": research,
            "phase_forecast_seconds": whole,
            "reserves_seconds": reserve,
            "postflight_hash_seconds": post,
            "test_build_final_audit_seconds": 600,
            "rss_forecast_bytes": rss,
            "artifact_forecast_bytes": disk,
            "replay_storage_forecast_bytes": 100000000,
            "evaluation_games": 2400,
            "training_games": 0,
            "reference_moves_per_game": old["evaluation_moves_per_game_reference"],
            "reference": "Phase723 two-step calibration; all12 frozen models; no technical games",
        },
    )


def guard():
    if STOP or research_seconds() >= 1650 or phase_seconds() >= 6500:
        raise RuntimeError("Safe evaluation stop; active tape must be sealed")
    if psutil.Process().memory_info().rss >= 950000000:
        raise RuntimeError("RSS safe stop")


def evaluate():
    h = verify()
    assert read(ROOT / "budget-gate.json")["passed"]
    assert read(ROOT / "tests.json")["tests"] == 666
    with exclusive_run(RUN / "evaluation.lock"):
        clock = Store(RUN / "clock")
        entries = clock.load()
        if entries and entries[-1][1]["status"] == "complete":
            return
        prior = None
        cpu_base = wall_base = 0.0
        if entries:
            last = entries[-1][1]
            assert last["status"] == "paused", "Unsealed interval: inspect; never replay games"
            prior = read(last["active_path"]) if last["active_path"] else None
            cpu_base, wall_base = last["cpu_seconds"], last["wall_seconds"]
        clock.save(len(entries), 0, {"id": f"start-{len(entries)}", "status": "running"})
        cpu, wall = time.process_time(), time.perf_counter()
        active = None
        try:
            for model in h["models"]:
                name = model["id"]
                weights = unbinary(read(model["path"])["weights"])
                if model["spec"]["table"]:
                    weights = np.frombuffer(weights, np.float32).reshape(17, 65536)
                store = Store(EVALUATION / name)
                sealed = {r["index"]: row for r, row in store.iter_records()}
                for slot, seed in enumerate(h["evaluation_seeds"]):
                    if slot in sealed:
                        row = sealed[slot]
                        assert row["model_sha256"] == model["model_sha256"]
                        assert row["game"]["seed"] == seed
                        continue
                    guard()
                    if prior:
                        assert prior["model_id"] == name and prior["slot"] == slot
                        game = Game.restore(prior["game"])
                        timings = prior["timings"]
                        nodes, leaves = prior["nodes"], prior["leaves"]
                        game_cpu_base, game_wall_base = prior["cpu_seconds"], prior["seconds"]
                        prior = None
                    else:
                        game = Game(seed, 12000)
                        timings, nodes, leaves = [], 0, 0
                        game_cpu_base = game_wall_base = 0.0
                    gcpu, gwall = time.process_time(), time.perf_counter()
                    active = (
                        name,
                        slot,
                        game,
                        timings,
                        nodes,
                        leaves,
                        gcpu,
                        gwall,
                        game_cpu_base,
                        game_wall_base,
                    )
                    while not game.done:
                        if len(game.tape) % 64 == 0:
                            guard()
                        started = time.perf_counter_ns()
                        ch = candidates(game.board)
                        q, n, count = search(ch, weights, model["spec"]["table"], 2)
                        action = choose(q, ch[2])
                        timings.append(time.perf_counter_ns() - started)
                        game.apply(action, ch)
                        nodes += n
                        leaves += count
                        active = (
                            name,
                            slot,
                            game,
                            timings,
                            nodes,
                            leaves,
                            gcpu,
                            gwall,
                            game_cpu_base,
                            game_wall_base,
                        )
                    import zlib

                    store.save(
                        slot,
                        0,
                        {
                            "id": f"{name}-{slot}",
                            "game": game.record(name, slot),
                            "model_sha256": model["model_sha256"],
                            "nodes": nodes,
                            "leaves": leaves,
                            "cpu_seconds": game_cpu_base + time.process_time() - gcpu,
                            "seconds": game_wall_base + time.perf_counter() - gwall,
                            "inference_ns": binary(
                                zlib.compress(np.asarray(timings, dtype="<u8").tobytes(), 1)
                            ),
                            "handoff_sha256": sha(HANDOFF.read_bytes()),
                        },
                    )
                    active = None
                print(name, "200/200 evaluation complete", flush=True)
            clock.save(
                len(clock.load()),
                0,
                {
                    "id": "complete",
                    "status": "complete",
                    "cpu_seconds": cpu_base + time.process_time() - cpu,
                    "wall_seconds": wall_base + time.perf_counter() - wall,
                },
            )
        except BaseException:
            if active:
                name, slot, game, timings, nodes, leaves, gcpu, gwall, gcb, gwb = active
                seq = len(list((RUN / "active").glob("*.data")))
                ref = Store(RUN / "active").save(
                    seq,
                    0,
                    {
                        "id": f"active-{seq}",
                        "model_id": name,
                        "slot": slot,
                        "game": game.snapshot(),
                        "timings": timings,
                        "nodes": nodes,
                        "leaves": leaves,
                        "cpu_seconds": gcb + time.process_time() - gcpu,
                        "seconds": gwb + time.perf_counter() - gwall,
                    },
                )
                path = RUN / "active" / ref["data"]
            else:
                path = None
            clock.save(
                len(clock.load()),
                0,
                {
                    "id": "paused",
                    "status": "paused",
                    "active_path": str(path) if path else None,
                    "cpu_seconds": cpu_base + time.process_time() - cpu,
                    "wall_seconds": wall_base + time.perf_counter() - wall,
                },
            )
            raise


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    def stop(*_):
        global STOP
        STOP = True

    signal.signal(signal.SIGINT, stop)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, stop)
    if sys.argv[1] == "verify":
        h = verify()
        write_json(
            ROOT / "handoff-audit.json",
            {
                "matched": True,
                "models": 12,
                "checkpoints": 12,
                "evaluation_seeds": 200,
                "previous_evaluation_games": 0,
                "additional_training_games": 0,
                "handoff_sha256": sha(HANDOFF.read_bytes()),
                "baseline": BASE,
            },
        )
    else:
        {"gate": gate, "evaluate": evaluate}[sys.argv[1]]()
