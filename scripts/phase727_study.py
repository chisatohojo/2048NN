"""Preregistered frozen factorial evaluation; immutable games and resumable active tape."""

import signal
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import torch

from learning_2048.afterstate.game import Game, binary, legacy, unbinary
from learning_2048.afterstate.search import choose
from learning_2048_phase6.kernel import candidates
from learning_2048_phase61.model import load_checkpoint
from scripts.phase70_support import write_json
from scripts.phase71_trial import exclusive_run
from scripts.phase613r_store import Store, sha
from scripts.phase720_config import read
from scripts.phase723_learning import search
from scripts.phase727_guard import BASE, ROOT, RUN, phase_seconds, research_seconds

HANDOFF = Path("artifacts/phase726/phase727-handoff.json")
EVALUATION = RUN / "evaluation"
STOP = False


def verify():
    h = read(HANDOFF)
    reg = read("artifacts/phase726/registration.json")
    assert h["evaluation_seeds"] == reg["evaluation_seeds"]
    assert len(set(h["evaluation_seeds"])) == 200 and len(h["models"]) == 12
    assert not h["evaluation_started"] and h["evaluation_games_executed"] == 0
    assert h["evaluation_conditions"] == reg["phase727"]
    c = h["evaluation_conditions"]
    assert (
        c["depth"] == 2 and c["epsilon"] == 0 and c["step_cap"] == 12000 and not c["weight_updates"]
    )
    assert c["conditions"] == 17 and c["games"] == 3400 and h["bootstrap_draws"] == 20000
    assert read("artifacts/phase726/seed-usage-audit.json")["evaluation_seeds_unused"]
    assert not set(h["evaluation_seeds"]) & set(
        read("artifacts/phase726/seed-usage-audit.json")["used_training_seeds"]
    )
    assert not set(h["evaluation_seeds"]) & set(
        read("artifacts/phase725/seed-usage-audit.json")["evaluation_seeds"]
    )
    assert sha(Path("scripts/phase723_learning.py").read_bytes()) == h["learner_source_sha256"]
    seen = set()
    for m in h["models"]:
        assert sha(Path(m["path"]).read_bytes()) == m["container_sha256"]
        assert sha(unbinary(read(m["path"])["weights"])) == m["model_sha256"]
        assert sha(Path(m["checkpoint_path"]).read_bytes()) == m["checkpoint_sha256"]
        cp = read(m["checkpoint_path"])
        assert cp["complete_games"] == m["training_games"] and cp["active"] is None
        assert cp["learner"]["spec"]["table"] and not cp["learner"]["spec"]["replay"]
        seen.add((m["lineage"], m["training_games"]))
    assert seen == {(b, n) for b in range(3) for n in (500, 1000, 2000, 3000)}
    assert len(h["fixed_first_generation_models"]) == 5
    for m in h["fixed_first_generation_models"]:
        assert sha(Path(m["path"]).read_bytes()) == m["sha256"]
    return h


def conditions(h):
    rows = [
        {**m, "kind": "D"}
        for m in sorted(h["models"], key=lambda m: (m["lineage"], m["training_games"]))
    ]
    rows += [
        {**m, "id": f"legacy-{i}", "kind": "legacy", "model_sha256": m["sha256"]}
        for i, m in enumerate(h["fixed_first_generation_models"])
    ]
    return rows


def gate():
    verify()
    old = read("artifacts/phase726/budget-gate.json")["phase727_reference"]
    core = old["D_seconds"] + old["fixed_controls_seconds"] * 1.25
    reserve = {"journals": 60, "replay_coverage_statistics": 220, "safe_stop": 150}
    research = research_seconds() + core + sum(reserve.values())
    post = (
        max(
            read(ROOT / "protection-before-resources.json")["seconds"],
            read("artifacts/phase726/protection-after-resources.json")["seconds"],
        )
        * 1.2
    )
    whole = phase_seconds() + core + sum(reserve.values()) + post + 600
    checks = {
        "research": research <= 1750,
        "phase": whole <= 6900,
        "rss": 750000000 <= 1024**3,
        "artifacts": 500000000 <= 2 * 1024**3,
    }
    write_json(
        ROOT / "budget-gate.json",
        {
            "baseline": BASE,
            "passed": all(checks.values()),
            "checks": checks,
            "D2400_seconds": old["D_seconds"],
            "legacy1000_seconds": old["fixed_controls_seconds"] * 1.25,
            "D_reference": "Phase725 per-call cost x twice maximum mean D trajectory; all12 models",
            "legacy_reference": "Phase721 actual five-model cost x1.25; 12000-step cap retained",
            "research_forecast_seconds": research,
            "phase_forecast_seconds": whole,
            "reserves_seconds": reserve,
            "postflight_hash_seconds": post,
            "test_build_final_audit_seconds": 600,
            "rss_forecast_bytes": 750000000,
            "artifact_forecast_bytes": 500000000,
            "replay_storage_forecast_bytes": 200000000,
            "models": 17,
            "formal_evaluation_games": 3400,
            "additional_training_games": 0,
            "technical_games": 0,
            "handoff_sha256": sha(HANDOFF.read_bytes()),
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
            if last["active_path"]:
                path = Path(last["active_path"])
                assert path.parent.resolve() == (RUN / "active").resolve()
                prior = next(
                    row
                    for ref, row in Store(RUN / "active").iter_records()
                    if ref["data"] == path.name
                )
            cpu_base, wall_base = last["cpu_seconds"], last["wall_seconds"]
        clock.save(len(entries), 0, {"id": f"start-{len(entries)}", "status": "running"})
        cpu, wall = time.process_time(), time.perf_counter()
        active = None
        try:
            for model in conditions(h):
                name = model["id"]
                if model["kind"] == "D":
                    weights = np.frombuffer(
                        unbinary(read(model["path"])["weights"]), np.float32
                    ).reshape(17, 65536)

                    def decide(board, ch, rng, weights=weights):
                        q, n, count = search(ch, weights, True, 2)
                        return choose(q, ch[2]), n, count
                else:
                    weights, _ = load_checkpoint(Path(model["path"]))
                    weights.flags.writeable = False
                    decide = legacy(weights)
                store = Store(EVALUATION / name)
                sealed = {r["index"]: row for r, row in store.iter_records()}
                for slot, seed in enumerate(h["evaluation_seeds"]):
                    if slot in sealed:
                        row = sealed[slot]
                        assert row["model_sha256"] == model["model_sha256"]
                        assert row["game"]["seed"] == seed
                        assert row["handoff_sha256"] == sha(HANDOFF.read_bytes())
                        continue
                    guard()
                    if prior:
                        assert prior["model_id"] == name and prior["slot"] == slot
                        game = Game.restore(prior["game"])
                        timings = prior["timings"]
                        nodes, leaves = prior["nodes"], prior["leaves"]
                        game_cpu_base, game_wall_base = prior["cpu_seconds"], prior["seconds"]
                        tie_rng = np.random.default_rng(seed + 2**40)
                        tie_rng.bit_generator.state = prior["tie_rng"]
                        prior = None
                    else:
                        game = Game(seed, 12000)
                        timings, nodes, leaves = [], 0, 0
                        tie_rng = np.random.default_rng(seed + 2**40)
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
                        tie_rng,
                    )
                    while not game.done:
                        if len(game.tape) % 64 == 0:
                            guard()
                        started = time.perf_counter_ns()
                        ch = candidates(game.board)
                        action, n, count = decide(game.board, ch, tie_rng)
                        timings.append(time.perf_counter_ns() - started)
                        game.apply(action, ch)
                        nodes += n
                        leaves = (
                            leaves + count if count is not None and leaves is not None else None
                        )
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
                            tie_rng,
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
                            "tie_rng_final": tie_rng.bit_generator.state,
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
                name, slot, game, timings, nodes, leaves, gcpu, gwall, gcb, gwb, tie_rng = active
                seq = len(list((RUN / "active").glob("*.data")))
                ref = Store(RUN / "active").save(
                    seq,
                    0,
                    {
                        "id": f"active-{seq}",
                        "model_id": name,
                        "tie_rng": tie_rng.bit_generator.state,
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
                "models": 17,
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
