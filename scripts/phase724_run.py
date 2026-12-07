"""Training-only adapter over the unchanged Phase7.23 learners."""
# ruff: noqa: E501 -- fixed registration text.

import random
import signal
import time
from pathlib import Path

import numpy as np
import psutil
import torch

from learning_2048.afterstate.game import Game, binary
from learning_2048_phase6.kernel import candidates
from scripts.phase70_support import write_json
from scripts.phase71_trial import exclusive_run
from scripts.phase613r_store import Store, sha
from scripts.phase720_config import read
from scripts.phase723_learning import Learner
from scripts.phase724_guard import BASE, ROOT, RUN, phase_seconds, research_seconds

STOP = False


def guard():
    if (
        STOP
        or research_seconds() > 1650
        or phase_seconds() > 6500
        or psutil.Process().memory_info().rss > 950000000
    ):
        raise RuntimeError("Training safe stop; preserve current full state")


def register():
    plan = read("artifacts/phase723/plan.json")
    assert not Path("runs/phase723/formal").exists()
    assert read("artifacts/phase723/closure.json")["formal_training_games"] == 0
    tech = set(read("artifacts/phase723/technical-amendment.json")["game_seeds"])
    formal = {s for row in plan["specs"] for s in row["game_seeds"]}
    assert len(formal) == 1500 and not formal.intersection(tech)
    assert not formal.intersection(plan["evaluation_seeds"])
    source = Path("scripts/phase723_learning.py")
    expected = read("artifacts/phase723/quality.json")["source_sha256"][source.as_posix()]
    assert sha(source.read_bytes()) == expected
    write_json(
        ROOT / "registration.json",
        {
            "baseline": BASE,
            "specs": plan["specs"],
            "learner_source_sha256": expected,
            "learning_settings_changed": False,
            "formal_training_games": 6000,
            "formal_evaluation_games": 0,
            "evaluation_seeds_reserved": plan["evaluation_seeds"],
            "seed_history": "Phase723 formal gameplay0, seed ledger reserved; technical disjoint; init audits only",
            "checkpoint_policy": "immutable250/500 and safe stop; per-game journals; refuse an unsealed previous interval",
            "statistical_evaluation": "Phase725 only; same primary effects, Bonferroni and paired units as723",
        },
    )


def gate():
    old = read("artifacts/phase723/budget-gate.json")
    tech = read("artifacts/phase723/technical.json")
    training = sum(old["training_seconds"].values())
    research = research_seconds() + training + 30 + 100 + 180
    post = read(ROOT / "protection-before-resources.json")["seconds"] * 1.4
    whole = phase_seconds() + post + training + 30 + 100 + 180 + 600
    checks = {
        "research": research <= 1750,
        "whole_phase": whole <= 6900,
        "rss": old["peak_measured_rss_bytes"] <= 1024**3,
        "artifacts": 800000000 <= 2 * 1024**3,
    }
    write_json(
        ROOT / "budget-gate.json",
        {
            "passed": all(checks.values()),
            "checks": checks,
            "research_forecast_seconds": research,
            "phase_forecast_seconds": whole,
            "training_seconds": old["training_seconds"],
            "training_cpu_seconds": {
                c: old["training_seconds"][c] * t["cpu_seconds"] / t["seconds"]
                for c, t in tech.items()
            },
            "update_count_reference": {c: t["updates"] * 1500 / 31 * 2 for c, t in tech.items()},
            "optimizer_bytes_per_model": {c: t["optimizer_bytes"] for c, t in tech.items()},
            "checkpoint_reference_bytes_per_model": {
                c: t["checkpoint_bytes"] for c, t in tech.items()
            },
            "replay_capacity_bytes_per_model": {
                c: 50000 * 2 * 16 if c in "AC" else 0 for c in "ABCD"
            },
            "reference_rule": "Phase723 P75 game CPU/wall with trajectory-growth factor2; full immutable journals included in reserve",
            "cpu_reference": "Phase723 technical CPU and core wall, not equal-CPU comparison",
            "checkpoint_seconds": 30,
            "journal_seconds": 100,
            "replay_statistics_safe_stop_seconds": 180,
            "postflight_hash_seconds": post,
            "final_audit_seconds": 600,
            "artifact_forecast_bytes": 800000000,
            "rss_forecast_bytes": old["peak_measured_rss_bytes"],
            "phase725_evaluation_reference_seconds": old["evaluation_seconds"],
            "evaluation_games_executed": 0,
        },
    )


def fit(s, plan):
    folder = RUN / "study" / s["id"]
    clock = Store(folder / "clock")
    records = list(clock.iter_records())
    if records and records[-1][1].get("status") == "complete":
        assert read(folder / "summary.json")["games"] == 500
        return
    learner = Learner(s, plan)
    prior = None
    cpu_base = wall_base = 0.0
    if records:
        assert records[-1][1].get("status") == "paused", (
            "Unsealed interval: do not replay completed games"
        )
        last = records[-1][1]
        prior = Store(folder / "checkpoints").load()[last["checkpoint_sequence"]][1]
        learner.restore(prior["learner"])
        if "torch_rng" in prior:
            torch.set_rng_state(torch.tensor(prior["torch_rng"], dtype=torch.uint8))
            random.setstate(_tuple(prior["python_rng"]))
            state = prior["numpy_global_rng"]
            np.random.set_state((state[0], np.array(state[1], dtype=np.uint32), *state[2:]))
        cpu_base, wall_base = last["cpu_seconds"], last["wall_seconds"]
    clock.save(
        len(records),
        0,
        {"id": f"start-{len(records)}", "status": "running", "started": time.time(), "spec": s},
    )
    cpu = time.process_time()
    wall = time.perf_counter()
    batches = np.zeros(18, np.int64)
    if prior:
        batches[:] = prior["batch_max_rank_counts"]
    if learner.replay is not None:
        original = learner.replay.sample

        def tracked(rng, size):
            sample = original(rng, size)
            batches[:] += np.bincount(sample[:, 0].max(axis=1), minlength=18)
            return sample

        learner.replay.sample = tracked
    if not list(Store(folder / "models").iter_records()):
        Store(folder / "models").save(
            0,
            0,
            {
                "id": s["id"] + "-initial",
                "weights": binary(learner.initial),
                "sha256": sha(learner.initial),
                "spec": s,
            },
        )
    game = Game.restore(prior["active"]) if prior and prior["active"] else None
    complete = prior["complete_games"] if prior else 0
    pending = prior.get("pending_updates", []) if prior else []
    last_game_rng = prior.get("last_game_rng") if prior else None
    peak = 0

    def snapshot(index, active=None):
        state = learner.snapshot()
        global_numpy = list(np.random.get_state())
        global_numpy[1] = global_numpy[1].tolist()
        Store(folder / "checkpoints").save(
            index,
            0,
            {
                "id": f"{s['id']}-cp-{index}",
                "learner": state,
                "active": active,
                "complete_games": complete,
                "cpu_seconds": cpu_base + time.process_time() - cpu,
                "wall_seconds": wall_base + time.perf_counter() - wall,
                "pending_updates": pending,
                "last_game_rng": last_game_rng,
                "torch_rng": torch.get_rng_state().tolist(),
                "python_rng": random.getstate(),
                "numpy_global_rng": global_numpy,
                "batch_max_rank_counts": batches.tolist(),
                "architecture": "tuple16" if s["table"] else "local72-16-272-64-1",
                "learning_method": "replay-dense-adam" if s["replay"] else "normalized-online-TD",
            },
        )

    try:
        for slot, seed in enumerate(s["game_seeds"]):
            if slot < complete:
                continue
            guard()
            if game is None:
                game = Game(seed, 12000)
            assert game.seed == seed
            updates = pending
            beforecpu = time.process_time()
            beforewall = time.perf_counter()
            while not game.done:
                if learner.steps % 64 == 0:
                    guard()
                    peak = max(peak, psutil.Process().memory_info().rss)
                ch = candidates(game.board)
                a = learner.act(ch)
                after, _ = game.apply(a, ch)
                row = learner.observe(after, game.board)
                if row is not None:
                    updates.append(row)
            Store(folder / "games").save(
                slot,
                0,
                {
                    "id": f"{s['id']}-game-{slot}",
                    "game": game.record(s["id"], slot),
                    "updates": updates,
                    "steps": learner.steps,
                    "update_count": learner.updates,
                    "cpu_seconds": time.process_time() - beforecpu,
                    "wall_seconds": time.perf_counter() - beforewall,
                },
            )
            complete = slot + 1
            last_game_rng = game.rng.bit_generator.state
            game = None
            pending = []
            if complete % 100 == 0:
                raw = learner.raw()
                delta = np.frombuffer(raw, np.float32).astype(float) - np.frombuffer(
                    learner.initial, np.float32
                )
                assert np.isfinite(delta).all()
                Store(folder / "diagnostics").save(
                    complete,
                    0,
                    {
                        "id": f"diag-{complete}",
                        "games": complete,
                        "weight_change_l2": float(np.linalg.norm(delta)),
                        "changed_parameter_fraction": float(np.mean(delta != 0)),
                        "batch_max_rank_counts": batches.tolist(),
                        "buffer_max_rank_counts": np.bincount(
                            learner.replay.data[: learner.replay.size, 0].max(axis=1), minlength=18
                        ).tolist()
                        if learner.replay
                        else None,
                        "steps": learner.steps,
                        "updates": learner.updates,
                        "nonfinite": 0,
                    },
                )
                print(s["id"], complete, learner.steps, learner.updates, flush=True)
            if complete in (250, 500):
                snapshot(complete)
        raw = learner.raw()
        ref = Store(folder / "models").save(
            500,
            0,
            {"id": s["id"] + "-final", "weights": binary(raw), "sha256": sha(raw), "spec": s},
        )
        summary = {
            "id": s["id"],
            "games": 500,
            "steps": learner.steps,
            "updates": learner.updates,
            "online_updates": learner.updates if not s["replay"] else None,
            "cpu_seconds": cpu_base + time.process_time() - cpu,
            "wall_seconds": wall_base + time.perf_counter() - wall,
            "peak_rss_bytes": peak,
            "model_sha256": sha(raw),
            "model_ref": ref,
            "checkpoint_index": 500,
            "spec": s,
            "bytes": sum(p.stat().st_size for p in folder.rglob("*") if p.is_file()),
        }
        write_json(folder / "summary.json", summary)
        clock.save(
            len(list(clock.iter_records())), 0, {"id": "end", "status": "complete", **summary}
        )
    except BaseException:
        cp = Store(folder / "checkpoints")
        sequence = len(cp.load())
        snapshot(10000 + sequence, game.snapshot() if game else None)
        clock.save(
            len(list(clock.iter_records())),
            0,
            {
                "id": f"paused-{sequence}",
                "status": "paused",
                "checkpoint_sequence": sequence,
                "cpu_seconds": cpu_base + time.process_time() - cpu,
                "wall_seconds": wall_base + time.perf_counter() - wall,
            },
        )
        raise


def train():
    assert read(ROOT / "budget-gate.json")["passed"]
    assert read(ROOT / "tests.json")["tests"] == 666
    with exclusive_run(RUN / "training.lock"):
        for s in read(ROOT / "registration.json")["specs"]:
            fit(s, read("artifacts/phase723/plan.json"))


def _tuple(value):
    return tuple(map(_tuple, value)) if isinstance(value, list) else value


if __name__ == "__main__":
    import sys

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    def stop(*_):
        global STOP
        STOP = True

    signal.signal(signal.SIGINT, stop)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, stop)
    {"register": register, "gate": gate, "train": train}[sys.argv[1]]()
