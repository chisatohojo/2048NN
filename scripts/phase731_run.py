"""Paired collection-depth experiment; inherited one-step TD is unchanged."""

# ruff: noqa: E501
import random
import signal
import time
from pathlib import Path

import numpy as np
import psutil
import torch

from learning_2048.afterstate.game import Game, binary, unbinary
from learning_2048_phase6.kernel import candidates
from learning_2048_phase14.mechanics import PATTERNS
from scripts.phase70_support import write_json
from scripts.phase71_trial import exclusive_run
from scripts.phase613r_store import Store, sha
from scripts.phase720_config import read
from scripts.phase723_learning import indices
from scripts.phase726_run import pack, restore_rng, unpack
from scripts.phase728_run import CollectionLearner
from scripts.phase731_guard import ROOT, RUN, phase_seconds, research_seconds

STOP = False
LAST_DISK = 0.0
ROWS = np.arange(17)


def guard():
    global LAST_DISK
    if (
        STOP
        or research_seconds() >= 1650
        or phase_seconds() >= 6500
        or psutil.Process().memory_info().rss >= 950000000
    ):
        raise RuntimeError("Safe stop: preserve complete current learner and active game")
    if time.monotonic() - LAST_DISK >= 10:
        size = sum(p.stat().st_size for root in (ROOT, RUN) for p in root.rglob("*") if p.is_file())
        if size >= 1800000000:
            raise RuntimeError("Disk safe stop; reserve complete active checkpoint")
        LAST_DISK = time.monotonic()


def fit(spec):
    folder = RUN / "study" / spec["id"]
    clock = Store(folder / "clock")
    entries = clock.load()
    if entries and entries[-1][1]["status"] == "complete":
        return
    parent = spec["parent"]
    cp = read(parent["checkpoint_path"])
    summary = read(Path(parent["path"]).parents[1] / "summary.json")
    prior = None
    if entries:
        last = entries[-1][1]
        assert last["status"] == "paused", "Unsealed interval; never rerun completed games"
        path = Path(last["checkpoint_path"])
        assert path.parent.resolve() == (folder / "checkpoints").resolve()
        prior = next(
            row
            for ref, row in Store(folder / "checkpoints").iter_records()
            if ref["data"] == path.name
        )
        assert (
            prior["run_id"] == spec["id"]
            and prior["parent_checkpoint_sha256"] == parent["checkpoint_sha256"]
        )
        cp = prior
    learner = CollectionLearner(parent["spec"], read("artifacts/phase723/plan.json"))
    learner.depth = spec["depth"]
    learner.restore(cp["learner"])
    restore_rng(cp)
    if not prior:
        assert sha(learner.raw()) == parent["model_sha256"]
    parent_cpu, parent_wall = summary["cumulative_cpu_seconds"], summary["cumulative_wall_seconds"]
    cpu_base, wall_base = (
        (last["incremental_cpu_seconds"], last["incremental_wall_seconds"]) if prior else (0.0, 0.0)
    )
    origin = read(ROOT / f"parent-addresses-{spec['block']}.json")
    hits = unpack(
        prior["address_hits"] if prior else origin["hits_uint32_zlib"], np.uint32, (17, 65536)
    )
    high = np.array(
        prior["pattern_rank_counts"] if prior else origin["pattern_rank_counts"], np.uint64
    )
    changed = (
        unpack(prior["numerically_changed"], np.uint8, (17, 65536))
        if prior
        else np.zeros((17, 65536), np.uint8)
    )
    game = Game.restore(prior["active"]) if prior and prior["active"] else None
    pending = prior["pending_updates"] if prior else []
    complete = prior["complete_games"] if prior else 3500
    seen = []
    for ref, row in Store(folder / "games").iter_records():
        seen.append(ref["index"])
        assert row["game"]["individual_id"] == spec["id"]
        assert row["game"]["seed"] == spec["game_seeds"][ref["index"] - 3500]
    assert seen == list(range(3500, complete)), "Committed games disagree with full state"
    last_rng = cp["last_game_rng"]
    assert not (prior and prior.get("stability_state", {}).get("stopped")), (
        "Stability stop requires manual review; never auto-resume"
    )
    clock.save(
        len(entries), 0, {"id": f"start-{len(entries)}", "status": "running", "parent": parent}
    )
    cpu, wall = time.process_time(), time.perf_counter()
    peak = prior.get("peak_rss_bytes", 0) if prior else 0
    weights = learner.online.weight.detach().numpy()
    parent_weights = np.frombuffer(unbinary(read(parent["path"])["weights"]), np.float32)

    def snapshot(index):
        gstate = list(np.random.get_state())
        gstate[1] = gstate[1].tolist()
        ref = Store(folder / "checkpoints").save(
            index,
            0,
            {
                "id": f"{spec['id']}-cp-{index}",
                "run_id": spec["id"],
                "learner": learner.snapshot(),
                "complete_games": complete,
                "active": game.snapshot() if game else None,
                "pending_updates": pending,
                "stability_state": monitor.snapshot(),
                "peak_rss_bytes": peak,
                "last_game_rng": last_rng,
                "torch_rng": torch.get_rng_state().tolist(),
                "python_rng": random.getstate(),
                "numpy_global_rng": gstate,
                "address_hits": pack(hits),
                "numerically_changed": pack(changed),
                "pattern_rank_counts": high.tolist(),
                "incremental_cpu_seconds": cpu_base + time.process_time() - cpu,
                "incremental_wall_seconds": wall_base + time.perf_counter() - wall,
                "cumulative_cpu_seconds": parent_cpu + cpu_base + time.process_time() - cpu,
                "cumulative_wall_seconds": parent_wall + wall_base + time.perf_counter() - wall,
                "parent_checkpoint_sha256": parent["checkpoint_sha256"],
                "architecture": "17x65536-FP32",
                "learning_method": "original-Phase723-D-alpha0.1/17",
                "collection_depth": spec["depth"],
                "learner_source_sha256": read(ROOT / "registration.json")["learner_source_sha256"],
            },
        )
        return (folder / "checkpoints" / ref["data"]).as_posix()

    from scripts.phase731_stability import Monitor

    monitor = Monitor(folder, read(ROOT / "registration.json")["stability"], prior)
    try:
        for offset, seed in enumerate(spec["game_seeds"]):
            slot = 3500 + offset
            if slot < complete:
                continue
            guard()
            if game is None:
                game = Game(seed, 12000)
            assert game.seed == seed
            gcpu, gwall = time.process_time(), time.perf_counter()
            while not game.done:
                if learner.steps % 64 == 0:
                    guard()
                    peak = max(peak, psutil.Process().memory_info().rss)
                ch = candidates(game.board)
                behavior_start = time.perf_counter_ns()
                action = learner.act(ch)
                behavior_ns = time.perf_counter_ns() - behavior_start
                after, _ = game.apply(action, ch)
                ids = indices(after[None])[0]
                before = weights[ROWS, ids].copy()
                row = learner.observe(after, game.board)
                assert row is not None
                row["behavior_ns"] = behavior_ns
                pending.append(row)
                hits[ROWS, ids] += 1
                changed[ROWS, ids] |= (before != weights[ROWS, ids]).astype(np.uint8)
                ranks = np.minimum(after[PATTERNS].max(axis=1), 17)
                high[ROWS, ranks] += 1
                monitor.observe(row, weights)
            Store(folder / "games").save(
                slot,
                0,
                {
                    "id": f"{spec['id']}-{slot}",
                    "game": game.record(spec["id"], slot),
                    "updates": pending,
                    "cumulative_steps": learner.steps,
                    "cumulative_updates": learner.updates,
                    "cpu_seconds": time.process_time() - gcpu,
                    "wall_seconds": time.perf_counter() - gwall,
                },
            )
            complete = slot + 1
            last_rng = game.rng.bit_generator.state
            game = None
            pending = []
            if complete % 100 == 0:
                monitor.block(complete, weights)
                delta = np.frombuffer(learner.raw(), np.float32).astype(float) - parent_weights
                assert np.isfinite(delta).all()
                Store(folder / "diagnostics").save(
                    complete,
                    0,
                    {
                        "id": f"diag-{complete}",
                        "games": complete,
                        "cumulative_steps": learner.steps,
                        "cumulative_updates": learner.updates,
                        "visited_distinct_addresses": int(np.count_nonzero(hits)),
                        "visited_parameter_fraction": float(np.mean(hits > 0)),
                        "numerically_changed_addresses_since3500": int(np.count_nonzero(changed)),
                        "numerically_changed_fraction_since3500": float(np.mean(changed > 0)),
                        "weight_change_l2_since3500": float(np.linalg.norm(delta)),
                        "nonfinite": 0,
                        "pattern_rank_counts": high.tolist(),
                        "incremental_cpu_seconds": cpu_base + time.process_time() - cpu,
                        "cumulative_cpu_seconds": parent_cpu + cpu_base + time.process_time() - cpu,
                        "incremental_wall_seconds": wall_base + time.perf_counter() - wall,
                        "peak_rss_bytes": peak,
                    },
                )
                print(spec["id"], complete, learner.steps, learner.updates, flush=True)
            if complete in (4000, 5000):
                raw = learner.raw()
                Store(folder / "models").save(
                    complete,
                    0,
                    {
                        "id": f"{spec['id']}-{complete}",
                        "weights": binary(raw),
                        "sha256": sha(raw),
                        "games": complete,
                        "run_id": spec["id"],
                        "parent": parent,
                        "learning_method": "Phase723-D unchanged",
                    },
                )
                snapshot(complete)
        result = {
            "id": spec["id"],
            "additional_games": 1500,
            "cumulative_games": 5000,
            "additional_steps": learner.steps - origin["steps"],
            "cumulative_steps": learner.steps,
            "additional_updates": learner.updates - origin["steps"],
            "cumulative_updates": learner.updates,
            "incremental_cpu_seconds": cpu_base + time.process_time() - cpu,
            "incremental_wall_seconds": wall_base + time.perf_counter() - wall,
            "cumulative_cpu_seconds": parent_cpu + cpu_base + time.process_time() - cpu,
            "cumulative_wall_seconds": parent_wall + wall_base + time.perf_counter() - wall,
            "peak_rss_bytes": peak,
            "final_model_sha256": sha(learner.raw()),
            "parent": parent,
        }
        write_json(folder / "summary.json", result)
        clock.save(len(clock.load()), 0, {"id": "complete", "status": "complete", **result})
    except BaseException:
        path = snapshot(10000 + len(list((folder / "checkpoints").glob("*.data"))))
        clock.save(
            len(clock.load()),
            0,
            {
                "id": "paused",
                "status": "paused",
                "checkpoint_path": path,
                "incremental_cpu_seconds": cpu_base + time.process_time() - cpu,
                "incremental_wall_seconds": wall_base + time.perf_counter() - wall,
            },
        )
        raise


def train():
    assert read(ROOT / "budget-gate.json")["passed"] and read(ROOT / "tests.json")["tests"] == 666
    with exclusive_run(RUN / "training.lock"):
        for spec in read(ROOT / "registration.json")["specs"]:
            fit(spec)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    def stop(*_):
        global STOP
        STOP = True

    signal.signal(signal.SIGINT, stop)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, stop)
    train()
