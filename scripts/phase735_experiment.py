"""Matched normal starts with original max TD or delayed five-real-reward TD."""

# ruff: noqa: E501
import copy
import random
import signal
import time
from pathlib import Path

import numpy as np
import psutil
import torch
from numba import njit

from learning_2048.afterstate.game import Game, unbinary
from learning_2048.afterstate.value import ranks, tiles
from learning_2048_phase6.kernel import candidates
from learning_2048_phase14.kernel import spawn
from scripts.phase70_support import write_json
from scripts.phase71_trial import exclusive_run
from scripts.phase613r_store import Store, sha
from scripts.phase712_replay import replay_tape
from scripts.phase720_config import read
from scripts.phase723_learning import indices
from scripts.phase726_run import pack, restore_rng, unpack
from scripts.phase728_run import CollectionLearner
from scripts.phase731_stability import Monitor
from scripts.phase735_guard import ROOT, RUN, phase_seconds, research_seconds
from scripts.phase735_learning import FiveStepLearner

START = 2**127 + 735000000000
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
        raise RuntimeError("Safe stop; persist complete active state")
    if time.monotonic() - LAST_DISK >= 10 and (
        sum(p.stat().st_size for base in (ROOT, RUN) for p in base.rglob("*") if p.is_file())
        >= 1800000000
    ):
        raise RuntimeError("Storage safe stop")
    if time.monotonic() - LAST_DISK >= 10:
        LAST_DISK = time.monotonic()


def restored(s):
    g = Game.__new__(Game)
    g.seed = s["seed"]
    g.cap = s["cap"]
    g.rng = np.random.default_rng()
    g.rng.bit_generator.state = s["rng"]
    g.board = np.array(s["board"], np.int8)
    g.start = s["start"]
    g.milestones = copy.deepcopy(s["milestones"])
    g.tape = bytearray(unbinary(s["tape"]))
    g.score = s["score"]
    g.maximum = s["maximum"]
    g.terminal = s["terminal"]
    return g


def tape_record(g, name, index):
    if g.done:
        return g.record(name, index)
    s = g.snapshot()
    s["cap"] = len(g.tape)
    row = restored(s).record(name, index)
    row["end_reason"] = "transition_budget"
    return row


@njit(cache=True)
def draw_check(pre, after, draws):
    for i in range(len(after)):
        if not np.array_equal(spawn(after[i], draws[i, 0], draws[i, 1]), pre[i + 1]):
            return False
    return True


def verify_tape(row):
    g = row["game"]
    pre, after, scores = replay_tape(
        ranks(g["start"]["board"]), np.frombuffer(unbinary(g["moves_b64"]), np.uint8)
    )
    assert tiles(pre[-1]) == g["finish"]["board"] and int(scores[-1]) == g["score"]
    assert len(after) == g["step_count"] and (1 << int(pre.max())) == g["max_tile"]
    rng = np.random.default_rng()
    rng.bit_generator.state = row["initial_environment_rng"]
    assert (
        draw_check(pre, after, rng.random((len(after), 2)))
        and rng.bit_generator.state == g["spawn_rng_final"]
    )
    natural = not candidates(pre[-1])[2].any()
    assert natural == (g["end_reason"] == "natural_game_over")
    if g["end_reason"] == "transition_budget":
        assert not natural
    return after


def parents():
    return sorted(
        [
            m
            for m in read("artifacts/phase731/evaluation-plan.json")["models"]
            if m["training_games"] == 5000
        ],
        key=lambda m: m["lineage"],
    )


def learner(parent, arm="A"):
    assert sha(Path(parent["checkpoint_path"]).read_bytes()) == parent["checkpoint_sha256"]
    assert sha(Path(parent["path"]).read_bytes()) == parent["container_sha256"]
    cp = read(parent["checkpoint_path"])
    agent = (FiveStepLearner if arm == "B" else CollectionLearner)(
        cp["learner"]["spec"], read("artifacts/phase723/plan.json")
    )
    agent.depth = 1
    agent.restore(cp["learner"])
    restore_rng(cp)
    assert sha(agent.raw()) == parent["model_sha256"] and agent.steps == agent.updates
    return agent, cp


def fit(b, arm):
    reg = read(ROOT / "registration.json")
    parent = reg["parents"][b]
    folder = RUN / "study" / f"phase735-{arm}-{b}"
    clock = Store(folder / "clock")
    entries = clock.load()
    if entries and entries[-1][1]["status"] == "complete":
        return
    assert not entries or entries[-1][1]["status"] == "paused", (
        "Unsealed learner; inspect; never replay committed transitions"
    )
    agent, origin = learner(parent, arm)
    prior = read(entries[-1][1]["checkpoint"]) if entries else None
    if prior:
        assert (
            prior["run_id"] == folder.name
            and prior["parent_checkpoint_sha256"] == parent["checkpoint_sha256"]
        )
    if prior:
        agent.restore(prior["learner"])
        restore_rng(prior)
    cp = prior or origin
    w = agent.online.weight.detach().numpy()
    block = reg["blocks"][str(b)]
    hits = unpack(cp["address_hits"], np.uint32, (17, 65536))
    changed = (
        unpack(prior["changed"], np.uint8, (17, 65536))
        if prior
        else np.zeros((17, 65536), np.uint8)
    )
    stats = (
        prior["stats"]
        if prior
        else {
            "transitions": 0,
            "episodes": 0,
            "normal_ordinal": 0,
            "high_ordinal": 0,
            "normal_episodes": 0,
            "high_episodes": 0,
            "normal_transitions": 0,
            "high_transitions": 0,
            "complete_normal": 0,
            "complete_high": 0,
            "pool_uses": [],
        }
    )
    g = restored(prior["active"]) if prior and prior["active"] else None
    meta = prior["active_meta"] if prior else None
    pending = prior["pending"] if prior else []
    timings = prior["behavior_timings"] if prior else []
    updated_hits = (
        unpack(prior["updated_hits"], np.uint32, (17, 65536))
        if prior
        else np.zeros((17, 65536), np.uint32)
    )
    last_rng = prior.get("last_environment_rng") if prior else origin.get("last_game_rng")
    monitor = Monitor(folder, reg["stability"], cp)
    assert not monitor.state["stopped"], "Never auto-resume a stability stop"
    cpu_base = prior["incremental_cpu_seconds"] if prior else 0
    wall_base = prior["incremental_wall_seconds"] if prior else 0
    cpu = time.process_time()
    wall = time.perf_counter()
    peak = 0
    previous_summary = read(Path(parent["path"]).parents[1] / "summary.json")
    parent_cpu = max(origin["cumulative_cpu_seconds"], previous_summary["cumulative_cpu_seconds"])
    parent_wall = max(
        origin["cumulative_wall_seconds"], previous_summary["cumulative_wall_seconds"]
    )
    clock.save(len(entries), 0, {"id": "running", "status": "running"})

    def checkpoint(index):
        state = list(np.random.get_state())
        state[1] = state[1].tolist()
        data = {
            "id": f"cp-{index}",
            "run_id": folder.name,
            "parent_checkpoint_sha256": parent["checkpoint_sha256"],
            "learner": agent.snapshot(),
            "active": g.snapshot() if g else None,
            "active_meta": meta,
            "last_environment_rng": last_rng,
            "pending": pending,
            "behavior_timings": timings,
            "updated_hits": pack(updated_hits),
            "stats": copy.deepcopy(stats),
            "address_hits": pack(hits),
            "changed": pack(changed),
            "stability_state": copy.deepcopy(monitor.snapshot()),
            "torch_rng": torch.get_rng_state().tolist(),
            "python_rng": random.getstate(),
            "numpy_global_rng": state,
            "incremental_cpu_seconds": cpu_base + time.process_time() - cpu,
            "incremental_wall_seconds": wall_base + time.perf_counter() - wall,
            "cumulative_cpu_seconds": parent_cpu + cpu_base + time.process_time() - cpu,
            "cumulative_updates": agent.updates,
            "cumulative_wall_seconds": parent_wall + wall_base + time.perf_counter() - wall,
            "parent_normal_games": 5000,
            "complete_new_normal_episodes": stats["complete_normal"],
            "complete_new_high_episodes": stats["complete_high"],
            "TD_definition": reg["TD"][arm],
            "method": arm,
            "unmatured_experiences": len(getattr(agent, "delayed_queue", [])),
            "architecture": "17x65536-FP32",
            "learning_method": reg["TD"][arm],
            "peak_rss_bytes": peak,
        }
        ref = Store(folder / "checkpoints").save(index, 0, data)
        return (folder / "checkpoints" / ref["data"]).as_posix()

    try:
        while stats["transitions"] < 300000:
            if g is None:
                ordinal = stats["normal_ordinal"]
                stats["normal_ordinal"] += 1
                seed = block["normal"] + ordinal
                g = Game(seed, 12000)
                meta = {
                    "role": "normal",
                    "start_draw": None,
                    "pool_index": None,
                    "initial_environment_rng": copy.deepcopy(g.rng.bit_generator.state),
                    "initial_snapshot": copy.deepcopy(g.snapshot()),
                }
                stats["normal_episodes"] += 1
            if stats["transitions"] % 256 == 0:
                guard()
                peak = max(peak, psutil.Process().memory_info().rss)
            ch = candidates(g.board)
            t = time.perf_counter_ns()
            action = agent.act(ch)
            elapsed = time.perf_counter_ns() - t
            reward = float(ch[1][action]) / 1024
            after, _ = g.apply(action, ch)
            natural = not candidates(g.board)[2].any()
            last_rng = g.rng.bit_generator.state
            ids = indices(after[None])[0]
            hits[ROWS, ids] += 1
            stats["transitions"] += 1
            stats["normal_transitions"] += 1
            timings.append(elapsed)
            if arm == "B":
                updates = agent.observe_real(after, reward, natural)
            else:
                before = w[ROWS, ids].copy()
                row = agent.observe(after, g.board)
                row.update(
                    experience_step=agent.steps,
                    addresses=ids.tolist(),
                    numerical_changes=(before != w[ROWS, ids]).tolist(),
                    real_reward_sum=None,
                    bootstrap=None,
                    future_real_rewards=None,
                )
                updates = [row]
            for row in updates:
                row["behavior_ns"] = elapsed
                update_ids = np.array(row["addresses"])
                updated_hits[ROWS, update_ids] += 1
                changed[ROWS, update_ids] |= np.array(row["numerical_changes"], np.uint8)
            pending.extend(updates)
            for row in updates:
                monitor.observe(row, w)
            if g.done and not natural:
                raise RuntimeError(
                    "Training operation cap is not a natural terminal: preserve queue; HOLD"
                )
            if stats["transitions"] % 50000 == 0:
                monitor.block(agent.updates, w)
            if g.done or stats["transitions"] == 300000:
                record = tape_record(g, folder.name, stats["episodes"])
                Store(folder / "games").save(
                    stats["episodes"],
                    0,
                    {
                        "id": f"episode-{stats['episodes']}",
                        "game": record,
                        "updates": pending,
                        "behavior_timings": timings,
                        **meta,
                    },
                )
                stats["episodes"] += 1
                if g.done:
                    stats["complete_" + meta["role"]] += 1
                    g = None
                    meta = None
                    pending = []
                    timings = []
                # A final partial stays active in full checkpoint, never gets fake terminal update.
                if stats["transitions"] == 300000:
                    break
                if stats["episodes"] % 100 == 0:
                    if (
                        not np.isfinite(w).all()
                        or float(np.abs(w).max()) > reg["stability"]["stop_weight_max_abs"]
                    ):
                        monitor.alert(
                            "stop",
                            "weight_magnitude",
                            {"completed_episode_count": stats["episodes"]},
                        )
                    checkpoint(stats["transitions"])
        assert agent.steps - origin["learner"]["steps"] == stats["transitions"] == 300000
        unmatched = len(getattr(agent, "delayed_queue", []))
        assert agent.updates - origin["learner"]["updates"] + unmatched == 300000
        assert unmatched <= 5
        path = checkpoint(300000)
        Store(folder / "models").save(
            300000,
            0,
            {
                "id": folder.name,
                "weights": __import__("learning_2048.afterstate.game", fromlist=["binary"]).binary(
                    agent.raw()
                ),
                "sha256": sha(agent.raw()),
            },
        )
        # Canonical frozen raw model separately, so continuation state is never mistaken for inference weights.
        from learning_2048.afterstate.game import binary

        write_json(
            folder / "frozen.json",
            {
                "id": folder.name,
                "weights": binary(agent.raw()),
                "model_sha256": sha(agent.raw()),
                "checkpoint_path": path,
            },
        )
        summary = {
            "id": folder.name,
            "arm": arm,
            "lineage": b,
            **stats,
            "completed_TD_updates": agent.updates - origin["learner"]["updates"],
            "unmatured_experiences": unmatched,
            "incremental_cpu_seconds": cpu_base + time.process_time() - cpu,
            "incremental_wall_seconds": wall_base + time.perf_counter() - wall,
            "peak_rss_bytes": peak,
            "checkpoint_path": path,
            "model_path": (folder / "frozen.json").as_posix(),
            "model_sha256": sha(agent.raw()),
            "warning_count": monitor.state["warnings"],
        }
        write_json(folder / "summary.json", summary)
        clock.save(len(clock.load()), 0, {"id": "complete", "status": "complete", **summary})
    except BaseException:
        path = checkpoint(1000000 + len(list((folder / "checkpoints").glob("*.data"))))
        clock.save(len(clock.load()), 0, {"id": "paused", "status": "paused", "checkpoint": path})
        raise


def train():
    assert read(ROOT / "budget-gate.json")["passed"]
    assert read(ROOT / "technical-audit.json")["passed"]
    sources = read(ROOT / "formal-source.json")
    assert all(sha(Path("scripts", n).read_bytes()) == h for n, h in sources.items())
    with exclusive_run(RUN / "training.lock"):
        for b in range(3):
            for arm in ("A", "B"):
                fit(b, arm)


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
