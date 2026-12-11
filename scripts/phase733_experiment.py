"""Fixed-start curriculum with unchanged TD, sealed tapes and full continuation state."""

# ruff: noqa: E501
import copy
import random
import signal
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import torch
from numba import njit

from learning_2048.afterstate.game import Game, evaluate_game, unbinary
from learning_2048.afterstate.search import choose
from learning_2048.afterstate.value import ranks, tiles
from learning_2048_phase6.kernel import candidates
from learning_2048_phase14.kernel import spawn
from scripts.phase70_support import write_json
from scripts.phase71_trial import exclusive_run
from scripts.phase613r_store import Store, sha
from scripts.phase712_replay import replay_tape
from scripts.phase716_config import nested_seeds
from scripts.phase717_config import prior_generated_seeds
from scripts.phase720_config import read
from scripts.phase723_learning import Learner, indices, search
from scripts.phase726_run import pack, restore_rng, unpack
from scripts.phase728_run import CollectionLearner
from scripts.phase731_stability import Monitor
from scripts.phase733_guard import BASE, ROOT, RUN, phase_seconds, research_seconds

START = 2**127 + 733000000000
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


def high_game(seed, board):
    g = Game.__new__(Game)
    g.seed = int(seed)
    g.cap = 12000
    g.rng = np.random.default_rng(seed)
    g.board = np.array(board, np.int8).copy()
    g.start = tiles(g.board)
    g.milestones = []
    g.tape = bytearray()
    g.score = 0
    g.maximum = int(g.board.max())
    g.terminal = False
    assert candidates(g.board)[2].any()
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


def learner(parent):
    assert sha(Path(parent["checkpoint_path"]).read_bytes()) == parent["checkpoint_sha256"]
    assert sha(Path(parent["path"]).read_bytes()) == parent["container_sha256"]
    cp = read(parent["checkpoint_path"])
    agent = CollectionLearner(cp["learner"]["spec"], read("artifacts/phase723/plan.json"))
    agent.depth = 1
    agent.restore(cp["learner"])
    restore_rng(cp)
    assert sha(agent.raw()) == parent["model_sha256"] and agent.steps == agent.updates
    return agent, cp


def register():
    old = read("artifacts/phase732/phase733-design-clarification.json")
    assert (
        old["status"] == "DESIGN_ONLY_NO_IMPLEMENTATION"
        and CollectionLearner.observe is Learner.observe
    )
    history = set(prior_generated_seeds(read("configs/phase716-plan.json")))
    for base in ("configs", "artifacts"):
        for p in Path(base).rglob("*.json"):
            if "phase733" not in p.parts and any(
                k in p.name for k in ("plan", "seed", "registration", "handoff")
            ):
                history.update(nested_seeds(read(p)))
    # Reserve entire disjoint blocks, including potentially unconsumed episodes.
    blocks = {}
    for b in range(3):
        blocks[str(b)] = {
            "acquisition": START + b * 10000000,
            "normal": START + 100000000 + b * 1000000,
            "high_environment": START + 200000000 + b * 1000000,
            "start_draw": START + 300000000 + b,
            "pool_draw": START + 400000000 + b,
            "technical": START + 500000000 + b * 1000000,
        }
    evaluation = list(range(START + 600000000, START + 600000200))
    ranges = [
        (
            v[k],
            v[k]
            + (
                100
                if k == "acquisition"
                else 300001
                if k in ("normal", "high_environment")
                else 1000
                if k == "technical"
                else 1
            ),
        )
        for v in blocks.values()
        for k in v
    ]
    ranges.append((evaluation[0], evaluation[-1] + 1))
    assert all(not any(lo <= s < hi for s in history) for lo, hi in ranges)
    for row in read("artifacts/phase70/legacy-seed-ledger.json")["entries"]:
        assert all(
            hi <= a or lo > b
            for lo, hi in ranges
            for a, b in row["exact_recorded_intervals_inclusive"]
        )
    pp = parents()
    assert len(pp) == 3
    for p in pp:
        assert (
            sha(Path(p["path"]).read_bytes()) == p["container_sha256"]
            and sha(Path(p["checkpoint_path"]).read_bytes()) == p["checkpoint_sha256"]
        )
        _, cp = learner(p)
        assert cp["complete_games"] == 5000
    write_json(
        ROOT / "registration.json",
        {
            "baseline": BASE,
            "parents": pp,
            "blocks": blocks,
            "evaluation_seeds": evaluation,
            "bootstrap_seed": START + 700000000,
            "transitions_per_model": 300000,
            "model_count": 6,
            "acquisition_games_per_lineage": 100,
            "pool_maximum": 32,
            "pool_minimum": 16,
            "priority": "Phase732 fixed acquisition specification takes precedence over new200/min32 proposal",
            "curriculum_probability": 0.1,
            "definition": "Independent Bernoulli at each episode start; uniform pool with replacement; matched normal-start seed ordinals, not identical RNG consumption",
            "source_learner_sha256": sha(Path("scripts/phase723_learning.py").read_bytes()),
            "source_actor_sha256": sha(Path("scripts/phase728_run.py").read_bytes()),
            "stability": read("artifacts/phase731/registration.json")["stability"],
            "formal_technical_seed_overlap": 0,
            "reserved_ranges_half_open": ranges,
            "primary": "B-A paired mean raw merge score; success iff shared-seed95 lower>0 and all3 lineage differences>0; separate3-lineage t reference95",
            "evaluation": {
                "models": 9,
                "games": 1800,
                "games_per_model": 200,
                "depth": 2,
                "epsilon": 0,
                "step_cap": 12000,
                "normal_start_only": True,
                "updates": False,
            },
            "accounting": "Acquisition is common overhead counted once; A/B learning real transitions equal, CPU/episodes need not equal; initial2048 is not an arrival",
            "no_selection": True,
        },
    )


def technical():
    p = parents()[0]
    agent, cp = learner(p)
    seed = read(ROOT / "registration.json")["blocks"]["0"]["technical"]
    candidate = None
    w = np.frombuffer(unbinary(read(p["path"])["weights"]), np.float32).reshape(17, 65536)
    technical_games = 0
    normal = None
    for tech_slot in range(8):
        g = Game(seed + 100 + tech_slot, 12000)
        if normal is None:
            normal = g
        initial = copy.deepcopy(g.rng.bit_generator.state)
        while not g.done:
            ch = candidates(g.board)
            g.apply(choose(search(ch, w, True, 2)[0], ch[2]), ch)
            if candidate is None and g.board.max() >= 11 and candidates(g.board)[2].any():
                candidate = g.board.copy()
        row = {
            "game": g.record("technical-acquisition", tech_slot),
            "initial_environment_rng": initial,
        }
        verify_tape(row)
        Store(RUN / "technical").save(tech_slot, 0, {"id": f"technical-{tech_slot}", **row})
        technical_games += 1
        if candidate is not None:
            break
    assert candidate is not None, "Technical high state unavailable in fixed eight-game cap: HOLD"
    a = high_game(seed + 1, candidate)
    assert a.score == 0 and not a.tape and np.array_equal(a.board, candidate)
    start_state = a.snapshot()
    initial = copy.deepcopy(a.rng.bit_generator.state)
    snap = agent.snapshot()

    def advance(game, model, n):
        rows = []
        for _ in range(n):
            if game.done:
                break
            ch = candidates(game.board)
            act = model.act(ch)
            af, _ = game.apply(act, ch)
            rows.append(model.observe(af, game.board))
        return rows

    first = advance(a, agent, 7)
    game_saved = a.snapshot()
    ls = agent.snapshot()
    following = advance(a, agent, 13)
    raw = agent.raw()
    end = a.snapshot()
    agent.restore(ls)
    b = restored(game_saved)
    again = advance(b, agent, len(following))
    assert following == again and agent.raw() == raw and b.snapshot() == end
    total = len(first) + len(following)
    verify_tape({"game": tape_record(a, "technical-high", 1), "initial_environment_rng": initial})
    assert (
        len(a.tape) == total
        and end["score"] == a.score
        and start_state["maximum"] == int(candidate.max())
    )
    agent.restore(snap)
    standard, _ = learner(p)
    old, _ = learner(p)
    ch = candidates(ranks(normal.start))
    assert standard.act(ch) == old.act(ch)
    assert standard.snapshot()["exploration_rng"] == old.snapshot()["exploration_rng"]
    # A/B call precisely the same inherited observe, so target, terminal and duplicate semantics are identical.
    assert CollectionLearner.observe is Learner.observe
    draw = np.random.default_rng(seed + 10)
    pool = np.random.default_rng(seed + 11)
    state = copy.deepcopy(draw.bit_generator.state)
    decisions = draw.random(10000) < 0.1
    draw.bit_generator.state = state
    assert np.array_equal(decisions, draw.random(10000) < 0.1) and 0.08 < decisions.mean() < 0.12
    untouched = copy.deepcopy(draw.bit_generator.state)
    pool.integers(16, size=30)
    assert draw.bit_generator.state == untouched
    assert sha(Path(p["checkpoint_path"]).read_bytes()) == p["checkpoint_sha256"]
    write_json(
        ROOT / "technical-audit.json",
        {
            "passed": True,
            "technical_acquisition_games": technical_games,
            "technical_partial_episode_transitions": total,
            "new_formal_games": 0,
            "source_compatible": True,
            "same_TD_function": True,
            "resume_exact": True,
            "partial_replay": True,
            "no_prefix_reward_or_initial_update": True,
            "no_initial_spawn_in_high_start": True,
            "independent_start_draw_and_selection": True,
            "authentic_high_technical_state_obtained": bool(candidate.max() >= 11),
            "no_hyperparameter_changes": True,
        },
    )


def gate():
    training = read("artifacts/phase731/results.json")["training"].values()
    steps = sum(r["additional_steps"] for r in training)
    wall = sum(r["incremental_wall_seconds"] for r in training) * 1800000 / steps * 2
    cpu = sum(r["incremental_cpu_seconds"] for r in training) * 1800000 / steps * 2
    evaluation = (
        read("artifacts/phase731/research-evaluation-resources.json")["seconds"] / 2400 * 1800 * 2
    )
    acquisition = evaluation / 1800 * 300
    reserves = {
        "monitoring": 120,
        "checkpoint_partial_save": 120,
        "replay_statistics": 240,
        "technical_reserve": 150,
        "safe_stop": 150,
    }
    research_train = research_seconds() + wall + acquisition + sum(reserves.values())
    full = research_train + evaluation
    post = 1.2 * read(ROOT / "protection-before-resources.json")["seconds"]
    phase_train = phase_seconds() + wall + acquisition + sum(reserves.values()) + post + 600
    disk = int(sum(r["bytes"] for r in training) * 1800000 / steps * 2 + 250000000)
    mode = (
        "I"
        if full <= 1750 and phase_train + evaluation <= 6900
        else "II"
        if research_train <= 1750 and phase_train <= 6900
        else "HOLD"
    )
    if disk > 2 * 1024**3:
        mode = "HOLD"
    write_json(
        ROOT / "budget-gate.json",
        {
            "mode": mode,
            "passed": mode != "HOLD",
            "training_cpu_forecast_seconds": cpu,
            "training_wall_forecast_seconds": wall,
            "acquisition_seconds": acquisition,
            "evaluation1800_seconds": evaluation,
            "reserves_seconds": reserves,
            "research_training_seconds": research_train,
            "research_full_seconds": full,
            "phase_training_seconds": phase_train,
            "phase_full_seconds": phase_train + evaluation,
            "postflight_hash_seconds": post,
            "test_build_audit_seconds": 600,
            "artifact_forecast_bytes": disk,
            "rss_forecast_bytes": 800000000,
            "fixed_before_formal_acquisition": True,
        },
    )


def acquire():
    reg = read(ROOT / "registration.json")
    assert read(ROOT / "budget-gate.json")["passed"]
    with exclusive_run(RUN / "acquisition.lock"):
        for b, p in enumerate(reg["parents"]):
            folder = RUN / "acquisition" / f"lineage-{b}"
            store = Store(folder / "games")
            clock = Store(folder / "clock")
            entries = clock.load()
            sealed = list(store.iter_records())
            if entries and entries[-1][1]["status"] == "complete":
                continue
            assert not entries or entries[-1][1]["status"] == "paused", (
                "Unsealed acquisition interval; inspect, never replay"
            )
            clock.save(len(entries), 0, {"status": "running", "id": "running"})
            cpu_base = entries[-1][1]["cpu_seconds"] if entries else 0
            wall_base = entries[-1][1]["seconds"] if entries else 0
            previous_active = entries[-1][1].get("active") if entries else None
            cpu = time.process_time()
            wall = time.perf_counter()
            g = None
            w = np.frombuffer(unbinary(read(p["path"])["weights"]), np.float32).reshape(17, 65536)
            pool = []
            seen = set()
            try:
                for slot in range(100):
                    if slot < len(sealed):
                        row = sealed[slot][1]
                    else:
                        guard()
                        if previous_active and previous_active["slot"] == slot:
                            g = restored(previous_active["game"])
                            initial = previous_active["initial_environment_rng"]
                        else:
                            g = Game(reg["blocks"][str(b)]["acquisition"] + slot, 12000)
                            initial = copy.deepcopy(g.rng.bit_generator.state)

                        def decide(_board, ch, _rng, w=w):
                            q, n, count = search(ch, w, True, 2)
                            return choose(q, ch[2]), n, count

                        result = evaluate_game(g, f"acquisition-{b}", slot, decide, guard)
                        row = {
                            "id": f"acquisition-{slot}",
                            **result,
                            "initial_environment_rng": initial,
                        }
                        store.save(slot, 0, row)
                    verify_tape(row)
                    pre, _, scores = replay_tape(
                        ranks(row["game"]["start"]["board"]),
                        np.frombuffer(unbinary(row["game"]["moves_b64"]), np.uint8),
                    )
                    eligible = np.flatnonzero(pre.max(axis=1) >= 11)
                    for i in eligible:
                        ch = candidates(pre[i])
                        if not ch[2].any():
                            continue
                        digest = sha(pre[i].tobytes())
                        if digest not in seen and len(pool) < 32:
                            seen.add(digest)
                            pool.append(
                                {
                                    "board": pre[i].tolist(),
                                    "board_encoding": "tile exponent int8, 0 is empty",
                                    "tile_board": tiles(pre[i]),
                                    "board_sha256": digest,
                                    "lineage": b,
                                    "source_model_sha256": p["model_sha256"],
                                    "seed": row["game"]["seed"],
                                    "source_slot": slot,
                                    "step": int(i),
                                    "maximum_tile": 1 << int(pre[i].max()),
                                    "legal_actions": np.flatnonzero(ch[2]).tolist(),
                                    "prefix_score": int(scores[i]),
                                    "replay_path": (
                                        folder / "games" / f"{slot:05d}-00000.data"
                                    ).as_posix(),
                                }
                            )
                        break
                write_json(
                    folder / "pool.json",
                    {
                        "lineage": b,
                        "models": p,
                        "pool": pool,
                        "sufficient": len(pool) >= 16,
                        "games": 100,
                        "cpu_seconds": cpu_base + time.process_time() - cpu,
                        "seconds": wall_base + time.perf_counter() - wall,
                    },
                )
                clock.save(
                    len(clock.load()),
                    0,
                    {
                        "status": "complete",
                        "id": "complete",
                        "cpu_seconds": cpu_base + time.process_time() - cpu,
                        "seconds": wall_base + time.perf_counter() - wall,
                    },
                )
            except BaseException:
                # No committed game is ever repeated; an unsealed active acquisition needs manual audit.
                clock.save(
                    len(clock.load()),
                    0,
                    {
                        "status": "paused",
                        "id": "paused",
                        "active": {
                            "slot": slot,
                            "game": g.snapshot(),
                            "initial_environment_rng": initial,
                        }
                        if g is not None and slot >= len(list(store.iter_records()))
                        else None,
                        "cpu_seconds": cpu_base + time.process_time() - cpu,
                        "seconds": wall_base + time.perf_counter() - wall,
                    },
                )
                raise
        pools = [read(RUN / "acquisition" / f"lineage-{b}" / "pool.json") for b in range(3)]
        write_json(
            ROOT / "pools.json",
            {
                "pools": pools,
                "all_sufficient": all(p["sufficient"] for p in pools),
                "acquisition_games": 300,
                "replays_verified": 300,
            },
        )


def fit(b, arm):
    reg = read(ROOT / "registration.json")
    parent = reg["parents"][b]
    folder = RUN / "study" / f"phase733-{arm}-{b}"
    clock = Store(folder / "clock")
    entries = clock.load()
    if entries and entries[-1][1]["status"] == "complete":
        return
    assert not entries or entries[-1][1]["status"] == "paused", (
        "Unsealed learner; inspect; never replay committed transitions"
    )
    agent, origin = learner(parent)
    prior = read(entries[-1][1]["checkpoint"]) if entries else None
    if prior:
        assert (
            prior["run_id"] == folder.name
            and prior["parent_checkpoint_sha256"] == parent["checkpoint_sha256"]
        )
        assert prior["pool_sha256"] == sha(
            (RUN / "acquisition" / f"lineage-{b}" / "pool.json").read_bytes()
        )
    if prior:
        agent.restore(prior["learner"])
        restore_rng(prior)
    cp = prior or origin
    w = agent.online.weight.detach().numpy()
    pool = read(RUN / "acquisition" / f"lineage-{b}" / "pool.json")["pool"]
    block = reg["blocks"][str(b)]
    start_rng = np.random.default_rng(block["start_draw"])
    select_rng = np.random.default_rng(block["pool_draw"])
    if prior:
        start_rng.bit_generator.state = prior["start_rng"]
        select_rng.bit_generator.state = prior["select_rng"]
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
            "pool_uses": [0] * len(pool),
        }
    )
    g = restored(prior["active"]) if prior and prior["active"] else None
    meta = prior["active_meta"] if prior else None
    pending = prior["pending"] if prior else []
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
            "stats": copy.deepcopy(stats),
            "address_hits": pack(hits),
            "changed": pack(changed),
            "stability_state": copy.deepcopy(monitor.snapshot()),
            "start_rng": start_rng.bit_generator.state,
            "select_rng": select_rng.bit_generator.state,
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
            "pool_sha256": sha((RUN / "acquisition" / f"lineage-{b}" / "pool.json").read_bytes()),
            "architecture": "17x65536-FP32",
            "learning_method": "original-Phase723-onlineTD-alpha0.1/17",
            "peak_rss_bytes": peak,
        }
        ref = Store(folder / "checkpoints").save(index, 0, data)
        return (folder / "checkpoints" / ref["data"]).as_posix()

    try:
        while stats["transitions"] < 300000:
            if g is None:
                draw = float(start_rng.random()) if arm == "B" else None
                high = draw is not None and draw < 0.1
                role = "high" if high else "normal"
                pool_index = int(select_rng.integers(len(pool))) if high else None
                ordinal = stats[role + "_ordinal"]
                stats[role + "_ordinal"] += 1
                seed = block["high_environment" if high else "normal"] + ordinal
                g = high_game(seed, pool[pool_index]["board"]) if high else Game(seed, 12000)
                meta = {
                    "role": role,
                    "start_draw": draw,
                    "pool_index": pool_index,
                    "initial_environment_rng": copy.deepcopy(g.rng.bit_generator.state),
                    "initial_snapshot": g.snapshot(),
                }
                stats[role + "_episodes"] += 1
                if high:
                    stats["pool_uses"][pool_index] += 1
            if stats["transitions"] % 256 == 0:
                guard()
                peak = max(peak, psutil.Process().memory_info().rss)
            ch = candidates(g.board)
            t = time.perf_counter_ns()
            action = agent.act(ch)
            elapsed = time.perf_counter_ns() - t
            after, _ = g.apply(action, ch)
            last_rng = g.rng.bit_generator.state
            ids = indices(after[None])[0]
            before = w[ROWS, ids].copy()
            row = agent.observe(after, g.board)
            row["behavior_ns"] = elapsed
            pending.append(row)
            hits[ROWS, ids] += 1
            changed[ROWS, ids] |= (before != w[ROWS, ids]).astype(np.uint8)
            stats["transitions"] += 1
            stats[meta["role"] + "_transitions"] += 1
            monitor.observe(row, w)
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
                        **meta,
                    },
                )
                stats["episodes"] += 1
                if g.done:
                    stats["complete_" + meta["role"]] += 1
                    g = None
                    meta = None
                    pending = []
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
        assert (
            agent.steps - origin["learner"]["steps"]
            == agent.updates - origin["learner"]["updates"]
            == stats["transitions"]
            == 300000
        )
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
    assert read(ROOT / "pools.json")["all_sufficient"]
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
    {
        "register": register,
        "technical": technical,
        "gate": gate,
        "acquire": acquire,
        "train": train,
    }[sys.argv[1]]()
