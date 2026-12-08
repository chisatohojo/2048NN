"""Fork all three complete D states; unchanged Phase723 online TD, training only."""
# ruff: noqa: E501 -- fixed protocol fields.

import random
import signal
import sys
import time
import zlib
from bisect import bisect_left
from pathlib import Path

import numpy as np
import psutil
import torch

from learning_2048.afterstate.game import Game, binary, unbinary
from learning_2048_phase6.kernel import candidates
from learning_2048_phase14.mechanics import PATTERNS
from scripts.analyze_phase713 import verified_replay
from scripts.phase70_support import write_json
from scripts.phase71_trial import exclusive_run
from scripts.phase613r_store import Store, sha
from scripts.phase716_config import nested_seeds
from scripts.phase717_config import prior_generated_seeds
from scripts.phase720_config import read
from scripts.phase723_learning import Learner, indices
from scripts.phase726_guard import BASE, ROOT, RUN, phase_seconds, research_seconds

STOP = False
LAST_DISK = 0.0
START = 2**127 + 726000000000
ROWS = np.arange(17)


def pack(a):
    return binary(zlib.compress(a.tobytes(), 1))


def unpack(s, dtype, shape):
    return np.frombuffer(zlib.decompress(unbinary(s)), dtype).reshape(shape).copy()


def tuples(a):
    return tuple(map(tuples, a)) if isinstance(a, list) else a


def restore_rng(cp):
    torch.set_rng_state(torch.tensor(cp["torch_rng"], dtype=torch.uint8))
    random.setstate(tuples(cp["python_rng"]))
    r = cp["numpy_global_rng"]
    np.random.set_state((r[0], np.array(r[1], dtype=np.uint32), *r[2:]))


def parents():
    h = read("artifacts/phase724/phase725-handoff.json")
    expected = h["source_learner_sha256"]
    assert sha(Path("scripts/phase723_learning.py").read_bytes()) == expected
    p = [m for m in h["models"] if m["id"][0] == "D"]
    assert len(p) == 3 and [m["spec"]["block"] for m in p] == [0, 1, 2]
    for m in p:
        assert sha(Path(m["path"]).read_bytes()) == m["container_sha256"]
        assert sha(Path(m["checkpoint_path"]).read_bytes()) == m["checkpoint_sha256"]
        cp = read(m["checkpoint_path"])
        assert cp["complete_games"] == 500 and cp["active"] is None
        assert cp["learner"]["spec"] == m["spec"] and m["spec"]["table"] and not m["spec"]["replay"]
        assert all(
            k in cp
            for k in (
                "torch_rng",
                "python_rng",
                "numpy_global_rng",
                "last_game_rng",
                "cpu_seconds",
                "learner",
            )
        )
        learner = Learner(m["spec"], read("artifacts/phase723/plan.json"))
        learner.restore(cp["learner"])
        assert sha(learner.raw()) == m["model_sha256"]
        summary = read(Path(m["path"]).parents[1] / "summary.json")
        assert learner.steps == learner.updates == summary["steps"]
        assert learner.optimizer is None and learner.target is None and learner.replay is None
        assert learner.exploration.bit_generator.state == cp["learner"]["exploration_rng"]
    return p, expected


def register():
    p, expected = parents()
    history = set(prior_generated_seeds(read("configs/phase716-plan.json")))
    files = set(Path("configs").glob("*.json"))
    for pattern in ("*seed*.json", "*plan*.json", "*handoff*.json", "registration.json"):
        files.update(q for q in Path("artifacts").rglob(pattern) if "phase726" not in q.parts)
    for q in files:
        history.update(nested_seeds(read(q)))
    for n in (717, 718, 719, 720):
        c = read(f"configs/phase{n}-plan.json")
        history.update(range(c["technical_seed_base"], c["technical_seed_base"] + 100000))
        for r in c.get("lineages", []):
            history.update(range(r["seed_base"], r["seed_base"] + 10000))
    specs = [
        {
            "id": f"phase726-nt-online-{b}",
            "block": b,
            "parent": m,
            "game_seeds": list(range(START + b * 1000000 + 100, START + b * 1000000 + 2600)),
        }
        for b, m in enumerate(p)
    ]
    evaluation = list(range(START + 200000000, START + 200000200))
    new = {s for r in specs for s in r["game_seeds"]} | set(evaluation) | {START + 300000000}
    assert len(new) == 7701 and not new.intersection(history)
    ordered = sorted(new)
    for row in read("artifacts/phase70/legacy-seed-ledger.json")["entries"]:
        for lo, hi in row["exact_recorded_intervals_inclusive"]:
            pos = bisect_left(ordered, lo)
            assert pos == len(ordered) or ordered[pos] > hi
    controls = read("artifacts/phase720/phase721-handoff.json")["fixed_first_generation_models"]
    assert len(controls) == 5
    for m in controls:
        assert sha(Path(m["path"]).read_bytes()) == m["sha256"]
    write_json(
        ROOT / "registration.json",
        {
            "baseline": BASE,
            "specs": specs,
            "learner_source_sha256": expected,
            "additional_training_games": 7500,
            "evaluation_games_executed": 0,
            "start_games": 500,
            "finish_games": 3000,
            "milestones": [1000, 2000, 3000],
            "learning_settings_changed": False,
            "exploration_rng": "Restore exact parent Generator state; never reseed at branch or game boundary",
            "checkpoint_policy": "Immutable milestones and safe-stop full state; durable games; unsealed crash refuses replay",
            "safe_stop": {"research_seconds": 1650, "phase_seconds": 6500, "rss_bytes": 950000000},
            "evaluation_seeds": evaluation,
            "bootstrap_seed": START + 300000000,
            "bootstrap_draws": 20000,
            "phase727": {
                "milestones": [500, 1000, 2000, 3000],
                "models": 12,
                "fixed_controls": controls,
                "conditions": 17,
                "games_per_condition": 200,
                "games": 3400,
                "depth": 2,
                "epsilon": 0,
                "weight_updates": False,
                "step_cap": 12000,
                "primary": "Paired mean merge-score difference3000-500 across same3 lineages",
                "secondary": [
                    "1000-500",
                    "2000-500",
                    "arrivals2048/4096/8192",
                    "inference mean/P95",
                ],
                "uncertainty": "20000 shared-seed percentile95%, paired across all17; separate3-lineage t df2 95%",
                "multiplicity": "One primary contrast; secondary descriptive unadjusted95%; fixed-five controls reference only, unequal training budgets",
            },
            "seed_audit": {
                "overlap": 0,
                "historical_values": len(history),
                "historical_files": len(files),
                "unique_new_training_seeds": 7500,
                "reserved_evaluation_seeds": 200,
                "technical_games": 0,
            },
        },
    )
    # Recover cumulative address visits from immutable tapes, without policy inference or TD updates.
    for m in p:
        hits = np.zeros((17, 65536), np.uint32)
        high = np.zeros((17, 18), np.uint64)
        steps = games = 0
        for ref, row in Store(Path(m["path"]).parents[1] / "games").iter_records():
            g = row["game"]
            _, after, *_ = verified_replay(
                g, {"step_cap": 12000}, m["id"], ref["index"], m["spec"]["game_seeds"][ref["index"]]
            )
            ids = indices(after)
            np.add.at(hits, (ROWS[None, :], ids), 1)
            ranks = after[:, PATTERNS].max(axis=2)
            for i in range(17):
                high[i] += np.bincount(np.minimum(ranks[:, i], 17), minlength=18).astype(np.uint64)
            steps += g["step_count"]
            games += 1
        assert games == 500 and steps == read(m["checkpoint_path"])["learner"]["steps"]
        write_json(
            ROOT / f"parent-addresses-{m['spec']['block']}.json",
            {
                "games": 500,
                "steps": steps,
                "hits_uint32_zlib": pack(hits),
                "pattern_rank_counts": high.tolist(),
                "source": "Verified immutable parent tapes; no policy calls or learning updates",
            },
        )
    write_json(
        ROOT / "handoff-audit.json",
        {
            "parents": 3,
            "full_checkpoint_restore": True,
            "raw_hash_match": True,
            "parent_replays_checked": 1500,
            "new_technical_games": 0,
            "new_training_games": 0,
            "learning_implementation_changed": False,
            "exploration_state_restored": True,
        },
    )


def gate():
    reg = read(ROOT / "registration.json")
    assert reg["additional_training_games"] == 7500
    old = read("artifacts/phase724/results.json")["training"]
    rows = [old[f"D-{b}"] for b in range(3)]
    base_wall = sum(r["wall_seconds"] for r in rows)
    base_cpu = sum(r["cpu_seconds"] for r in rows)
    growth = 4
    moves = sum(r["steps"] for r in rows) * 5 * growth
    training = base_wall * 5 * growth
    reserve = {
        "address_instrumentation": 120,
        "checkpoint": 45,
        "replay_statistics": 120,
        "safe_stop": 180,
    }
    research = research_seconds() + training + sum(reserve.values())
    post = (
        max(
            read(ROOT / "protection-before-resources.json")["seconds"],
            read("artifacts/phase725/protection-after-resources.json")["seconds"],
            read("artifacts/phase724/protection-after-resources.json")["seconds"],
        )
        * 1.2
    )
    whole = phase_seconds() + training + sum(reserve.values()) + post + 600
    # 210 bytes/update journal; full nine snapshots, models, tapes and caches included.
    storage = int(moves * 210 + 9 * 16000000 + 9 * 6100000 + 100000000)
    rss = 750000000
    checks = {
        "research": research <= 1750,
        "phase": whole <= 6900,
        "rss": rss <= 1024**3,
        "artifacts": storage <= 2 * 1024**3,
    }
    ref = read("artifacts/phase725/results.json")["cells"]["D"]
    legacy = read("artifacts/phase721/results.json")["conditions"]
    legacy_seconds = sum(
        r["mean_inference_ms"] * r["mean_moves"] * 200 / 1000
        for k, r in legacy.items()
        if k.startswith("legacy")
    )
    write_json(
        ROOT / "budget-gate.json",
        {
            "passed": all(checks.values()),
            "checks": checks,
            "research_forecast_seconds": research,
            "phase_forecast_seconds": whole,
            "training_wall_seconds": training,
            "training_cpu_reference_seconds": base_cpu * 5 * growth,
            "forecast_operations": moves,
            "forecast_online_updates": moves,
            "trajectory_growth_factor": growth,
            "growth_evidence": {
                "parent_early100_moves": [r["blocks"][0]["mean_moves"] for r in rows],
                "parent_late100_moves": [r["blocks"][-1]["mean_moves"] for r in rows],
                "rule": "Fourfold average trajectory growth, not simple game-count scaling",
            },
            "reserves_seconds": reserve,
            "postflight_hash_seconds": post,
            "hash_reference_rule": "1.2 x maximum(current full preflight, Phase724/725 full postflight); all latest files included",
            "test_build_final_audit_seconds": 600,
            "artifact_forecast_bytes": storage,
            "rss_forecast_bytes": rss,
            "per_update_storage_reference_bytes": 210,
            "new_training_games": 7500,
            "formal_evaluation_games": 0,
            "phase727_reference": {
                "games": 3400,
                "D_games": 2400,
                "legacy_games": 1000,
                "D_seconds": ref["mean_inference_ms"]
                * max(
                    r["mean_moves"]
                    for name, r in read("artifacts/phase725/results.json")["conditions"].items()
                    if name.startswith("D-")
                )
                * 2
                * 2400
                / 1000,
                "D_reference_note": "Current2-step cost; twice maximum mean evaluated D trajectory; reference only",
                "fixed_controls_seconds": legacy_seconds,
                "evaluation_executed": False,
            },
            "registration_sha256": sha((ROOT / "registration.json").read_bytes()),
        },
    )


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
    learner = Learner(parent["spec"], read("artifacts/phase723/plan.json"))
    learner.restore(cp["learner"])
    restore_rng(cp)
    if not prior:
        assert sha(learner.raw()) == parent["model_sha256"]
    parent_cpu, parent_wall = summary["cpu_seconds"], summary["wall_seconds"]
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
    complete = prior["complete_games"] if prior else 500
    seen = []
    for ref, row in Store(folder / "games").iter_records():
        seen.append(ref["index"])
        assert row["game"]["individual_id"] == spec["id"]
        assert row["game"]["seed"] == spec["game_seeds"][ref["index"] - 500]
    assert seen == list(range(500, complete)), "Committed games disagree with full state"
    last_rng = cp["last_game_rng"]
    clock.save(
        len(entries), 0, {"id": f"start-{len(entries)}", "status": "running", "parent": parent}
    )
    cpu, wall = time.process_time(), time.perf_counter()
    peak = 0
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
                "learner_source_sha256": read(ROOT / "registration.json")["learner_source_sha256"],
            },
        )
        return (folder / "checkpoints" / ref["data"]).as_posix()

    try:
        for offset, seed in enumerate(spec["game_seeds"]):
            slot = 500 + offset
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
                action = learner.act(ch)
                after, _ = game.apply(action, ch)
                ids = indices(after[None])[0]
                before = weights[ROWS, ids].copy()
                row = learner.observe(after, game.board)
                assert row is not None
                pending.append(row)
                hits[ROWS, ids] += 1
                changed[ROWS, ids] |= (before != weights[ROWS, ids]).astype(np.uint8)
                ranks = np.minimum(after[PATTERNS].max(axis=1), 17)
                high[ROWS, ranks] += 1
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
                        "numerically_changed_addresses_since500": int(np.count_nonzero(changed)),
                        "numerically_changed_fraction_since500": float(np.mean(changed > 0)),
                        "weight_change_l2_since500": float(np.linalg.norm(delta)),
                        "nonfinite": 0,
                        "pattern_rank_counts": high.tolist(),
                        "incremental_cpu_seconds": cpu_base + time.process_time() - cpu,
                        "cumulative_cpu_seconds": parent_cpu + cpu_base + time.process_time() - cpu,
                        "incremental_wall_seconds": wall_base + time.perf_counter() - wall,
                        "peak_rss_bytes": peak,
                    },
                )
                print(spec["id"], complete, learner.steps, learner.updates, flush=True)
            if complete in (1000, 2000, 3000):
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
            "additional_games": 2500,
            "cumulative_games": 3000,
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
    parents()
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
    {"register": register, "gate": gate, "train": train}[sys.argv[1]]()
