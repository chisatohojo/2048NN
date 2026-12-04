"""Fixed saved-board profiling, with the baseline sealed before candidate code."""

import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import torch

from learning_2048.afterstate import local_value
from learning_2048.afterstate.game import binary, unbinary
from learning_2048.afterstate.training import input_features, target_values
from learning_2048.afterstate.value import feature_batch, ranks
from learning_2048_phase6.kernel import candidates
from scripts.phase70_support import write_json
from scripts.phase613r_store import Store, sha
from scripts.phase716_learning import LocalLearner, local_search
from scripts.phase716_technical import samples
from scripts.phase718_study import lineage, registered
from scripts.phase719_guard import ROOT, RUN


def configure():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def fixture():
    path = ROOT / "profile-inputs.json"
    if path.exists():
        return json.loads(path.read_bytes())
    plan, source = registered()
    spec = lineage("phase718-technical-local", plan["technical_seed_base"], 24)
    games, _, state = samples(Path("runs/phase718/technical/old"), plan, spec, source)
    boards = [ranks(g[k]["board"]).tolist() for g in games for k in ("start", "finish")]
    selected = {"low": [], "high": [], "crowded": []}
    with gzip.open("artifacts/phase712/positions.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            board = row["pre_board_ranks"]
            tests = (max(board) <= 7, max(board) >= 11, board.count(0) <= 1)
            for key, include in zip(selected, tests, strict=True):
                if include and len(selected[key]) < 8:
                    selected[key].append(board)
            if all(len(v) == 8 for v in selected.values()):
                break
    assert all(len(v) == 8 for v in selected.values()), "Missing saved-board strata"
    boards.extend(board for group in selected.values() for board in group)
    data = np.resize(np.array(boards, np.int8), (128, 16))
    result = {
        "boards": data.tolist(),
        "boards_sha256": sha(data.tobytes()),
        "strata": selected,
        "old_games": len(games),
        "state": state,
        "initial": binary(local_value.initialize(spec["initialization_seed"])),
        "phase718_source": source,
    }
    write_json(path, result)
    return result


def benchmark(call, repeats):
    call()
    values = []
    for _ in range(repeats):
        started = time.perf_counter_ns()
        call()
        values.append(time.perf_counter_ns() - started)
    return {
        "median_ns": float(np.median(values)),
        "p75_ns": float(np.percentile(values, 75)),
        "p95_ns": float(np.percentile(values, 95)),
        "total_ns": sum(values),
        "repeats": repeats,
    }


def profile(mode):
    config = json.loads(Path("configs/phase719-plan.json").read_bytes())
    plan, _ = registered()
    spec = lineage("phase719-profile", config["technical_seed_base"], 24)
    saved = fixture()
    boards = np.array(saved["boards"], np.int8)
    raw = unbinary(saved["state"]["online"])
    arrays = local_value.unpack(raw)
    learner_type, predict, search = LocalLearner, local_value.predict, local_search
    first_layer = local_value.first_layer
    if mode == "optimized":
        from learning_2048.afterstate.local_fast import first_layer, predict, search
        from scripts.phase719_learning import FastLocalLearner

        learner_type = FastLocalLearner
    else:
        assert mode == "baseline"
        assert not Path("src/learning_2048/afterstate/local_fast.py").exists()
    learner = learner_type(spec, plan)
    learner.restore(saved["state"])
    active = input_features(boards)
    local_ids = (active - learner.online.cells)[:, learner.online.patterns]
    local_ids = local_ids + learner.online.offsets
    local = learner.online.local_features(active).detach().numpy()
    flat = local.reshape(128, 272)
    second = np.tanh(flat @ arrays[2] + arrays[3])
    choices = [candidates(b) for b in boards[:16]]
    # Force all JIT signatures, optimizer allocations and game kernels outside timing.
    for n in (1, 128):
        predict(boards[:n], arrays)
    for depth in (1, 2):
        search(choices[0], arrays, depth)
    target_values(learner.target, boards)
    row = learner.replay.data[0]
    learner.observe(*row)
    started = time.perf_counter()
    rounds = []
    for round_id in range(config["profile_rounds"]):
        repeats = config["profile_repeats"]
        calls = {
            "encoding_128": lambda: feature_batch(boards),
            "pattern_ids_128": lambda: (active - learner.online.cells)[:, learner.online.patterns]
            + learner.online.offsets,
            "local_torch_128": lambda: learner.online.local_features(active),
            "local_numpy_128": lambda: first_layer(boards, *arrays[:2]),
            "concatenation_128": lambda: local.reshape(128, 272),
            "global_128": lambda: (np.tanh(flat @ arrays[2] + arrays[3]) @ arrays[4]) + arrays[5],
            "global_last_128": lambda: second @ arrays[4] + arrays[5],
            "copy_128": lambda: boards.copy(),
            "allocate_128": lambda: np.empty((128, 17, 16), np.float32),
            "gather_128": lambda: learner.online.layers[0][local_ids],
            "value_1": lambda: predict(boards[:1], arrays),
            "value_128": lambda: predict(boards, arrays),
            "neural1_16": lambda: [search(c, arrays, 1) for c in choices],
            "neural2_16": lambda: [search(c, arrays, 2) for c in choices],
            "td_target_128": lambda: target_values(learner.target, boards),
        }
        costs = {key: benchmark(call, repeats) for key, call in calls.items()}

        def update():
            # An actual complete TD update with the frozen batch size/counters.
            learner.steps += (-learner.steps - 1) % plan["update_every"]
            return learner.observe(*row)

        costs["td_update_128"] = benchmark(update, repeats)
        costs["checkpoint"] = benchmark(
            lambda round_id=round_id: save_checkpoint(learner, mode, round_id), 3
        )
        rounds.append(costs)
    result = {
        "mode": mode,
        "input_sha256": saved["boards_sha256"],
        "rounds": rounds,
        "seconds": time.perf_counter() - started,
        "rss_bytes": psutil.Process().memory_info().rss,
        "local_concat_shares_memory": bool(np.shares_memory(local, flat)),
        "old_torch_indices_equal": bool(
            torch.equal(
                local_ids,
                (active - learner.online.cells)[:, learner.online.patterns]
                + learner.online.offsets,
            )
        ),
        "interpretation": "component times overlap; use full-workload ratios for projection",
    }
    write_json(ROOT / f"profile-{mode}.json", result)
    print(f"{mode}: {result['seconds']:.3f}s measured; RSS={result['rss_bytes']}", flush=True)


def save_checkpoint(learner, mode, round_id):
    root = RUN / "profile-checkpoints" / mode / str(round_id)
    index = len(list(root.glob("*.commit")))
    Store(root).save(index, 0, {"id": f"profile-{index}", "learner": learner.snapshot()})


if __name__ == "__main__":
    configure()
    profile(sys.argv[1])
