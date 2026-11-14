"""Verify immutable training/evaluation records by replaying saved actions only."""

import hashlib
import json
import os
import subprocess
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np  # noqa: E402
from numba import njit  # noqa: E402

from learning_2048_phase6.kernel import candidates  # noqa: E402
from learning_2048_phase14.kernel import spawn  # noqa: E402
from learning_2048_phase14.mechanics import PATTERNS  # noqa: E402
from learning_2048_phase61.model import load_checkpoint  # noqa: E402
from scripts.experiment_phase613 import digest, rng_state  # noqa: E402
from scripts.phase613_core import initial, streams  # noqa: E402
from scripts.phase613r_store import Store  # noqa: E402
from scripts.train_phase616r import ROOT, check  # noqa: E402


@njit(cache=True)
def replay(board, actions, chance, offset, score):
    board = board.copy()
    for j in range(len(actions)):
        boards, gains, legal = candidates(board)
        a = actions[j]
        if not legal[a]:
            raise ValueError("Illegal saved action")
        score += gains[a]
        board = spawn(boards[a], chance[offset+j+2, 0], chance[offset+j+2, 1])
    return board, score


def check_prefix(p, seed):
    chance, _ = streams(seed)
    board, score = replay(initial(chance), np.array(p["actions"], np.int8), chance, 0, 0)
    if board.tolist() != p["board"] or int(score) != p["score"]:
        raise ValueError("Source prefix replay differs")
    if p["reached"] and (not p["ranks"] or p["ranks"][-1] < 12
                          or any(r >= 12 for r in p["ranks"][:-1])):
        raise ValueError("Source is not first 4096")
    return board, score, chance


@njit(cache=True)
def replay_training(board, actions, chance):
    board = board.copy()
    score = 0
    features = np.zeros(3, np.int64)
    for j in range(len(actions)):
        boards, gains, legal = candidates(board)
        action = actions[j]
        if not legal[action]:
            raise ValueError("Illegal saved training action")
        after = boards[action]
        score += gains[action]
        for p in range(len(PATTERNS)):
            maximum = 0
            for k in range(4):
                maximum = max(maximum, int(after[PATTERNS[p, k]]))
            for k in range(3):
                features[k] += int(maximum >= 12+k)
        board = spawn(after, chance[j, 0], chance[j, 1])
    return board, score, features


def main():
    if (ROOT / "active.lock").exists():
        raise ValueError("Experiment active")
    plan = json.loads(Path("configs/phase616r-plan.json").read_text())
    committed = json.loads(subprocess.check_output(
        ["git", "show", "da067ed:configs/phase616r-plan.json"]))
    if plan != committed:
        raise ValueError("Registered plan differs")
    check(plan)
    training = list(Store(ROOT / "train" / "records").iter_records())
    if len(training) != 150:
        raise ValueError("Training incomplete")
    train_sources, branch_updates = 0, 0
    expected_weights, model_updates = None, 0
    for k, (ref, entry) in enumerate(training):
        if ref["index"] != k or ref["sequence"] != 0:
            raise ValueError("Training commit order differs")
        path = ROOT / "train" / entry["checkpoint"]
        if digest(path) != entry["checkpoint_sha256"]:
            raise ValueError("Checkpoint hash differs")
        _, meta = load_checkpoint(path)
        model, batch = divmod(k, 30)
        if batch == 0:
            _, source_meta = load_checkpoint(plan["models"][str(model)]["path"])
            expected_weights, model_updates = source_meta["weight_sha256"], 0
        if (meta["model"] != model or meta["next_source"] != (batch+1)*10
                or meta["source_model_sha256"] != plan["models"][str(model)]["sha256"]
                or len(meta["games"]) != 10 or meta["updates"] > plan["updates_per_model"]):
            raise ValueError("Training metadata differs")
        for j, game in enumerate(meta["games"], batch*10):
            seed = plan["train_seed_start"]+j
            if game["source_id"] != f"{model}/{j}" or game["seed"] != seed:
                raise ValueError("Training source seed differs")
            p = game["prefix"]
            check_prefix(p, seed)
            if p["reached"]:
                step = len(p["actions"])
                if (game["arrival_rng"]["chance"] != rng_state(seed, 2*(step+2))
                        or game["arrival_rng"]["ties"] != rng_state(seed+2**40, step)):
                    raise ValueError("Training RNG state differs")
            for branch_index, branch in enumerate(game["branches"]):
                if "updates" in branch:
                    expected_seed = plan["branch_seed_start"]+model*1000+j*2+branch_index
                    if (branch["updates"] != len(branch["actions"]) or branch["bonus"] != 0
                            or branch["seed"] != expected_seed
                            or branch["weights_before_sha256"] != expected_weights):
                        raise ValueError("Training branch accounting differs")
                    chance = np.random.default_rng(branch["seed"]).random((branch["updates"]+1, 2))
                    board, score, features = replay_training(np.array(p["board"], np.int8),
                        np.array(branch["actions"], np.int8), chance)
                    _, _, remaining = candidates(board)
                    if (int(score) != branch["game_score"]
                            or int(score) != branch["learning_reward"]
                            or features.tolist() != branch["afterstate_feature_updates"]
                            or bool(not remaining.any()) != branch["terminal"]):
                        raise ValueError("Training branch replay differs")
                    expected_weights = branch["weights_after_sha256"]
                    branch_updates += branch["updates"]
                    model_updates += branch["updates"]
            train_sources += 1
        if meta["updates"] != model_updates or meta["weight_sha256"] != expected_weights:
            raise ValueError("Training model update chain differs")
    stage_hashes = []
    for i in range(5):
        _, original = load_checkpoint(plan["models"][str(i)]["path"])
        _, final = load_checkpoint(ROOT / "train" / f"model-{i}-batch-29.npz")
        stage_hashes.append((original["weight_sha256"], final["weight_sha256"]))
    evaluation_count, arrivals = {}, 0
    event_hash = hashlib.sha256()
    for name, count, start in (("validation", 20, plan["validation_seed_start"]),
                               ("evaluation", 400, plan["eval_seed_start"])):
        seen = 0
        for ref, row in Store(ROOT / name / "records").iter_records():
            n = seen
            if (ref["index"] != n or row["id"] != f"{n//5}/{n%5}"
                    or row["seed"] != start+n//5 or row["model"] != n%5
                    or row["stage1_sha256"] != stage_hashes[n%5][0]
                    or row["stage2_sha256"] != stage_hashes[n%5][1]):
                raise ValueError("Evaluation identity or order mismatch")
            p = row["result"]["prefix"]
            board, score, chance = check_prefix(p, row["seed"])
            if p["reached"]:
                arrivals += int(name == "evaluation")
                step = len(p["actions"])
                rng = row["result"]["arrival_rng"]
                if (rng["chance"] != rng_state(row["seed"], 2*(step+2))
                        or rng["ties"] != rng_state(row["seed"]+2**40, step)):
                    raise ValueError("Evaluation RNG state differs")
                branches = row["result"]["branches"]
                for label in ("A", "Z", "B"):
                    b = branches[label]
                    end, end_score = replay(board, np.array(b["actions"], np.int8),
                                            chance, step, score)
                    if end.tolist() != b["board"] or int(end_score) != b["score"]:
                        raise ValueError("Branch replay differs")
                for key in ("actions", "board", "score", "ranks", "empty", "nodes", "over"):
                    if branches["A"][key] != branches["Z"][key]:
                        raise ValueError("A/Z mismatch")
            if name == "evaluation":
                payload = json.dumps(row, sort_keys=True, separators=(",", ":"))+"\n"
                event_hash.update(payload.encode())
            seen += 1
        if seen != count*5:
            raise ValueError(f"{name} incomplete")
        evaluation_count[name] = seen
    out = {"train_sources": train_sources, "td_updates": branch_updates,
           "evaluation_counts": evaluation_count, "evaluation_arrivals": arrivals,
           "canonical_evaluation_sha256": event_hash.hexdigest(),
           "source_models": 5, "source_files": len(plan["source_sha256"]),
           "bytes": sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file())}
    target = Path("artifacts/phase616r/verification.json")
    with target.open("x", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
