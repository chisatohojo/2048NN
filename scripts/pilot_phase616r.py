"""Small, isolated technical pilot; no old evaluation seeds or models are overwritten."""

import hashlib
import json
import os
import time
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np  # noqa: E402
import psutil  # noqa: E402

from learning_2048_phase61.model import load_checkpoint, save_checkpoint  # noqa: E402
from learning_2048_phase61.onpolicy import learn_segment  # noqa: E402
from scripts.experiment_phase614 import new_game, run_segment  # noqa: E402
from scripts.phase613_core import initial, streams  # noqa: E402


def main():
    started = time.perf_counter()
    plan = json.loads(Path("configs/phase614-plan.json").read_text())
    root = Path("runs/phase616r-pilot-v2")
    root.mkdir(exist_ok=False)
    rows = []
    for i in range(5):
        model = plan["models"][str(i)]
        if hashlib.sha256(Path(model["path"]).read_bytes()).hexdigest() != model["sha256"]:
            raise ValueError("Model hash mismatch")
        source, _ = load_checkpoint(model["path"])
        original_hash = hashlib.sha256(source.tobytes()).hexdigest()
        weights = source.copy()
        arrival = None
        collection_started = time.perf_counter()
        for attempt in range(10):
            seed = 170000000000000 + 100*i+attempt
            chance, ties = streams(seed)
            p = new_game(initial(chance))
            while not p["over"] and not p["reached"] and len(p["actions"]) < 12000:
                p = run_segment(p, source, chance, ties, False, True,
                                plan["threshold"], plan["node_budget"])
            if p["reached"] and not p["over"]:
                arrival = p
                break
        if arrival is None:
            raise RuntimeError("Pilot could not collect a usable 4096 state")
        collection_seconds = time.perf_counter()-collection_started
        branches = []
        for branch in range(2):
            seed = 171000000000000+100*i+branch
            chance = np.random.default_rng(seed).random((402, 2))
            ties = np.random.default_rng(seed+2**40).random(403)
            tick = time.perf_counter()
            first = learn_segment(weights, np.array(arrival["board"], np.int8), True, -1,
                                  chance, ties, 0, 200, 0.1)
            checkpoint = root / f"model-{i}-branch-{branch}.npz"
            checkpoint_hash = save_checkpoint(checkpoint, weights, {
                "board": first[0].tolist(), "paid": bool(first[1]), "pending": int(first[2]),
                "step": len(first[3]), "source_seed": int(seed),
            })
            resumed, metadata = load_checkpoint(checkpoint)
            if first[-1]:
                errors = first[4]
                features, reward, score, bonus = first[5], first[6], first[7], first[8]
                terminal = True
            else:
                a = learn_segment(weights, first[0], first[1], first[2],
                                  chance, ties, 200, 200, 0.1)
                b = learn_segment(resumed, np.array(metadata["board"], np.int8), metadata["paid"],
                                  metadata["pending"], chance, ties, 200, 200, 0.1)
                np.testing.assert_array_equal(weights, resumed)
                np.testing.assert_array_equal(a[0], b[0])
                np.testing.assert_array_equal(a[3], b[3])
                np.testing.assert_array_equal(a[4], b[4])
                errors = np.concatenate((first[4], a[4]))
                features, reward = first[5]+a[5], first[6]+a[6]
                score, bonus, terminal = first[7]+a[7], first[8]+a[8], bool(a[-1])
            if not np.isfinite(errors).all() or not np.isfinite(weights).all():
                raise FloatingPointError("Nonfinite pilot state")
            branches.append({"seed": seed, "updates": len(errors),
                "elapsed_seconds_including_resume_check": time.perf_counter()-tick,
                "mean_abs_td": float(np.mean(np.abs(errors))),
                "max_abs_td": float(np.max(np.abs(errors))),
                "feature_updates_4096_8192_16384": features.tolist(),
                "learning_reward": int(reward), "game_score": int(score),
                "bonus": int(bonus), "natural_end": terminal,
                "checkpoint_bytes": checkpoint.stat().st_size,
                "checkpoint_sha256": checkpoint_hash,
                "resume_equal": None if first[-1] else True})
        if hashlib.sha256(source.tobytes()).hexdigest() != original_hash:
            raise ValueError("Frozen model mutated")
        rows.append({"model": i, "source_seed": 170000000000000+100*i+attempt,
                     "collection_attempts": attempt+1, "collection_seconds": collection_seconds,
                     "arrival_step": len(arrival["actions"]), "branches": branches})
    result = {"technical_only": True, "models": rows,
              "elapsed_seconds": time.perf_counter()-started,
              "rss_bytes": psutil.Process().memory_info().rss}
    target = Path("artifacts/phase616r/pilot-v2.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps({"models": len(rows), "updates": sum(b["updates"] for r in rows
          for b in r["branches"]), "elapsed_seconds": result["elapsed_seconds"],
          "rss_bytes": result["rss_bytes"]}))


if __name__ == "__main__":
    main()
