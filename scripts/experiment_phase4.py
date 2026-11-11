"""Execute the registered final set once; preserve partial data on any failure."""

import hashlib
import json
import os
import traceback
from pathlib import Path
from time import perf_counter

os.environ["NUMBA_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np

from learning_2048_phase3e.inference import InferencePolicy
from learning_2048_phase4.inference import episode
from learning_2048_phase4.protocol import BONUSES, FINAL_SEEDS, load, verify, verify_committed
from learning_2048_phase14.protocol import Guard, sha, write_json


def run():
    commit = verify_committed()
    reg = verify()
    root = Path("runs/phase4-final")
    root.mkdir(parents=True, exist_ok=False)
    write_json(
        root / "started.json",
        {
            "preregistration_commit": commit,
            "registration_sha256": sha("configs/phase4-preregistration.json"),
            "one_shot": True,
        },
    )
    try:
        for condition, bonus in BONUSES.items():
            for i in range(10):
                model = load(condition, i)
                policy = InferencePolicy.from_model(model, inference_bonus=bonus)
                info = reg["models"][f"{condition}/{i}"]
                if policy.identity() != info["policy"]:
                    raise AssertionError("Policy identity differs")
                before = hashlib.sha256(model.weights.tobytes()).hexdigest()
                episode(policy, 91900)  # historical warmup, never part of the final sample
                path = root / f"{condition}-{i:02d}.jsonl"
                guard = Guard({"memory_mib": 768, "segment_seconds": 600})
                seconds = 0.0
                with path.open("x", encoding="utf-8", newline="\n") as f:
                    for j, seed in enumerate(FINAL_SEEDS):
                        tick = perf_counter()
                        try:
                            e = episode(policy, seed)
                        except BaseException:
                            f.write(
                                json.dumps(
                                    {
                                        "event": "exception",
                                        "seed": seed,
                                        "traceback": traceback.format_exc(),
                                    }
                                )
                                + "\n"
                            )
                            f.flush()
                            raise
                        seconds += perf_counter() - tick
                        actions = e.pop("actions")
                        e["action_counts"] = np.bincount(actions, minlength=4).tolist()
                        e["action_sha256"] = hashlib.sha256(
                            np.asarray(actions, np.int8).tobytes()
                        ).hexdigest()
                        if e["invalid_actions"] or sum(e["action_counts"]) != e["length"]:
                            raise AssertionError("Invalid final action")
                        f.write(json.dumps(e, allow_nan=False) + "\n")
                        if j % 50 == 0:
                            f.flush()
                            guard.check()
                if hashlib.sha256(model.weights.tobytes()).hexdigest() != before:
                    raise AssertionError("Evaluation mutated the model")
                write_json(
                    root / f"{condition}-{i:02d}.json",
                    {
                        "condition": condition,
                        "index": i,
                        "source": info,
                        "raw_sha256": sha(path),
                        "games": 1000,
                        "seconds": seconds,
                        "peak_rss_bytes": guard.peak,
                    },
                )
                print(f"completed {condition} model {i + 1}/10", flush=True)
        verify()
        write_json(
            root / "completed.json",
            {"conditions": 3, "models": 30, "games": 30000, "exceptions": 0, "one_shot": True},
        )
    except BaseException:
        write_json(
            root / "failure.json", {"traceback": traceback.format_exc(), "retry_permitted": False}
        )
        raise


if __name__ == "__main__":
    run()
