"""Measure CPU inference and changed high-rank features without altering saved models."""

import hashlib
import json
import os
import time
from pathlib import Path

for variable in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np  # noqa: E402
import psutil  # noqa: E402

from learning_2048_phase6.model import load_checkpoint as load_v1  # noqa: E402
from learning_2048_phase6.model import rollout as rollout_v1  # noqa: E402
from learning_2048_phase61.model import load_checkpoint as load_v2  # noqa: E402
from learning_2048_phase61.model import migrate  # noqa: E402
from learning_2048_phase61.model import rollout as rollout_v2  # noqa: E402

OUT = Path("artifacts/phase61/benchmark.json")


def main():
    if OUT.exists():
        raise FileExistsError("Preserve prior benchmark")
    original, _ = load_v1("runs/phase6-main/model-0/B/checkpoint-002000.npz")
    legacy, _ = load_v1("runs/phase61-main/model-0/A/checkpoint-003000.npz")
    revised, _ = load_v2("runs/phase61-main/model-0/B/checkpoint-003000.npz")
    before = migrate(original)
    addresses = np.arange(16**4)
    changes = {}
    for rank in (12, 13, 14, 15):
        mask = np.zeros(16**4, dtype=bool)
        for digit in range(4):
            mask |= (addresses // 16**digit) % 16 == rank
        changes[str(rank)] = int(np.count_nonzero(revised[:, mask] != before[:, mask]))
    process = psutil.Process()
    metrics = {
        "feature_changes_model0": changes,
        "v1_weight_bytes": legacy.nbytes,
        "v2_weight_bytes": revised.nbytes,
    }
    for label, weights, fn in (("v1", legacy, rollout_v1), ("v2", revised, rollout_v2)):
        weights.flags.writeable = False
        before_hash = hashlib.sha256(weights.tobytes()).hexdigest()
        fn(weights, 10_960_000_000_000, goal=None)
        start = time.perf_counter()
        steps = 0
        for i in range(200):
            row = fn(weights, 10_960_000_000_001 + i, goal=None)
            steps += row["steps"]
        seconds = time.perf_counter() - start
        assert hashlib.sha256(weights.tobytes()).hexdigest() == before_hash
        metrics[label] = {
            "games": 200,
            "steps": steps,
            "seconds": seconds,
            "games_per_second": 200 / seconds,
            "steps_per_second": steps / seconds,
            "rss_bytes_after": process.memory_info().rss,
        }
    with OUT.open("x", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
