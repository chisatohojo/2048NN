"""Measure read-only inference on new non-evaluation seeds."""

import hashlib
import json
import os
import time
from pathlib import Path

for key in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import psutil  # noqa: E402

from learning_2048_phase6.model import load_checkpoint as load_v1  # noqa: E402
from learning_2048_phase6.model import rollout as rollout_v1  # noqa: E402
from learning_2048_phase61.model import load_checkpoint as load_v2  # noqa: E402
from learning_2048_phase61.model import rollout as rollout_v2  # noqa: E402
from scripts.experiment_phase6 import write_new_json  # noqa: E402


def main():
    out = Path("artifacts/phase62/inference-benchmark.json")
    if out.exists():
        raise FileExistsError("Preserve benchmark")
    result = {}
    process = psutil.Process()
    for condition in "ABCD":
        version = 1 if condition in "AB" else 2
        path = Path(f"runs/phase62-main/model-0/{condition}/checkpoint-1000000.npz")
        weights, _ = (load_v1 if version == 1 else load_v2)(path)
        weights.flags.writeable = False
        digest = hashlib.sha256(weights.tobytes()).hexdigest()
        fn = rollout_v1 if version == 1 else rollout_v2
        fn(weights, 18_000_000_000_000, goal=None)
        start = time.perf_counter()
        steps = 0
        for i in range(200):
            steps += fn(weights, 18_000_000_000_001 + i, goal=None)["steps"]
        elapsed = time.perf_counter() - start
        if hashlib.sha256(weights.tobytes()).hexdigest() != digest:
            raise RuntimeError("Inference changed weights")
        result[condition] = {
            "games": 200,
            "steps": steps,
            "seconds": elapsed,
            "games_per_second": 200 / elapsed,
            "steps_per_second": steps / elapsed,
            "rss_bytes_after": process.memory_info().rss,
            "weight_bytes": weights.nbytes,
            "checkpoint_bytes": path.stat().st_size,
        }
    write_new_json(out, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
