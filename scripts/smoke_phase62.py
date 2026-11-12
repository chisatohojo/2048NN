"""Small fixed-trajectory training smoke; results and checkpoints never overwrite."""

import hashlib
import json
import os
import time
import uuid
from pathlib import Path

for name in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np  # noqa: E402
import psutil  # noqa: E402

from learning_2048_phase6.model import load_checkpoint as load_v1  # noqa: E402
from learning_2048_phase6.model import save_checkpoint as save_v1  # noqa: E402
from learning_2048_phase61.model import migrate  # noqa: E402
from learning_2048_phase61.model import save_checkpoint as save_v2  # noqa: E402
from learning_2048_phase62.kernel import episode  # noqa: E402
from scripts.experiment_phase6 import write_new_json  # noqa: E402


def main():
    out = Path("artifacts/phase62/smoke.json")
    if out.exists():
        raise FileExistsError("Preserve existing smoke output")
    root = Path("runs/phase62-smoke") / uuid.uuid4().hex
    root.mkdir(parents=True)
    selected = json.loads(
        Path("runs/phase62-collection/selected.json").read_text(encoding="utf-8")
    )["selected"]["0"]
    states = []
    for item in selected:
        path = Path(item["path"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["state_sha256"]:
            raise ValueError("State hash mismatch")
        states.append(json.loads(path.read_text(encoding="utf-8")))
    source = Path("runs/phase61-main/model-0/A/checkpoint-003000.npz")
    original, _ = load_v1(source)
    process = psutil.Process()
    results = {}
    for condition, version, high in (
        ("A", 1, False),
        ("B", 1, True),
        ("C", 2, False),
        ("D", 2, True),
    ):
        weights = original.copy() if version == 1 else migrate(original)
        updates = games = effective = 0
        boards = np.zeros(3, dtype=np.int64)
        tuples = np.zeros(3, dtype=np.int64)
        st = time.monotonic()
        while updates < 10000:
            seed = 17_200_000_000_000 + games
            item = states[int(np.random.default_rng(seed).integers(len(states)))] if high else None
            row = episode(
                weights,
                seed,
                version=version,
                initial_state=item,
                max_steps=min(4000, 10000 - updates),
                learning=True,
            )
            updates += row["updates"]
            games += 1
            effective += row["effective_updates"]
            boards += row["board_visits"]
            tuples += row["tuple_effective_updates"]
        elapsed = time.monotonic() - st
        if updates != 10000 or process.memory_info().rss > 1073741824:
            raise RuntimeError("Smoke safety check failed")
        path = root / f"{condition}.npz"
        save = save_v1 if version == 1 else save_v2
        digest = save(path, weights, {"condition": condition, "updates": updates, "games": games})
        results[condition] = {
            "version": version,
            "high_start": high,
            "games": games,
            "updates": updates,
            "effective_updates": effective,
            "board_visits": boards.tolist(),
            "tuple_effective_updates": tuples.tolist(),
            "seconds": elapsed,
            "rss_bytes": process.memory_info().rss,
            "checkpoint_sha256": digest,
            "checkpoint_path": str(path),
        }
        print(condition, json.dumps(results[condition]), flush=True)
    write_new_json(out, results)


if __name__ == "__main__":
    main()
