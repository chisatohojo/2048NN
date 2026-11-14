"""Persist exact per-index weight differences for read-only diagnostic use."""

import hashlib
import json
import os
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np  # noqa: E402

from learning_2048_phase61.model import load_checkpoint  # noqa: E402


def main():
    plan = json.loads(Path("configs/phase616r-plan.json").read_text())
    root = Path("runs/phase617-weight-deltas")
    root.mkdir(exist_ok=False)
    models = []
    for i in range(5):
        source_path = Path(plan["models"][str(i)]["path"])
        final_path = Path(f"runs/phase616r-main/train/model-{i}-batch-29.npz")
        one, a = load_checkpoint(source_path)
        two, b = load_checkpoint(final_path)
        diff = two.astype(np.float64)-one.astype(np.float64)
        if not np.isfinite(diff).all():
            raise FloatingPointError("Nonfinite weight difference")
        path = root / f"model-{i}-delta.npz"
        with path.open("xb") as f:
            np.savez_compressed(f, delta=diff)
        with np.load(path, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["delta"], diff)
        flat = np.abs(diff).ravel()
        indexes = np.argpartition(flat, -20)[-20:]
        indexes = indexes[np.argsort(flat[indexes])[::-1]]
        top = []
        for ix in indexes:
            pattern, address = divmod(int(ix), 16**4)
            top.append({"pattern": pattern, "address": address,
                        "ranks": [(address//16**k) % 16 for k in range(4)],
                        "stage1": float(one[pattern, address]),
                        "stage2": float(two[pattern, address]),
                        "difference": float(diff[pattern, address])})
        models.append({"model": i, "stage1_weight_sha256": a["weight_sha256"],
                       "stage2_weight_sha256": b["weight_sha256"],
                       "delta_file": str(path),
                       "delta_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                       "changed": int(np.count_nonzero(diff)), "top": top})
    out = {"models": models, "note": "Differences are float64 exact differences of stored "
           "float32 weights; rank 15 is the saturated feature bucket."}
    target = Path("artifacts/phase617/weight-index-summary.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as f:
        json.dump(out, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps({"models": len(models), "changed": [m["changed"] for m in models]}))


if __name__ == "__main__":
    main()
