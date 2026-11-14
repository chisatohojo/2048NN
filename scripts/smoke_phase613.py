"""Disjoint technical gate and timing; never consume the evaluation seeds."""

import hashlib
import json
import os
import time
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np  # noqa: E402
import psutil  # noqa: E402

from learning_2048_phase61.model import load_checkpoint  # noqa: E402
from learning_2048_phase610.expectimax_fast import play2  # noqa: E402
from scripts.phase613_core import advance, initial, streams  # noqa: E402


def main():
    plan = json.loads(Path("configs/phase612-preregistration.json").read_text())
    rows = []
    for i in range(5):
        item = plan["teachers"][str(i)]
        if hashlib.sha256(Path(item["path"]).read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError("Model hash mismatch")
        w, _ = load_checkpoint(item["path"])
        seed = 145000000000000 + i
        chance, ties = streams(seed)
        old = play2(w, chance[:4002], ties[:4000], 0)
        start = time.perf_counter()
        one = advance(w, initial(chance), 0, False, 0, chance, ties, 4000)
        seconds = time.perf_counter() - start
        assert old[0] == one[1] and old[2] == len(one[3]) and old[4] == one[-1]
        np.testing.assert_array_equal(old[7], one[3])
        split = advance(w, initial(chance), 0, False, 0, chance, ties, 1000)
        if not split[-1]:
            resumed = advance(w, split[0], split[1], split[2], len(split[3]),
                              chance, ties, 4000 - len(split[3]))
            np.testing.assert_array_equal(np.concatenate((split[3], resumed[3])), one[3])
            np.testing.assert_array_equal(resumed[0], one[0])
            assert resumed[1] == one[1] and resumed[2] == one[2]
        rows.append({"model": i, "seed": seed, "steps": len(one[3]),
                     "seconds": seconds, "max_tile": 1 << int(np.max(one[0])),
                     "rss": psutil.Process().memory_info().rss})
    target = Path("artifacts/phase613/smoke.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as f:
        json.dump({"rows": rows, "estimate_5000_seconds":
                   sum(x["seconds"] for x in rows) * 1000}, f, indent=2)
        f.write("\n")
    print(json.dumps({"rows": rows, "estimate_5000_seconds":
                      sum(x["seconds"] for x in rows) * 1000}))


if __name__ == "__main__":
    main()
