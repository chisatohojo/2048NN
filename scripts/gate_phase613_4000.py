"""Check a full 4,000-move prefix on a separate technical seed."""

import json
import os
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np  # noqa: E402

from learning_2048_phase61.model import load_checkpoint  # noqa: E402
from learning_2048_phase610.expectimax_fast import play2  # noqa: E402
from scripts.phase613_core import advance, initial, streams  # noqa: E402


def main():
    models = json.loads(Path("configs/phase612-preregistration.json").read_text())["teachers"]
    for i in range(5):
        w, _ = load_checkpoint(models[str(i)]["path"])
        for offset in range(105, 205):
            seed = 147000000000000 + offset
            chance, ties = streams(seed)
            old = play2(w, chance[:4002], ties[:4000], 0)
            if old[2] != 4000:
                continue
            first = advance(w, initial(chance), 0, False, 0, chance, ties, 2000)
            second = advance(w, first[0], first[1], first[2], 2000, chance, ties, 2000)
            whole = advance(w, initial(chance), 0, False, 0, chance, ties, 4000)
            np.testing.assert_array_equal(np.concatenate((first[3], second[3])), old[7])
            np.testing.assert_array_equal(whole[3], old[7])
            np.testing.assert_array_equal(second[0], whole[0])
            assert old[0] == second[1] == whole[1]
            result = {"seed": seed, "model": i, "steps": 4000, "score": old[0],
                      "max_tile": 1 << old[1], "truncated_at_4000": bool(old[5]),
                      "split_and_old_actions_equal": True,
                      "prior_search_no_survivor": {"model": 0, "offsets": [5, 104]}}
            with Path("artifacts/phase613/gate-4000.json").open("x", encoding="utf-8") as f:
                json.dump(result, f, indent=2)
                f.write("\n")
            print(json.dumps(result))
            return
    raise RuntimeError("No 4000-move technical game; do not run evaluation")


if __name__ == "__main__":
    main()
