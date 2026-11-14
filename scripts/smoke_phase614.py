"""Disjoint technical games, replay gate and conservative runtime estimate."""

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
from scripts.experiment_phase614 import new_game, run_segment  # noqa: E402
from scripts.phase613_core import initial, streams  # noqa: E402


def main():
    plan = json.loads(Path("configs/phase611-plan.json").read_text())
    rows = []
    # First 5 games warm up JIT; 20 further games estimate time.
    for k in range(25):
        i = k % 5
        w, _ = load_checkpoint(plan["teachers"][str(i)]["path"])
        seed = 153100000000000+k
        chance, ties = streams(seed)
        reference = play2(w, chance, ties, 0)
        begin = time.perf_counter()
        p = new_game(initial(chance))
        while not p["over"] and not p["reached"] and len(p["actions"]) < 12000:
            p = run_segment(p, w, chance, ties, False, True, plan["threshold"], plan["budget"])
        a = new_game(p["board"], p["score"], p["paid"], len(p["actions"]))
        b = new_game(p["board"], p["score"], p["paid"], len(p["actions"]))
        a["over"] = b["over"] = p["over"]
        if p["reached"]:
            for game, selective in (("a", False), ("b", True)):
                g = a if game == "a" else b
                while not g["over"] and g["start"]+len(g["actions"]) < 12000:
                    g = run_segment(g, w, chance, ties, selective, False,
                                    plan["threshold"], plan["budget"])
                if game == "a":
                    a = g
                else:
                    b = g
        actions = p["actions"] + a["actions"]
        np.testing.assert_array_equal(actions, reference[7])
        assert (a["score"] if p["reached"] else p["score"]) == reference[0]
        rows.append({"model": i, "seed": seed, "reached_4096": p["reached"],
                     "seconds": time.perf_counter()-begin, "a_steps": len(a["actions"]),
                     "b_steps": len(b["actions"]), "triggers": b["triggers"],
                     "fallbacks": b["fallbacks"], "rss": psutil.Process().memory_info().rss})
    measured = rows[5:]
    mean = float(np.mean([r["seconds"] for r in measured]))
    # Twofold margin covers durable I/O and sampling variability; preflight is extra.
    estimate = 120 + 2000 * mean * 2
    payload = {"games": rows, "measured_games": len(measured), "mean_seconds": mean,
               "twofold_estimate_seconds": estimate, "technical_only": True}
    with Path("artifacts/phase614/smoke.json").open("x", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
    print(json.dumps({k: v for k, v in payload.items() if k != "games"}))


if __name__ == "__main__":
    main()
