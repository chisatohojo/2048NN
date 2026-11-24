"""Verify saved Phase 6.18 pair identity without replaying or simulating games."""

import json
from pathlib import Path

import numpy as np

from scripts.experiment_phase613 import rng_state
from scripts.experiment_phase618 import verify
from scripts.phase613r_store import Store


def main():
    plan = json.loads(Path("configs/phase618-plan.json").read_text())
    expected = json.loads(Path("artifacts/phase619/analysis-v2.json").read_text())
    verify(plan)
    cells = np.zeros((5, 4), dtype=np.int64)
    last_index, last_sequence, last = -1, -1, None
    completed = 0
    for ref, state in Store("runs/phase618-main/records").iter_records():
        index, seq = ref["index"], ref["sequence"]
        if index == last_index:
            if seq != last_sequence+1 or last["complete"]:
                raise ValueError("Duplicate or out-of-order checkpoint")
        elif index == last_index+1:
            if seq != 0 or (last is not None and not last["complete"]):
                raise ValueError("Incomplete checkpoint predecessor")
        else:
            raise ValueError("Missing checkpoint")
        j, i = divmod(index, 5)
        seed = plan["seed_start"]+j
        expected_hashes = [plan["models"][i][k]["sha256"] for k in ("stage1", "stage2")]
        if (state["id"] != f"{j}/{i}" or state["model"] != i or state["seed"] != seed
                or state["model_sha256"] != expected_hashes):
            raise ValueError("Model, seed, or checkpoint mismatch")
        if state["complete"]:
            completed += 1
            p = state["prefix"]
            if p["reached"]:
                a = state["arrival"]
                step = len(p["actions"])
                if (a["seed"] != seed or a["step"] != step or a["board"] != p["board"]
                        or a["score"] != p["score"] or a["paid_2048"] != p["paid"]
                        or a["chance_rng_state"] != rng_state(seed, 2*(step+2))
                        or a["tie_rng_state"] != rng_state(seed+2**40, step)):
                    raise ValueError("Arrival checkpoint or RNG mismatch")
                for label in ("A", "B", "C", "D"):
                    if state[label]["start"] != step:
                        raise ValueError("Branch origin mismatch")
                x = int(any(rank >= 13 for rank in state["A"]["ranks"]))
                y = int(any(rank >= 13 for rank in state["C"]["ranks"]))
                cells[i, 2*x+y] += 1
        last_index, last_sequence, last = index, seq, state
    if completed != 2000 or last is None or not last["complete"]:
        raise ValueError("Incomplete evaluation")
    if cells.tolist() != expected["model_cells"] or cells.sum(axis=0).tolist() != [953, 26, 18, 0]:
        raise ValueError("Paired result mismatch")
    verify(plan)
    result = {"completed": completed, "arrivals": int(cells.sum()),
              "model_cells_00_01_10_11": cells.tolist(),
              "total_cells_00_01_10_11": cells.sum(axis=0).tolist(),
              "source_model_hashes_verified": True,
              "arrival_board_score_history_and_rng_verified": True}
    with Path("artifacts/phase619/pair-verification.json").open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
