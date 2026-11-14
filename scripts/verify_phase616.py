"""Recheck frozen inputs and recorded TD examples without running games."""

import hashlib
import json
from pathlib import Path

import numpy as np

from learning_2048_phase6.kernel import candidates
from learning_2048_phase61.kernel import action_values
from learning_2048_phase61.model import load_checkpoint
from learning_2048_phase610.expectimax_fast import action_values2


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    manifest = json.loads(Path("artifacts/phase616/input-hashes.json").read_text())
    for path, expected in manifest["files"].items():
        if sha(path) != expected:
            raise ValueError(f"Input changed: {path}")
    plan = json.loads(Path("configs/phase614-plan.json").read_text())
    audit = json.loads(Path("artifacts/phase616/td-audit.json").read_text())
    for item in audit["models"]:
        w, _ = load_checkpoint(plan["models"][str(item["model"])]["path"])
        board = np.array(item["board_ranks"], dtype=np.int8)
        boards, gains, legal = candidates(board)
        q1 = action_values(w, board, boards, gains, legal, 0, True, True, 0)
        q2, legal2, _ = action_values2(w, board, 0, True)
        if (not np.array_equal(legal, legal2) or legal.tolist() != item["legal"]
                or not np.isclose(np.max(q1), item["one_step_target"], atol=1e-9, rtol=0)
                or not np.isclose(q1[item["two_step_action"]],
                                  item["one_step_value_of_two_step_action"], atol=1e-9, rtol=0)
                or not q1[item["two_step_action"]] < np.max(q1)):
            raise ValueError("Stored TD discrepancy not reproduced")
        for i in range(4):
            if legal[i] and (abs(q1[i]-item["one_step_values"][i]) > 1e-9
                             or abs(q2[i]-item["two_step_values"][i]) > 1e-9):
                raise ValueError("Saved value vector differs")
    gate = json.loads(Path("artifacts/phase616/inference-gate-immutable.json").read_text())
    if gate["synthetic_boards"] != 10000 or len(gate["games"]) != 5:
        raise ValueError("Inference gate incomplete")
    print(json.dumps({"td_examples_reproduced": len(audit["models"]),
                      "frozen_input_files": len(manifest["files"]),
                      "synthetic_gate_boards": gate["synthetic_boards"], "training": False}))


if __name__ == "__main__":
    main()
