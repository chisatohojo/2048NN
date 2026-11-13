"""Count structural N-Tuple work on the same saved benchmark positions."""

import hashlib
import json
from pathlib import Path

import numpy as np
from numba import njit

from learning_2048_phase6.kernel import candidates


@njit(cache=True)
def counts(boards):
    root_actions, chance_states, leaf_actions = 0, 0, 0
    for board in boards:
        moves, _, legal = candidates(board)
        for a in range(4):
            if not legal[a]:
                continue
            root_actions += 1
            after = moves[a]
            empty = np.flatnonzero(after == 0)
            if len(empty) == 0:
                _, _, mask = candidates(after)
                chance_states += 1
                leaf_actions += np.sum(mask)
            else:
                for pos in empty:
                    for rank in (1, 2):
                        child = after.copy()
                        child[pos] = rank
                        _, _, mask = candidates(child)
                        chance_states += 1
                        leaf_actions += np.sum(mask)
    return root_actions, chance_states, leaf_actions


def main():
    source = Path("runs/phase610-main/data-0-train.npz")
    with np.load(source, allow_pickle=False) as f:
        boards = f["boards"][:1000].copy()
    roots, chance, leaves = counts(boards)
    gate = json.loads(Path("artifacts/phase611/gate.json").read_text())
    if (
        roots != gate["profile"]["root_legal_actions"]
        or chance != gate["profile"]["chance_child_nodes"]
    ):
        raise ValueError("Profile position set mismatch")
    result = {
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "positions": len(boards),
        "root_legal_actions": int(roots),
        "chance_child_states": int(chance),
        "legal_leaf_actions": int(leaves),
        "baseline_tuple_index_array_allocations": int(leaves),
        "optimized_tuple_index_array_allocations": 0,
        "tuple_table_reads": int(leaves * 17),
        "tuple_rank_reads": int(leaves * 17 * 4),
        "note": (
            "Structural counts at goal=0; native allocator bytes and hardware "
            "counters not measured."
        ),
    }
    out = Path("artifacts/phase611/profile.json")
    payload = json.dumps(result, indent=2) + "\n"
    if out.exists() and out.read_text() != payload:
        raise ValueError("Existing profile differs")
    if not out.exists():
        out.write_text(payload, encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
