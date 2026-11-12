"""Count learned V2 slots involving high ranks, without modifying source models."""

import hashlib
import json
from pathlib import Path

import numpy as np

from learning_2048_phase6.model import load_checkpoint as load_v1
from learning_2048_phase61.model import load_checkpoint as load_v2
from learning_2048_phase61.model import migrate

OUT = Path("artifacts/phase61/feature-diagnostics.json")


def main():
    addresses = np.arange(16**4)
    masks = {}
    for rank in (12, 13, 14, 15):
        mask = np.zeros(16**4, dtype=bool)
        for digit in range(4):
            mask |= (addresses // 16**digit) % 16 == rank
        masks[rank] = mask
    result = {}
    for index in range(5):
        source_path = Path(f"runs/phase6-main/model-{index}/B/checkpoint-002000.npz")
        target_path = Path(f"runs/phase61-main/model-{index}/B/checkpoint-003000.npz")
        source_hash = hashlib.sha256(source_path.read_bytes()).hexdigest()
        old, _ = load_v1(source_path)
        trained, _ = load_v2(target_path)
        initialized = migrate(old)
        result[str(index)] = {
            str(rank): int(np.count_nonzero(trained[:, mask] != initialized[:, mask]))
            for rank, mask in masks.items()
        }
        if hashlib.sha256(source_path.read_bytes()).hexdigest() != source_hash:
            raise RuntimeError("Source model changed")
    if OUT.exists():
        if json.loads(OUT.read_text(encoding="utf-8")) != result:
            raise ValueError("Existing diagnostics differ")
        print("Existing diagnostics verified")
    else:
        with OUT.open("x", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
            f.write("\n")
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
