"""Select representative median-sized improvements and deteriorations."""

import json
from pathlib import Path

import numpy as np


def main():
    examples = {}
    for i in range(5):
        for condition in "ABCD":
            for subset in ("training", "heldout", "fixed"):
                path = Path(f"runs/phase69-analysis/model-{i}-{condition}-{subset}.npz")
                with np.load(path, allow_pickle=False) as f:
                    mask, teacher, actions = f["mask"], f["teacher"], f["actions"]
                    n = len(actions)
                    idx = np.arange(n)
                    best = np.max(np.where(mask, teacher, -np.inf), axis=1)
                    before = best - teacher[idx, actions[:, 0]]
                    after = best - teacher[idx, actions[:, 4]]
                    diff = after - before
                    out = {}
                    for label, valid in (("improved", diff < -1e-8), ("worsened", diff > 1e-8)):
                        candidates = np.flatnonzero(valid)
                        if len(candidates) == 0:
                            out[label] = None
                            continue
                        median = np.median(np.abs(diff[candidates]))
                        j = int(candidates[np.argmin(np.abs(np.abs(diff[candidates]) - median))])
                        out[label] = {
                            "board_values": [int(2 ** int(x)) if x else 0 for x in f["boards"][j]],
                            "paid2048": bool(f["paid"][j]),
                            "step": int(f["step"][j]),
                            "legal": mask[j].tolist(),
                            "teacher_q": [
                                float(teacher[j, k]) if mask[j, k] else None for k in range(4)
                            ],
                            "base_q": [
                                float(f["base"][j, k]) if mask[j, k] else None for k in range(4)
                            ],
                            "residual": [
                                float(f["residual"][j, k]) if mask[j, k] else None for k in range(4)
                            ],
                            "rank_before": [
                                int(f["rank_before"][j, k]) if mask[j, k] else None
                                for k in range(4)
                            ],
                            "rank_after": [
                                int(f["rank_after"][j, k]) if mask[j, k] else None for k in range(4)
                            ],
                            "teacher_action": int(f["truth"][j]),
                            "base_action": int(actions[j, 0]),
                            "residual_action": int(actions[j, 4]),
                            "base_regret": float(before[j]),
                            "residual_regret": float(after[j]),
                            "representative": (
                                "nearest to median absolute change within this subset"
                            ),
                        }
                    examples[f"{i}/{condition}/{subset}"] = out
    dest = Path("artifacts/phase69/examples.json")
    payload = json.dumps(examples, indent=2, allow_nan=False) + "\n"
    if dest.exists() and dest.read_text() != payload:
        raise ValueError("Existing example file differs")
    if not dest.exists():
        dest.write_text(payload, encoding="utf-8")
    print(f"Verified {len(examples)} groups")


if __name__ == "__main__":
    main()
