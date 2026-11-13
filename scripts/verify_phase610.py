"""Audit Phase 6.10 artifacts and the intentional earlier packaging change."""

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

from learning_2048_phase61.model import load_checkpoint
from learning_2048_phase66.student import load_model
from scripts.experiment_phase610 import diagnostic, read_data


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    torch.set_num_threads(1)
    root = Path("runs/phase610-main")
    plan = json.loads(Path("configs/phase610-plan.json").read_text())
    data = json.loads(Path("artifacts/phase610/data-manifest.json").read_text())
    models = json.loads(Path("artifacts/phase610/model-manifest.json").read_text())["models"]
    for path, digest in plan["source_sha256"].items():
        if sha(path) != digest:
            raise ValueError(f"Registered source changed: {path}")
    for item in plan["teachers"].values():
        if sha(item["path"]) != item["sha256"]:
            raise ValueError("Teacher changed")
    prior = json.loads(Path("configs/phase68-plan.json").read_text())
    mismatch = [p for p, digest in prior["source_sha256"].items() if sha(p) != digest]
    if mismatch != ["pyproject.toml"]:
        raise ValueError(f"Unexpected Phase 6.8 source change: {mismatch}")
    original = subprocess.check_output(
        ["git", "show", f"{plan['baseline']}:pyproject.toml"]
    ).decode()
    current = Path("pyproject.toml").read_text()
    if current.replace(', "learning_2048_phase610"', "") != original:
        raise ValueError("Unexpected packaging change")
    collection = root / "collection.jsonl"
    if sha(collection) != data["events_sha256"]:
        raise ValueError("Collection ledger changed")
    rows = [json.loads(x) for x in collection.read_text().splitlines()]
    if len(rows) != 260 or len({x["id"] for x in rows}) != 260:
        raise ValueError("Collection count or ID mismatch")
    for record in rows:
        if sha(record["path"]) != record["sha256"]:
            raise ValueError("Collection file changed")
    for record in models.values():
        if sha(record["path"]) != record["sha256"]:
            raise ValueError("Saved model changed")
        if len(record["history"]) != 4 or any(x["updates"] != 40 for x in record["history"]):
            raise ValueError("Update count mismatch")
    if len(models) != 10:
        raise ValueError("Model count mismatch")
    checked, max_bound, protected = 0, 0.0, 0
    for i in range(5):
        w, _ = load_checkpoint(plan["teachers"][str(i)]["path"])
        pa = load_model(models[f"{i}/A"]["path"])[0]
        pb = load_model(models[f"{i}/B"]["path"])[0]
        for split in ("train", "validation"):
            d = read_data(root / f"data-{i}-{split}.npz")
            mask, q, truth = d["mask"], d["teacher"], d["actions"]
            n = len(truth)
            if n != (20000 if split == "train" else 2000):
                raise ValueError("Sample count mismatch")
            if not np.array_equal(
                q[np.arange(n), truth], np.max(np.where(mask, q, -np.inf), axis=1)
            ):
                raise ValueError("Teacher target mismatch")
            base, a, b, raw, da, db = diagnostic(
                w, d["boards"], d["paid"], mask, d["base"], d["ties"], pa, pb
            )
            max_bound = max(max_bound, float(np.max(np.abs(db[mask]))))
            if max_bound > 100:
                raise ValueError("Residual outside bound")
            sorted_q = np.sort(np.where(mask, d["base"], -np.inf), axis=1)
            margin = sorted_q[:, -1] - sorted_q[:, -2]
            eligible = (mask.sum(axis=1) >= 2) & (margin > 200)
            if not np.array_equal(base[eligible], b[eligible]):
                raise ValueError("Unique base margin protection failed")
            checked += n
            protected += int(eligible.sum())
            saved = json.loads((root / f"diagnostic-{i}-{split}.json").read_text())
            if (
                saved["total"] != n
                or saved["A"]["changed"] != int((a != base).sum())
                or saved["B"]["changed"] != int((b != base).sum())
                or saved["b_clip_prevented"] != int(((raw != base) & (b == base)).sum())
            ):
                raise ValueError("Saved diagnostic mismatch")
    journal = root / "evaluation.jsonl"
    results = [json.loads(x) for x in journal.read_text().splitlines()]
    events = {x["id"]: x for x in results}
    if len(events) != 4000 or len(results) != len(events):
        raise ValueError("Evaluation count or duplicate ID")
    for i in range(5):
        for j in range(200):
            for c in "ABEF":
                r = events[f"{i}/{j}/{c}"]
                if (
                    r["seed"] != plan["seeds"]["evaluation"] + j
                    or r["condition"] != c
                    or r["model"] != i
                    or r["steps"] != r["summary"]["steps"]
                    or r["over"] == r["truncated"]
                ):
                    raise ValueError("Evaluation identity mismatch")
    if (root / "active.lock").exists():
        raise ValueError("Unexpected active lock")
    result = {
        "teachers_verified": 5,
        "collection_records": len(rows),
        "model_files": len(models),
        "position_checks": checked,
        "base_margin_over_200_protected": protected,
        "max_abs_b": max_bound,
        "evaluation_games": len(results),
        "evaluation_sha256": sha(journal),
        "legacy_source_exception": "pyproject.toml: added Phase 6.10 package only",
        "elapsed_seconds": max(x["elapsed"] for x in results),
        "peak_sampled_rss_bytes": max(x["rss"] for x in results),
        "run_bytes": sum(x.stat().st_size for x in root.rglob("*") if x.is_file()),
    }
    target = Path("artifacts/phase610/verification.json")
    payload = json.dumps(result, indent=2) + "\n"
    if target.exists() and target.read_text() != payload:
        raise ValueError("Existing verification differs")
    if not target.exists():
        target.write_text(payload, encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
