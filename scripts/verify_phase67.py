"""Verify the saved study ledger and protected historical artifacts, without replay."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path("runs/phase67-main")
OUT = Path("artifacts/phase67/verification.json")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    plan = json.loads(Path("configs/phase67-preregistration.json").read_text(encoding="utf-8"))
    old_models = json.loads(Path("configs/phase4-preregistration.json").read_text())["models"]
    protected = 0
    for model in old_models.values():
        if sha(model["path"]) != model["file_sha256"]:
            raise ValueError("Phase 4 model hash mismatch")
        protected += 1
    for phase, suffix, report in (
        ("6", "002000", "artifacts/phase6/analysis.json"),
        ("61", "003000", "artifacts/phase61/analysis-v2.json"),
        ("62", "1000000", "artifacts/phase62/analysis.json"),
        ("63", "1000000", "artifacts/phase63/analysis.json"),
    ):
        training = json.loads(Path(report).read_text())["training"]
        for key, record in training.items():
            model, condition = key.split("/")
            path = f"runs/phase{phase}-main/model-{model}/{condition}/checkpoint-{suffix}.npz"
            if sha(path) != record["checkpoint_sha256"]:
                raise ValueError(f"Historical model hash mismatch: {path}")
            protected += 1
    if protected != 85:
        raise ValueError("Unexpected historical model count")
    prior = json.loads(Path("artifacts/phase65/analysis.json").read_text())
    for path, digest in prior["raw_sha256"].items():
        if sha(path) != digest:
            raise ValueError("Phase 6.5 evaluation log changed")
    previous_journal = Path("runs/phase66-main/events.jsonl")
    if sha(previous_journal) != plan["phase66_journal_sha256"]:
        raise ValueError("Phase 6.6 event log changed")
    old_rows = [json.loads(line) for line in previous_journal.read_text().splitlines()]
    traces = sorted((r for r in old_rows if r["phase"] == "data"), key=lambda r: r["id"])
    if len(traces) != 500 or any(sha(r["path"]) != r["sha256"] for r in traces):
        raise ValueError("Phase 6.6 teacher data changed")
    for category in ("teachers", "students", "untrained", "phase66_checkpoints"):
        for value in plan[category].values():
            if sha(value["path"]) != value["sha256"]:
                raise ValueError("Registered input changed")

    journal = ROOT / "events.jsonl"
    rows = [json.loads(line) for line in journal.read_text().splitlines()]
    events = {row["id"]: row for row in rows}
    if len(events) != len(rows):
        raise ValueError("Duplicate event IDs")
    counts = Counter(r["phase"] for r in rows)
    if counts != {
        "teacher-validation": 200,
        "diagnostic": 50,
        "dagger-data": 200,
        "dagger-train": 10,
        "evaluation": 5000,
    }:
        raise ValueError("Event counts differ from registered design")
    for j in range(200):
        for model in range(5):
            for condition in "ABCDU":
                row = events[f"evaluation/{j}/{model}/{condition}"]
                if (
                    row["seed"] != plan["evaluation"]["seed_start"] + j
                    or row["condition"] != condition
                    or row["model"] != model
                    or row["game_over"] == row["truncated"]
                    or row["summary"]["steps"] != row["steps"]
                    or not 0 < row["steps"] <= 4000
                ):
                    raise ValueError("Evaluation record mismatch")
                for tile in (2048, 4096, 8192):
                    if (row[f"first{tile}"] > 0) != (row["max_tile"] >= tile):
                        raise ValueError("Milestone mismatch")
    saved_moves = 0
    for row in rows:
        if row["phase"] in ("diagnostic", "dagger-data", "dagger-train"):
            if sha(row["path"]) != row["sha256"]:
                raise ValueError("Study artifact hash mismatch")
        if row["phase"] in ("diagnostic", "dagger-data"):
            with np.load(row["path"], allow_pickle=False) as f:
                mask, labels, actual, values = (
                    f["mask"], f["actions"], f["student_actions"], f["teacher_values"]
                )
                n = len(labels)
                index = np.arange(n)
                if (
                    n != row["steps"]
                    or not mask[index, labels].all()
                    or not mask[index, actual].all()
                    or not np.isfinite(values[mask]).all()
                    or not np.array_equal(
                        values[index, labels], np.max(np.where(mask, values, -np.inf), axis=1)
                    )
                ):
                    raise ValueError("Teacher label or legal action mismatch")
                saved_moves += n
    if (ROOT / "active.lock").exists() or (ROOT / "unfinished.json").exists():
        raise ValueError("Unresolved run state")
    result = {
        "historical_models_verified": protected,
        "phase65_logs_verified": len(prior["raw_sha256"]),
        "phase66_data_files_verified": len(traces),
        "phase66_journal_sha256": sha(previous_journal),
        "study_event_counts": counts,
        "saved_student_moves_verified": saved_moves,
        "study_journal_sha256": sha(journal),
        "study_bytes": sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file()),
        "peak_rss_bytes": max(r["rss_bytes"] for r in rows),
        "elapsed_seconds": max(r["elapsed"] for r in rows),
    }
    payload = json.dumps(result, indent=2) + "\n"
    if OUT.exists() and OUT.read_text() != payload:
        raise ValueError("Existing verification differs")
    if not OUT.exists():
        OUT.write_text(payload, encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
