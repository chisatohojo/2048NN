"""Check prior manifests and exact offline-diagnosis reproducibility."""

import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    models = json.loads(Path("artifacts/phase68/trained-manifest.json").read_text())["models"]
    data = json.loads(Path("artifacts/phase68/data-manifest.json").read_text())
    hashes = {}
    for record in models.values():
        if sha(record["path"]) != record["sha256"]:
            raise ValueError("Old residual model changed")
        hashes[record["path"]] = record["sha256"]
    for record in data["datasets"]:
        if sha(record["path"]) != record["sha256"]:
            raise ValueError("Old dataset changed")
        hashes[record["path"]] = record["sha256"]
    for path, digest in data["one_step_files"].items():
        if sha(path) != digest:
            raise ValueError("Old game data changed")
        hashes[path] = digest
    checkpoints = sorted(Path("runs/phase68-main/models").rglob("epoch-*.pt"))
    if len(checkpoints) != 80:
        raise ValueError("Checkpoint count mismatch")
    for path in checkpoints:
        hashes[str(path)] = sha(path)
    original = Path("artifacts/phase69/analysis.json")
    reproduced = Path("runs/phase69-repro-report.json")
    if original.read_bytes() != reproduced.read_bytes():
        raise ValueError("Offline aggregate does not reproduce")
    files = sorted(Path("runs/phase69-analysis").glob("*.npz"))
    if len(files) != 60:
        raise ValueError("Detailed output count mismatch")
    for path in files:
        with (
            np.load(path, allow_pickle=False) as a,
            np.load(Path("runs/phase69-repro") / path.name, allow_pickle=False) as b,
        ):
            if set(a.files) != set(b.files):
                raise ValueError("Detailed output schema mismatch")
            for key in a.files:
                if not np.array_equal(a[key], b[key]):
                    raise ValueError(f"Detailed output mismatch: {path.name}:{key}")
    ledger = Path("runs/phase68-main/evaluation.jsonl")
    previous = json.loads(Path("artifacts/phase68/verification.json").read_text())
    if sha(ledger) != previous["evaluation_sha256"]:
        raise ValueError("Old Phase 6.8 evaluation journal changed")
    hashes[str(ledger)] = sha(ledger)
    result = {
        "residual_models_verified": len(models),
        "datasets_verified": len(data["datasets"]),
        "one_step_data_files_verified": len(data["one_step_files"]),
        "epoch_checkpoint_hashes_recorded": len(checkpoints),
        "checkpoint_caveat": (
            "Individual epoch checkpoint hashes were not registered before Phase 6.9; "
            "current values are recorded, not a baseline comparison."
        ),
        "phase68_evaluation_sha256": sha(ledger),
        "detailed_files_reproduced": len(files),
        "analysis_sha256": sha(original),
        "no_new_game_evaluation_or_learning": True,
        "input_sha256": hashes,
    }
    out = Path("artifacts/phase69/verification.json")
    payload = json.dumps(result, indent=2) + "\n"
    if out.exists() and out.read_text() != payload:
        raise ValueError("Existing verification differs")
    if not out.exists():
        out.write_text(payload, encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "input_sha256"}, indent=2))


if __name__ == "__main__":
    main()
