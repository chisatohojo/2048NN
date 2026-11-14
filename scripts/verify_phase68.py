"""Verify registered inputs and complete Phase 6.8 records without replay."""

import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import torch

from learning_2048_phase14.kernel import choose
from learning_2048_phase66.kernel import student_values
from learning_2048_phase66.student import Student, load_model


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_frozen_manifest(path, commit, current):
    frozen = json.loads(subprocess.check_output(["git", "show", f"{commit}:{path}"]))
    if frozen != current:
        raise ValueError(f"Frozen manifest changed: {path}")


def verify_frozen_pyproject(expected_digest, current, packages=None):
    """Verify frozen bytes and only explicitly committed package additions."""
    commit = "38799c698f25019bf3e1e42624082610f2ff860c"
    frozen_plan = json.loads(
        subprocess.check_output(["git", "show", f"{commit}:configs/phase68-plan.json"])
    )
    if frozen_plan["source_sha256"]["pyproject.toml"] != expected_digest:
        raise ValueError("Phase 6.8 frozen manifest differs")
    frozen = subprocess.check_output(["git", "show", f"{commit}:pyproject.toml"])
    # The preregistration was made on Windows; its worktree used CRLF.
    if hashlib.sha256(frozen.replace(b"\n", b"\r\n")).hexdigest() != expected_digest:
        raise ValueError("Phase 6.8 frozen pyproject hash differs")
    if packages is None:
        registry_path = "configs/phase68-package-compatibility.json"
        registry = json.loads(Path(registry_path).read_text(encoding="utf-8"))
        verify_frozen_manifest(registry_path, "HEAD", registry)
        if registry.get("schema") != "phase68-packages-v1":
            raise ValueError("Invalid package registry schema")
        packages = registry.get("packages")
    if (
        not isinstance(packages, list)
        or not packages
        or packages[0] != "learning_2048_phase610"
        or len(set(packages)) != len(packages)
        or any(
            not isinstance(x, str) or not re.fullmatch(r"learning_2048_[a-z0-9_]+", x)
            for x in packages
        )
    ):
        raise ValueError("Invalid approved package list")
    frozen_anchor = '"learning_2048_phase67", "learning_2048_phase68"]'
    current_anchor = frozen_anchor[:-1] + "".join(f', "{p}"' for p in packages) + "]"
    if frozen.decode("utf-8").count(frozen_anchor) != 1 or current != frozen.decode(
        "utf-8"
    ).replace(frozen_anchor, current_anchor, 1):
        raise ValueError("Current pyproject differs beyond the registered package addition")


def main():
    torch.set_num_threads(1)
    root = Path("runs/phase68-main")
    plan = json.loads(Path("configs/phase68-plan.json").read_text())
    data = json.loads(Path("artifacts/phase68/data-manifest.json").read_text())
    models = json.loads(Path("artifacts/phase68/trained-manifest.json").read_text())
    verify_frozen_manifest(
        "configs/phase68-plan.json", "38799c698f25019bf3e1e42624082610f2ff860c", plan
    )
    verify_frozen_manifest(
        "artifacts/phase68/data-manifest.json", "18e5641b96ace5f8d53f8cce25d425152307cb68", data
    )
    verify_frozen_manifest(
        "artifacts/phase68/trained-manifest.json",
        "9a93f39f3cebffb65467b0220279b54b63a6e5e2",
        models,
    )
    for path, digest in plan["source_sha256"].items():
        if path == "pyproject.toml" and sha(path) != digest:
            verify_frozen_pyproject(digest, Path(path).read_text(encoding="utf-8"))
        elif sha(path) != digest:
            raise ValueError(f"Registered source changed: {path}")
    for path, digest in data["one_step_files"].items():
        if sha(path) != digest:
            raise ValueError("One-step game changed")
    if len(data["one_step_files"]) != 200 or len(data["datasets"]) != 15:
        raise ValueError("Unexpected data count")
    states = 0
    for record in data["datasets"]:
        if sha(record["path"]) != record["sha256"]:
            raise ValueError("Dataset changed")
        with np.load(record["path"], allow_pickle=False) as f:
            mask, q, a = f["mask"], f["teacher"], f["actions"]
            n = len(a)
            if (
                n != record["states"]
                or n != record["teacher_evaluations"]
                or not mask[np.arange(n), a].all()
                or not np.isfinite(q[mask]).all()
                or not np.array_equal(
                    q[np.arange(n), a], np.max(np.where(mask, q, -np.inf), axis=1)
                )
            ):
                raise ValueError("Invalid dataset labels")
            states += n
    mismatches, comparisons, max_error = 0, 0, 0.0
    for key, record in models["models"].items():
        if sha(record["path"]) != record["sha256"]:
            raise ValueError("Residual model changed")
        if len(record["history"]) != 4 or any(h["updates"] != 40 for h in record["history"]):
            raise ValueError("Unequal update count")
        parameters, metadata = load_model(record["path"])
        if metadata != record["metadata"]:
            raise ValueError("Residual provenance mismatch")
        model = Student()
        with torch.no_grad():
            for j, layer in enumerate((0, 2, 4)):
                model.layers[layer].weight.copy_(torch.from_numpy(parameters[j * 2]))
                model.layers[layer].bias.copy_(torch.from_numpy(parameters[j * 2 + 1]))
        i = int(key.split("/")[0])
        with np.load(root / f"dataset-{i}-validation.npz", allow_pickle=False) as f:
            boards, paid, mask, base, ties = (
                f[k][:200] for k in ("boards", "paid", "mask", "base", "ties")
            )
            with torch.no_grad():
                output = model(
                    torch.from_numpy(boards), torch.from_numpy(paid), torch.from_numpy(mask)
                ).numpy()
            for j in range(len(boards)):
                delta = student_values(boards[j], paid[j], mask[j], *parameters)
                max_error = max(
                    max_error, float(np.max(np.abs(delta[mask[j]] - output[j, mask[j]])))
                )
                a = np.where(mask[j], base[j] + 1024 * output[j], -np.inf)
                b = np.where(mask[j], base[j] + 1024 * delta, -np.inf)
                mismatches += int(choose(a, mask[j], ties[j]) != choose(b, mask[j], ties[j]))
                comparisons += 1
    if len(models["models"]) != 20 or mismatches:
        raise ValueError("Model count or CPU inference mismatch")
    journal = root / "evaluation.jsonl"
    rows = [json.loads(x) for x in journal.read_text().splitlines()]
    events = {r["id"]: r for r in rows}
    if len(events) != 6000 or len(rows) != len(events):
        raise ValueError("Unexpected evaluation ledger")
    for i in range(5):
        for j in range(200):
            for c in "ABCDEF":
                row = events[f"{i}/{j}/{c}"]
                if (
                    row["model"] != i
                    or row["seed"] != plan["evaluation_seed_start"] + j
                    or row["condition"] != c
                    or row["over"] == row["truncated"]
                    or row["steps"] != row["summary"]["steps"]
                    or not 0 < row["steps"] <= 4000
                ):
                    raise ValueError("Evaluation row mismatch")
    if (root / "active.lock").exists():
        raise ValueError("Active lock remains")
    result = {
        "source_files": len(plan["source_sha256"]),
        "one_step_games": len(data["one_step_files"]),
        "labeled_states": states,
        "models": len(models["models"]),
        "updates_per_model": 160,
        "cpu_decisions_compared": comparisons,
        "cpu_decision_mismatches": mismatches,
        "max_normalized_delta_error": max_error,
        "evaluation_games": len(rows),
        "evaluation_sha256": sha(journal),
        "run_bytes": sum(p.stat().st_size for p in root.rglob("*") if p.is_file()),
        "peak_event_rss_bytes": max(r["rss"] for r in rows),
        "elapsed_seconds": max(r["elapsed"] for r in rows),
    }
    out = Path("artifacts/phase68/verification.json")
    payload = json.dumps(result, indent=2) + "\n"
    if out.exists() and out.read_text() != payload:
        raise ValueError("Previous verification differs")
    if not out.exists():
        out.write_text(payload, encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
