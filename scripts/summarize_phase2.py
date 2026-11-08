"""Audit every operational move against original rules and saved-model inference."""

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from learning_2048_browser.server import verify_upstream
from learning_2048_browser.state import Inference, State, verify_transition
from learning_2048_phase11.legal import legal_actions
from learning_2048_phase14.kernel import choose
from learning_2048_phase14.protocol import sha, write_json


def main():
    root, output = Path("runs/phase2"), Path("artifacts/phase2")
    if output.exists():
        raise FileExistsError("Do not overwrite an existing operational report")
    inventory = json.loads((root / "legacy-inventory.json").read_text())
    if any(sha(p) != checksum for p, checksum in inventory.items()):
        raise AssertionError("Legacy artifact changed")
    reports = []
    for folder in sorted(root.iterdir()):
        if not folder.is_dir() or not (folder / "summary.json").exists():
            continue
        report = json.loads((folder / "summary.json").read_text())
        if report["reason"] == "error":
            reports.append({"session": folder.name, "summary": report, "verified_moves": 0})
            continue
        model = Inference(Path(report["model"]), policy_seed=report["policy_seed"])
        count = 0
        for line in (folder / "events.jsonl").read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if record["event"] != "move":
                continue
            before = State.parse({"schema": 1, **record["before"]})
            after = State.parse({"schema": 1, **record["after"]})
            spawn = verify_transition(before, record["action"], after)
            if spawn != record["spawned"]:
                raise AssertionError("Recorded spawn mismatch")
            q = model.model.action_values(before.board)
            mask = legal_actions(before.board)
            action = int(choose(q, mask, float(model.rng.random())))
            serialized_q = [float(v) if np.isfinite(v) else None for v in q]
            if action != record["action"] or serialized_q != record["q"]:
                raise AssertionError("Saved model inference mismatch")
            count += 1
        if count != sum(r["moves"] for r in report["results"]):
            raise AssertionError("Operational move count mismatch")
        if (
            not report["model_file_unchanged"]
            or not report["weights_unchanged"]
            or not report["server_closed"]
            or report["owned_processes_remaining"]
        ):
            raise AssertionError("Model or process cleanup failed")
        reports.append({"session": folder.name, "summary": report, "verified_moves": count})
    output.mkdir(parents=True)
    summary = {
        "base_commit": "5a36710",
        "upstream": verify_upstream(),
        "sessions": reports,
        "completed_games": sum(len(r["summary"]["results"]) for r in reports),
        "verified_moves": sum(r["verified_moves"] for r in reports),
        "legacy_files_sha256_verified": len(inventory),
        "legacy_artifacts_unchanged": True,
        "final_evaluation_sets_used": False,
        "operational_only": True,
        "retained_session_sha256": {p.as_posix(): sha(p) for p in root.rglob("*") if p.is_file()},
        "browser_source_sha256": {
            p.as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in Path("src/learning_2048_browser").rglob("*")
            if p.is_file() and "__pycache__" not in p.parts
        },
    }
    write_json(output / "browser-report.json", summary)
    shutil.copyfile(root / "final-ui-demo/spectator.png", output / "spectator.png")
    print(
        json.dumps(
            {
                "completed_games": summary["completed_games"],
                "verified_moves": summary["verified_moves"],
                "legacy_files_sha256_verified": len(inventory),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
