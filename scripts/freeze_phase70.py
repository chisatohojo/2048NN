"""Index frozen first-generation reports and controls without running policies."""

import json
from pathlib import Path

from scripts.phase70_support import BASE, ROOT, write_json
from scripts.phase620_guard import digest


def main():
    plan = json.loads(Path("configs/phase618-plan.json").read_text())
    models = []
    for number, entry in enumerate(plan["models"]):
        control = entry["stage1"]
        path = Path(control["path"])
        actual = digest(path)
        if actual != control["sha256"]:
            raise ValueError(f"Frozen control model changed: {path}")
        models.append({"model_id": number, **control, "verified": True})
    reports = sorted(Path("docs").glob("*report.md"))
    plans = sorted(Path("configs").glob("*.json"))
    sources = [
        Path("learning_2048_phase610/expectimax_fast.py"),
        Path("learning_2048_arena/cli.py"),
        Path("pyproject.toml"),
        Path("uv.lock"),
    ]

    def records(paths):
        return [{"path": p.as_posix(), "sha256": digest(p)} for p in paths]

    write_json(
        ROOT / "freeze-index.json",
        {
            "baseline": BASE,
            "control_models": models,
            "source_and_entrypoints": records(sources),
            "original_reports": records(reports),
            "original_config_and_seed_plans": records(plans),
            "seed_ledger": {
                "path": (ROOT / "legacy-seed-ledger.json").as_posix(),
                "sha256": digest(ROOT / "legacy-seed-ledger.json"),
            },
            "phase621_decision": "HOLD; no default policy/model change",
            "legacy_arena": {
                "command": "arena-2048",
                "count": 99,
                "family": "B",
                "mode": "challenge",
                "port": 18745,
                "default_root": "runs/phase5",
            },
            "limits": "Index supplements the complete historical hash manifest. "
            "Legacy UI family B and five fast-2-ply research controls are distinct labels. "
            "No binary model conversion, chmod, checkpoint edit, inference or gameplay.",
        },
    )


if __name__ == "__main__":
    main()
