"""Frozen archives and plan shared by the Phase 7.15 stages."""

import json
import subprocess
from pathlib import Path

from learning_2048.afterstate.game import unbinary
from learning_2048.afterstate.value import checksum
from learning_2048.gen2.live_archive import pair
from scripts.phase710_config import frozen, require
from scripts.phase710_experiment import checkpoint_identity
from scripts.phase713_run import FROZEN, spec_for
from scripts.phase713_run import RUN as PRIOR_RUN
from scripts.phase713_run import registered as prior_registered

BASE = "d5dbe2d934b3dae59e9dc788a1aca911716e3177"
ROOT = Path("runs/phase715")
ARTIFACTS = Path("artifacts/phase715")
RUN = ROOT / "phase715-paired-target"
PLAN = Path("configs/phase715-plan.json")


def read(path):
    return json.loads(path.read_bytes())


def registered():
    plan, source = frozen(PLAN)
    prior, _ = prior_registered()
    previous = read(Path("configs/phase714-plan.json"))
    audit = read(Path("artifacts/phase714/completion-audit.json"))
    require(
        audit["formal_training_games"] == audit["formal_evaluation_games"] == 0
        and not Path("runs/phase714/phase714-paired-target").exists()
        and all(
            plan[k] == previous[k]
            for k in ("pairs", "evaluation_seeds", "bench_seed", "limits", "projection")
        ),
        "The registered Phase 7.14 formal reservation differs or was consumed",
    )
    require(plan["baseline"] == BASE and all(plan[k] == prior[k] for k in FROZEN), "Plan differs")
    require(
        len(plan["pairs"]) == 3
        and all(len(p["game_seeds"]) == 500 for p in plan["pairs"])
        and len(plan["evaluation_seeds"]) == 200,
        "Invalid study size",
    )
    for name in ("config", "td", "learning", "stages", "run"):
        file = Path(f"scripts/phase715_{name}.py")
        reference = subprocess.check_output(["git", "show", f"{source}:{file.as_posix()}"])
        require(
            reference == file.read_bytes().replace(b"\r\n", b"\n"), f"Frozen code differs: {file}"
        )
    return plan, source


def parent(record):
    plan, source = prior_registered()
    template = next(p for p in plan["pairs"] if p["pair"] == record["name"][-1])
    spec = spec_for(template, int(record["name"].split("-")[1][-1]))
    n = record["checkpoint"]
    folder = PRIOR_RUN / record["name"]
    marker = read(folder / "checkpoints" / f"{n:05d}-00000.commit")
    row = pair(folder / "checkpoints", n, 0)
    weight = pair(folder / "models", 1, 0)
    state = row["learner"]
    raw = unbinary(state["online"])
    selected = pair(PRIOR_RUN / "selected", 0, 0)
    require(
        row["identity"] == checkpoint_identity(plan, spec, source) == weight["identity"]
        and marker["sha256"] == record["checkpoint_sha256"]
        and record["model_sha256"] == weight["sha256"] == checksum(raw)
        and selected["models"][record["name"]] == weight["sha256"]
        and row["complete_games"] == 1000
        and row["active"] is None
        and row["behavior_depth"] == spec["behavior_depth"]
        and state["updates"] > 0
        and state["syncs"] == state["updates"] // plan["sync_every"]
        and state["replay"]["size"] == plan["capacity"],
        "Parent final checkpoint differs",
    )
    return row


def condition(template, depth):
    base = template["parents"]["2"]
    return {
        "id": f"phase715-td{depth}-{template['pair']}",
        "game_seeds": template["game_seeds"],
        "parent_sha256": base["checkpoint_sha256"],
        "behavior_depth": 2,
        "td_depth": depth,
        # Immediately replaced by the serialized parent's weights and streams.
        "initialization_seed": 0,
        "exploration_seed": 0,
        "sampling_seed": 0,
    }
