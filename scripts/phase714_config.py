"""Frozen archives and plan shared by the Phase 7.14 stages."""

import json
import subprocess
from pathlib import Path

from learning_2048.afterstate.game import unbinary
from learning_2048.afterstate.value import checksum
from learning_2048.gen2.live_archive import pair
from scripts.phase710_config import frozen, require
from scripts.phase710_experiment import checkpoint_identity
from scripts.phase711_run import RUN as SCALE_RUN
from scripts.phase711_run import registered as scale_registered
from scripts.phase713_run import FROZEN, spec_for
from scripts.phase713_run import RUN as PRIOR_RUN
from scripts.phase713_run import registered as prior_registered

BASE = "25b549751c0fff675695ee6088cb0fffd41126d6"
ROOT = Path("runs/phase714")
ARTIFACTS = Path("artifacts/phase714")
RUN = ROOT / "phase714-paired-target"
PLAN = Path("configs/phase714-plan.json")


def read(path):
    return json.loads(path.read_bytes())


def registered():
    plan, source = frozen(PLAN)
    prior, _ = prior_registered()
    require(plan["baseline"] == BASE and all(plan[k] == prior[k] for k in FROZEN), "Plan differs")
    require(
        len(plan["pairs"]) == 3
        and all(len(p["game_seeds"]) == 500 for p in plan["pairs"])
        and len(plan["evaluation_seeds"]) == 200,
        "Invalid study size",
    )
    for name in ("config", "td", "learning", "stages", "run"):
        file = Path(f"scripts/phase714_{name}.py")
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


def scale_state(name, expected):
    plan, source = scale_registered()
    template = next(p for p in plan["lineages"] if p["id"] == name)
    folder = SCALE_RUN / name
    marker = pair(folder / "milestones", 5000, 0)
    idx = 5000 // plan["checkpoint_games"] - 1
    ref = read(folder / "checkpoints" / f"{idx:05d}-00000.commit")
    row = pair(folder / "checkpoints", idx, 0)
    require(
        row["identity"] == checkpoint_identity(plan, template, source)
        and row["complete_games"] == 5000
        and row["active"] is None
        and marker["checkpoint_sha256"] == ref["sha256"]
        and checksum(unbinary(row["learner"]["online"])) == marker["sha256"] == expected,
        "Archived Phase 7.11 diagnostic model differs",
    )
    return row["learner"]


def condition(template, depth):
    base = template["parents"]["2"]
    return {
        "id": f"phase714-td{depth}-{template['pair']}",
        "game_seeds": template["game_seeds"],
        "parent_sha256": base["checkpoint_sha256"],
        "behavior_depth": 2,
        "td_depth": depth,
        # Immediately replaced by the serialized parent's weights and streams.
        "initialization_seed": 0,
        "exploration_seed": 0,
        "sampling_seed": 0,
    }
