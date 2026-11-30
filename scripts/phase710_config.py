"""Registered inputs, read-only controls and persistent runtime limits."""

import json
import subprocess
import time
from pathlib import Path

import psutil

from learning_2048.afterstate.game import genetic, legacy
from learning_2048.afterstate.search import SCALE
from learning_2048.afterstate.value import MAX_VALUE, PARAMETERS, WIDTHS
from learning_2048.gen2.evolution import Individual
from learning_2048.gen2.live_archive import pair
from learning_2048_phase61.model import load_checkpoint
from scripts.phase78_guard import bytes_used
from scripts.phase613r_store import encode, sha

BASE = "403a018923d945d98817b3a85d131fc035b59b80"
ROOT = Path("runs/phase710")
ARTIFACTS = Path("artifacts/phase710")
PLAN = Path("configs/phase710-plan.json")
SOURCE_LOCK = Path("configs/phase710-source.json")
RUN = ROOT / "phase710-afterstate-td"
TECH = ROOT / "technical"


def require(value, message):
    if not value:
        raise RuntimeError(message)


def source_sha(path):
    return sha(path.read_bytes().replace(b"\r\n", b"\n"))


def frozen(path):
    commit = subprocess.check_output(
        ["git", "log", "-1", "--format=%H", "--", path.as_posix()], text=True
    ).strip()
    raw = subprocess.check_output(["git", "show", f"{commit}:{path.as_posix()}"])
    content = json.loads(path.read_bytes())
    require(json.loads(raw) == content, f"Working file differs from fixed registration: {path}")
    return content, commit


def load_plan():
    plan, _ = frozen(PLAN)
    require(
        plan["baseline"] == BASE
        and plan["network"] == list(WIDTHS)
        and plan["parameters"] == PARAMETERS
        and plan["reward_scale"] == SCALE
        and plan["potential_bound"] == MAX_VALUE
        and len(plan["lineages"]) == 3
        and all(len(lineage["game_seeds"]) == 1000 for lineage in plan["lineages"])
        and len(plan["evaluation_seeds"]) == 200,
        "Invalid fixed study profile",
    )
    for name, checksum in plan["reference_source_sha256"].items():
        require(source_sha(Path(name)) == checksum, f"Reference source changed: {name}")
    return plan


def certified_sources(plan):
    bundle, commit = frozen(SOURCE_LOCK)
    require(bundle["plan_sha256"] == sha(encode(plan)), "Implementation lock and plan differ")
    for name, checksum in bundle["source_sha256"].items():
        require(source_sha(Path(name)) == checksum, f"Registered implementation changed: {name}")
        raw = subprocess.check_output(["git", "show", f"{commit}:{name}"])
        require(sha(raw.replace(b"\r\n", b"\n")) == checksum, f"Source commit mismatch: {name}")
    return commit


def controls(plan):
    spec = plan["ga"]
    folder = Path(spec["root"])
    checkpoint = pair(folder / "populations", spec["generation"], 0)
    frozen_champions = pair(folder / "champions", 0, 0)
    require(
        frozen_champions["champions"][-1] == {k: v for k, v in spec.items() if k != "root"},
        "Frozen GA representative selection changed",
    )
    [member] = [p for p in checkpoint["population"] if p["id"] == spec["individual_id"]]
    require(member["sha256"] == spec["sha256"], "Frozen GA genome changed")
    ga = Individual.restore(member)
    yield "ga-899", genetic(ga.genome), spec["sha256"]
    for i, model in enumerate(plan["first_generation_controls"]):
        path = Path(model["path"])
        require(sha(path.read_bytes()) == model["sha256"], "Frozen first-generation model changed")
        weights, _ = load_checkpoint(path)
        weights.flags.writeable = False
        yield f"legacy-{i}", legacy(weights), model["sha256"]


class StopRequested(RuntimeError):
    """A controlled stop at a game or training-update boundary."""


class Budget:
    def __init__(self, plan, epoch, prior_seconds=0):
        self.limits = plan["limits"]
        self.epoch = epoch
        self.prior = prior_seconds
        self.phase = json.loads((ARTIFACTS / "session.json").read_bytes())["start_epoch"]
        self.process = psutil.Process()
        self.peak = self.last_size = 0
        self.interrupted = False
        self.stage = "tech"

    def interrupt(self, *_args):
        self.interrupted = True

    @property
    def elapsed(self):
        return self.prior + time.time() - self.epoch

    def __call__(self):
        now = time.time()
        if self.interrupted:
            raise StopRequested("User interrupt")
        if self.elapsed >= self.limits[f"{self.stage}_soft"]:
            raise StopRequested(f"Cumulative {self.stage} limit")
        if now - self.phase >= self.limits["whole_soft"]:
            raise StopRequested("Phase limit")
        self.peak = max(self.peak, self.process.memory_info().rss)
        if self.peak >= self.limits["rss_soft"]:
            raise StopRequested("Python RSS limit")
        if now - self.last_size >= 10:
            if bytes_used(ROOT, ARTIFACTS) >= self.limits["artifact_soft"]:
                raise StopRequested("New artifact size limit")
            self.last_size = now
