"""Validate the frozen controls without running any game policy."""

import json
import subprocess

from learning_2048.gen2.evolution import initial_population, new_rng
from learning_2048.gen2.live_archive import pair
from learning_2048.gen2.replay import require
from scripts import phase76_run
from scripts.phase70_support import write_json
from scripts.phase75_analyze import training
from scripts.phase77_run import ARTIFACTS, BASE, committed_plan, intervention_plan
from scripts.phase613r_store import encode, sha


def main():
    plan, commit = committed_plan()
    control, control_commit = phase76_run.committed_plan()
    metadata = json.loads(
        subprocess.check_output(["git", "show", f"{BASE}:artifacts/phase76/completion-audit.json"])
    )
    require(metadata["preregistration_commit"] == control_commit, "Frozen control source mismatch")
    checks = {}
    for matched, tag in plan["pairs"].items():
        root = phase76_run.RUNS / tag
        frozen = pair(root / "study-final", 0, 0)
        prior = phase76_run.lineage_plan(control, tag)
        proposed = intervention_plan(plan, control, matched)
        require(metadata["archive"]["lineages"][tag] == frozen, "Frozen control archive mismatch")
        fields = ("population_size", "step_cap", "evolution_seed", "generation_seeds")
        require(all(prior[k] == proposed[k] for k in fields), "Condition is unmatched")
        genotype = pair(root / "populations", 0, 0)
        rng = new_rng(proposed["evolution_seed"])
        rerendered = [p.record() for p in initial_population(32, rng)]
        require(
            genotype["plan"] == prior
            and genotype["population"] == rerendered
            and genotype["rng"] == rng.bit_generator.state,
            "Frozen initial population or RNG is unmatched",
        )
        print(f"Auditing frozen {tag}", flush=True)
        summary = training(root, prior)
        require(
            frozen["training_sha256"] == summary["training_sha256"]
            and sum(row["games"] for row in summary["generations"]) == 12800
            and summary["transitions_verified"] == 99,
            "Frozen control replay failed",
        )
        checks[matched] = {
            "control_run": tag,
            "training_sha256": summary["training_sha256"],
            "population_0_sha256": sha(encode(genotype["population"])),
            "evolution_rng_0_sha256": sha(encode(genotype["rng"])),
            "schedule_sha256": sha(encode(prior["generation_seeds"])),
        }
    seeds = json.loads((ARTIFACTS / "seed-audit.json").read_bytes())
    write_json(
        ARTIFACTS / "control-audit.json",
        {
            "source_commit": commit,
            "control_source_commit": control_commit,
            "matched_before_training": True,
            "old_training_games_verified": 38400,
            "seed_overlap_only_registered_matches": seeds["independent_overlap"] == 0,
            "pairs": checks,
        },
    )


if __name__ == "__main__":
    main()
