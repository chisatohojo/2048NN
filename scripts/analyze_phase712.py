"""Phase 7.12 streaming diagnostics for committed Phase 7.11 tapes."""

import gzip
import json
import subprocess
import time
from collections import Counter
from pathlib import Path

import numpy as np

from learning_2048.afterstate.game import unbinary
from learning_2048.afterstate.value import unpack
from learning_2048.gen2.live_archive import layout, pair
from learning_2048_phase61.model import load_checkpoint
from scripts.phase70_support import write_json
from scripts.phase613r_store import sha
from scripts.phase710_experiment import checkpoint_identity, checkpoint_rows
from scripts.phase711_run import registered
from scripts.phase712_replay import OUT, Cohort, Coverage, Sample, replay
from scripts.phase712_values import cluster_interval, reference_summary, sample_records, summaries

PLAN = Path("configs/phase712-plan.json")
REGISTRATION = "898a3ae8413677e4a507f6ff86bb46545275b300"
MILESTONES = (1000, 5000)


def read(path):
    return json.loads(Path(path).read_bytes())


def validate(plan):
    original = json.loads(
        subprocess.check_output(["git", "show", f"{REGISTRATION}:{PLAN.as_posix()}"])
    )
    if original != plan or plan["new_games"] != 0:
        raise ValueError("Preregistered diagnosis differs")
    if sha(Path("artifacts/phase711/results.json").read_bytes()) != plan["archive_evidence_sha256"]:
        raise ValueError("Phase 7.11 evidence changed")
    prior, source = registered()
    root = Path(plan["archive_root"])
    final = pair(root / "final", 0, 0)
    if final["source"] != source or final["train_games"] != plan["training_games"]:
        raise ValueError("Learning archive differs from preregistration")
    expected = dict(plan["controls"])
    for name, milestones in plan["model_hashes"].items():
        for n in MILESTONES:
            for depth in (1, 2):
                expected[f"{name}-{n}-{depth}"] = milestones[str(n)]
    if final["models"] != expected or final["evaluation_games"] != 3600:
        raise ValueError("Evaluation archive differs from preregistration")
    reference = prior["first_generation_controls"][0]
    if sha(Path(reference["path"]).read_bytes()) != plan["controls"]["legacy-0"]:
        raise ValueError("Legacy model 0 differs")
    legacy, _ = load_checkpoint(reference["path"])
    return prior, source, root, legacy


def update_range():
    return {
        "updates": 0,
        "negative_value_min_batches": 0,
        "negative_target_min_batches": 0,
        "all_negative_target_batches": 0,
        "target_negative_elements_lower": 0,
        "target_negative_elements_upper": 0,
        "pooled_target_minimum": None,
    }


def add_updates(stats, updates, batch):
    for row in updates:
        stats["updates"] += 1
        stats["negative_value_min_batches"] += int(row["value"][2] < 0)
        minimum, maximum = row["target"][2:4]
        old = stats["pooled_target_minimum"]
        stats["pooled_target_minimum"] = minimum if old is None else min(old, minimum)
        if minimum < 0:
            all_negative = maximum < 0
            stats["negative_target_min_batches"] += 1
            stats["all_negative_target_batches"] += int(all_negative)
            stats["target_negative_elements_lower"] += batch if all_negative else 1
            stats["target_negative_elements_upper"] += batch if all_negative else batch - 1


def checked_game(record, name, slot, seed):
    if (
        record["schema_version"] != 1
        or record["generation"] != slot
        or record["seed"] != seed
        or record["individual_id"] != name
    ):
        raise ValueError("Saved record seed or identity differs")


def finish(group, cohort, sample, online, targets, legacy, plan, stream):
    rows = list(sample_records(group, sample, online, targets, legacy))
    for row in rows:
        stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
    metrics = summaries(rows, plan, group)
    if legacy is not None:
        milestone = int(group.split("-")[-2])
        metrics["legacy0"] = reference_summary(rows, milestone)
    return {**cohort.export(), "sampling": sample.counts(), **metrics}, rows


def match_pairs(left, right, plan, label):
    if set(left) != set(right):
        raise ValueError("Paired seed keys differ")
    keys = sorted(left)
    return cluster_interval(keys, [right[k] - left[k] for k in keys], plan, label)


def cohort_evaluation(
    root, prior, plan, name, milestone, depth, online, targets, legacy, lookup, stream
):
    group = f"{name}-{milestone}-{depth}"
    folder = root / "evaluation" / group
    seeds = prior["evaluation_seeds"]
    if layout(root / "evaluation", group) != [(slot, 0) for slot in range(len(seeds))]:
        raise ValueError("Missing evaluation records")
    cohort, sample, coverage = Cohort(), Sample(plan), Coverage()
    per_game = {}
    for slot, seed in enumerate(seeds):
        row = pair(folder, slot, 0)
        game = row["game"]
        checked_game(game, group, slot, seed)
        if row["model_sha256"] != plan["model_hashes"][name][str(milestone)]:
            raise ValueError("Evaluation weight differs")
        replayed = replay(game, prior["step_cap"])
        pre, after, scores, _, natural = replayed
        pre_rows, after_rows, codes = cohort.add(pre, after, scores, natural, None)
        sample.add(group, slot, seed, replayed, pre_rows, after_rows)
        coverage.add(after_rows, codes, lookup, plan["low_training_count_max"])
        per_game[seed] = float(np.mean(after_rows[:, 1] >= 3))
    result, rows = finish(group, cohort, sample, online, targets, legacy, plan, stream)
    result["coverage"] = coverage.export()
    if milestone == 5000 and depth == 2:
        natural = [r for r in rows if r["natural"]]
        for n in (2000, 3000, 4000):
            pred = np.array([r["intermediate_afterstate_v"][str(n)] for r in natural])
            err = pred - np.array([r["future"] for r in natural])
            result.setdefault("reference_intermediate", {})[str(n)] = {
                "n": len(pred),
                "mean_bias": float(err.mean()),
                "mae": float(np.abs(err).mean()),
                "negative": int(np.count_nonzero(pred < 0)),
            }
    return result, per_game


def cohort_training(root, prior, source, plan, spec):
    name = spec["id"]
    folder = root / name
    identity = checkpoint_identity(prior, spec, source)
    online = {}
    for n, digest in plan["model_hashes"][name].items():
        model = pair(folder / "milestones", int(n), 0)
        raw = unbinary(model["weights"])
        if (
            model["identity"] != identity
            or sha(raw) != model["sha256"]
            or model["sha256"] != digest
        ):
            raise ValueError("Frozen milestone mismatch")
        online[int(n)] = unpack(raw)
    cohorts = [Cohort() for _ in range(5)]
    samples = [Sample(plan) for _ in range(5)]
    td = [update_range() for _ in range(5)]
    targets, target_hashes = {}, {}
    code_counts = Counter()
    prefix = None
    games = random = 0
    for ref, row in checkpoint_rows(folder, identity):
        complete = row["complete_games"]
        if complete in MILESTONES and complete not in targets and row["active"] is None:
            model = pair(folder / "milestones", complete, 0)
            if model["checkpoint_sha256"] != ref["sha256"]:
                raise ValueError("Target checkpoint differs")
            raw = unbinary(row["learner"]["target"])
            targets[complete] = unpack(raw)
            target_hashes[str(complete)] = sha(raw)
        for record in row["games"]:
            index = games // 1000
            group = f"{name}-train-{(index + 1) * 1000}"
            game = record["game"]
            seed = spec["game_seeds"][games]
            checked_game(game, name, games, seed)
            replayed = replay(game, prior["step_cap"])
            pre, after, scores, _, natural = replayed
            random_delta = record["random_actions"] - random
            if not 0 <= random_delta <= len(after):
                raise ValueError("Recorded exploration count differs")
            random = record["random_actions"]
            pre_rows, after_rows, codes = cohorts[index].add(
                pre, after, scores, natural, random_delta
            )
            samples[index].add(group, games, seed, replayed, pre_rows, after_rows)
            unique, counts = np.unique(codes, return_counts=True)
            code_counts.update(dict(zip(unique.tolist(), counts.tolist(), strict=True)))
            games += 1
            if games == 1000:
                prefix = code_counts.copy()
        if row["updates"]:
            if (complete - len(row["games"])) // 1000 != (complete - 1) // 1000:
                raise ValueError("A checkpoint update block straddles a diagnostic cohort")
            add_updates(td[(complete - 1) // 1000], row["updates"], prior["batch"])
        if complete % 1000 == 0:
            print(name, "replayed training", complete, flush=True)
    if games != 5000 or set(targets) != set(MILESTONES) or prefix is None:
        raise ValueError("Incomplete training archive")
    return cohorts, samples, td, {1000: prefix, 5000: code_counts}, online, targets, target_hashes


def main():
    start = time.monotonic()
    plan = read(PLAN)
    before = read(OUT / "protection-before.json")
    if not before["unchanged"]:
        raise ValueError("Pre-audit not complete")
    prior, source, root, legacy = validate(plan)
    output = {
        "schema_version": 1,
        "input_plan_sha256": sha(PLAN.read_bytes()),
        "protected_before": before["files"],
        "new_learning_games": 0,
        "new_evaluation_games": 0,
        "lines": {},
    }
    with gzip.open(OUT / "positions.jsonl.gz", "xt", encoding="utf-8", newline="\n") as stream:
        for spec in prior["lineages"]:
            name = spec["id"]
            cohorts, samples, td, lookups, online, targets, target_hashes = cohort_training(
                root, prior, source, plan, spec
            )
            evaluations, trainings, comparisons = {}, {}, {}
            for i, (cohort, sample) in enumerate(zip(cohorts, samples, strict=True), 1):
                group = f"{name}-train-{i * 1000}"
                row, _ = finish(group, cohort, sample, online, targets, None, plan, stream)
                trainings[str(i * 1000)] = {**row, "recorded_td": td[i - 1]}
            for milestone in MILESTONES:
                game_pairs = []
                for depth in (1, 2):
                    row, games = cohort_evaluation(
                        root,
                        prior,
                        plan,
                        name,
                        milestone,
                        depth,
                        online,
                        targets,
                        legacy,
                        lookups[milestone],
                        stream,
                    )
                    evaluations[f"{milestone}-{depth}"] = row
                    game_pairs.append(games)
                comparisons[str(milestone)] = match_pairs(
                    *game_pairs, plan, f"{name}:{milestone}:1024"
                )
                print(name, "replayed evaluation", milestone, flush=True)
            output["lines"][name] = {
                "training": trainings,
                "evaluation": evaluations,
                "after_1024_fraction_game_paired_depth2_minus_depth1": comparisons,
                "target_model_hashes": target_hashes,
                "training_signature_counts": {str(k): len(v) for k, v in lookups.items()},
            }
        output["seconds"] = time.monotonic() - start
    output["training_games"] = sum(
        row["games"] for line in output["lines"].values() for row in line["training"].values()
    )
    output["eval_games"] = sum(
        row["games"] for line in output["lines"].values() for row in line["evaluation"].values()
    )
    output["sample_boards"] = sum(
        s["sample_boards"]
        for line in output["lines"].values()
        for kind in ("training", "evaluation")
        for row in line[kind].values()
        for s in row["sampling"]
    )
    if (
        output["training_games"] != plan["training_games"]
        or output["eval_games"] != plan["neural_evaluation_games"]
        or output["sample_boards"] > 17280
    ):
        raise ValueError("Diagnostic cohort or sample count differs")
    write_json(OUT / "diagnosis.json", output)
    write_json(
        OUT / "seed-use.json",
        {
            "schema_version": 1,
            "prior_phase": "7.11",
            "use": "exploratory diagnostic of archived states and realized scores",
            "unseen_confirmatory_eligible": False,
            "seeds": prior["evaluation_seeds"],
            "slots": list(range(plan["eval_slots_per_condition"])),
            "views": [
                f"{name}-{milestone}-{depth}"
                for name in output["lines"]
                for milestone in MILESTONES
                for depth in (1, 2)
            ],
        },
    )


if __name__ == "__main__":
    main()
