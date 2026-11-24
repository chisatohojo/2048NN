"""Replay committed actions, audit every checkpoint, then analyze all paired games."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
from numba import njit

from learning_2048_phase6.kernel import candidates
from learning_2048_phase14.kernel import spawn
from learning_2048_phase61.model import load_checkpoint
from scripts.analyze_phase68_portable import StudentT as student_t
from scripts.experiment_phase613 import rng_state
from scripts.phase613_core import initial, streams
from scripts.phase621_policy import decision
from scripts.phase621_runner import board_stats, iter_chains, root_diagnostic, verify_inputs
from scripts.phase621_support import ROOT, RUN, check_budget, digest, write_json

METRICS = (
    "win8192",
    "natural_within500",
    "post_moves",
    "crowded_fraction",
    "ever_crowded",
    "mean_empty",
    "mean_legal",
    "corner_fraction",
    "score",
    "win16384",
    "natural_end",
)


@njit(cache=True)
def replay_checked(weights, board, score, paid, start, actions, chance, ties, condition_b):
    n = len(actions)
    boards = np.empty((n + 1, 16), np.int8)
    scores = np.empty(n + 1, np.int64)
    stats = np.empty((n + 1, 3), np.int64)
    nodes = np.zeros(n, np.int64)
    boards[0], scores[0] = board, score
    empty, legal, corner, _ = board_stats(board)
    stats[0] = np.array([empty, legal, corner])
    for j in range(n):
        a, _, mask, count = decision(weights, boards[j], paid, ties[start + j], condition_b)
        if a != actions[j] or a < 0 or not mask[a]:
            raise ValueError("Saved action differs from frozen policy and tie uniform")
        after, gain, _ = candidates(boards[j])
        scores[j + 1] = scores[j] + gain[a]
        paid = paid or np.max(after[a]) >= 11
        boards[j + 1] = spawn(after[a], chance[start + j + 2, 0], chance[start + j + 2, 1])
        empty, legal, corner, _ = board_stats(boards[j + 1])
        stats[j + 1] = np.array([empty, legal, corner])
        nodes[j] = count
    return boards, scores, stats, nodes


def chains(root):
    group, last = [], -1
    for ref, row in iter_chains(root):
        if ref["index"] != last:
            if group:
                yield last, group
            last, group = ref["index"], []
        group.append(row)
    if group:
        yield last, group


def check_game(saved, replayed, full_actions, start, seed, branch=False):
    b, s, f, nodes = replayed
    n = len(saved["actions"])
    if (
        n > len(full_actions)
        or saved["actions"] != full_actions[:n]
        or saved["start"] != start
        or saved["board"] != b[n].tolist()
        or saved["score"] != int(s[n])
        or saved["empty"] != f[1 : n + 1, 0].tolist()
        or saved["ranks"] != b[1 : n + 1].max(axis=1).tolist()
        or saved["nodes"] != int(nodes[:n].sum())
        or saved["paid"] != bool(b[: n + 1].max() >= 11)
        or saved["over"] != bool(f[n, 1] == 0)
    ):
        raise ValueError("Checkpoint action/board/score/rank/empty/nodes/terminal mismatch")
    if branch:
        if (
            saved["observed_empty"] != f[: n + 1, 0].tolist()
            or saved["legal"] != f[: n + 1, 1].tolist()
            or saved["corner"] != f[: n + 1, 2].tolist()
            or saved["scores"] != s[1 : n + 1].tolist()
            or len(saved["inference_ns"]) != n
            or any(v <= 0 for v in saved["inference_ns"])
        ):
            raise ValueError("Recorded branch measurements differ")
        if saved["end_rng"]["chance"] != rng_state(seed, 2 * (start + n + 2)) or saved["end_rng"][
            "ties"
        ] != rng_state(seed + 2**40, start + n):
            raise ValueError("Recorded end/checkpoint RNG mismatch")
        reason = "natural" if saved["over"] else "limit" if start + n == 12000 else "checkpoint"
        if saved["end_reason"] != reason:
            raise ValueError("End reason differs")


def summarize_values(values):
    a = np.asarray(values, dtype=float)
    if not len(a):
        return {"n": 0}
    return {
        "n": len(a),
        "mean": float(a.mean()),
        "sd": float(a.std(ddof=1)) if len(a) > 1 else None,
        "min": float(a.min()),
        "q1": float(np.quantile(a, 0.25)),
        "median": float(np.median(a)),
        "q3": float(np.quantile(a, 0.75)),
        "p95": float(np.quantile(a, 0.95)),
        "max": float(a.max()),
    }


def clean_diag(diag):
    # Wall-clock measurements must not be compared as deterministic policy values.
    return {k: v for k, v in diag.items() if k != "conditions"} | {
        "conditions": {
            label: {k: v for k, v in values.items() if k != "inference_ns"}
            for label, values in diag["conditions"].items()
        }
    }


def analyze(plan, root, output_prefix=""):
    verify_inputs(plan)
    weights = [load_checkpoint(m["path"])[0] for m in plan["models"]]
    model_hashes = [hashlib.sha256(w.tobytes()).hexdigest() for w in weights]
    for w in weights:
        w.flags.writeable = False
    nseeds = plan["seed_count"]
    arrival = np.zeros((nseeds, 5), np.int64)
    matrix = np.zeros((nseeds, 5, 2, len(METRICS)))
    times = {label: [] for label in ("A", "B")}
    games, first_diagnostics, examples = [], [], []
    counters = {
        "games": 0,
        "checkpoints": 0,
        "prefix_moves": 0,
        "branch_moves": 0,
        "changed_samples": {"A": 0, "B": 0},
        "sampled_states": {"A": 0, "B": 0},
    }
    reach2048 = 0
    totals = {
        label: {
            "observations": 0,
            "empty": 0,
            "crowded": 0,
            "legal": 0,
            "corner": 0,
            "normal_score": 0,
            "final_max_hist": {},
            "first8192_moves": [],
            "first8192_total_moves": [],
            "truncated_max_hist": {},
        }
        for label in ("A", "B")
    }
    canonical = hashlib.sha256()
    for n, group in chains(root / "records"):
        state = group[-1]
        j, i = divmod(n, 5)
        seed = plan["seed_start"] + j
        if not state["complete"]:
            raise ValueError("Analysis requires all evaluation games complete")
        chance, ties = streams(seed)
        for row in group:
            if (
                row["id"] != f"{j}/{i}"
                or row["model"] != i
                or row["seed"] != seed
                or row["model_sha256"] != plan["models"][i]["sha256"]
            ):
                raise ValueError("Checkpoint game/seed/model identity mismatch")
            cursor = row["checkpoint_rng"]["step"]
            current = row[row["stage"]]
            if (
                cursor != current["start"] + len(current["actions"])
                or row["checkpoint_rng"]["chance"] != rng_state(seed, 2 * (cursor + 2))
                or row["checkpoint_rng"]["ties"] != rng_state(seed + 2**40, cursor)
            ):
                raise ValueError("Checkpoint RNG cursor mismatch")
        p = state["prefix"]
        # Replay A's common prefix using B's actual-root gate, proving pre-4096 identity.
        pr = replay_checked(
            weights[i],
            initial(chance),
            0,
            False,
            0,
            np.array(p["actions"], np.int8),
            chance,
            ties,
            True,
        )
        for row in group:
            check_game(row["prefix"], pr, p["actions"], 0, seed)
        if p["reached"] != bool(pr[0][-1].max() >= 12) or np.any(pr[0][:-1] >= 12):
            raise ValueError("First-4096 checkpoint not first arrival")
        counters["games"] += 1
        counters["checkpoints"] += len(group)
        counters["prefix_moves"] += len(p["actions"])
        reach2048 += int(any(r >= 11 for r in p["ranks"]))
        canonical.update(json.dumps(state, sort_keys=True, separators=(",", ":")).encode())
        compact = {
            "id": state["id"],
            "seed": seed,
            "model": i,
            "arrived": p["reached"],
            "prefix_steps": len(p["actions"]),
            "prefix_score": p["score"],
            "branches": {},
        }
        if not p["reached"]:
            for label in ("A", "B"):
                totals[label]["normal_score"] += p["score"]
            games.append(compact)
            continue
        arrival[j, i] = 1
        step = len(p["actions"])
        a = state["arrival"]
        if (
            a["board"] != p["board"]
            or a["score"] != p["score"]
            or a["step"] != step
            or a["chance_rng"] != rng_state(seed, 2 * (step + 2))
            or a["tie_rng"] != rng_state(seed + 2**40, step)
            or a["paid"] != p["paid"]
        ):
            raise ValueError("Paired arrival identity mismatch")
        if state["first_decision"] is not None:
            expected = root_diagnostic(weights[i], pr[0][-1], p["paid"], ties[step])
            if clean_diag(expected) != clean_diag(state["first_decision"]):
                raise ValueError("First decision diagnostic mismatch")
            first_diagnostics.append(
                {
                    "id": state["id"],
                    "seed": seed,
                    "model": i,
                    "step": step,
                    "score": p["score"],
                    **state["first_decision"],
                }
            )
        for k, label in enumerate(("A", "B")):
            branch = state[label]
            replayed = replay_checked(
                weights[i],
                pr[0][-1],
                p["score"],
                p["paid"],
                step,
                np.array(branch["actions"], np.int8),
                chance,
                ties,
                label == "B",
            )
            for row in group:
                if label in row:
                    check_game(row[label], replayed, branch["actions"], step, seed, branch=True)
            b, scores, f, nodes = replayed
            moves = len(branch["actions"])
            maximum = int(b.max())
            first = np.flatnonzero(b.max(axis=1) >= 13)
            first8192 = int(first[0]) if len(first) else None
            metric = {
                "win8192": int(first8192 is not None),
                "natural_within500": int(branch["over"] and moves <= 500),
                "post_moves": moves,
                "crowded_fraction": float((f[:, 0] <= 2).mean()),
                "ever_crowded": int(np.any(f[:, 0] <= 2)),
                "mean_empty": float(f[:, 0].mean()),
                "mean_legal": float(f[:, 1].mean()),
                "corner_fraction": float(f[:, 2].mean()),
                "score": branch["score"],
                "win16384": int(maximum >= 14),
                "natural_end": int(branch["over"]),
            }
            matrix[j, i, k] = [metric[name] for name in METRICS]
            compact["branches"][label] = {
                **metric,
                "first8192_moves": first8192,
                "final_max_tile": 1 << maximum,
                "observations": len(f),
                "inference_mean_ms": float(np.mean(branch["inference_ns"])) / 1e6
                if moves
                else None,
            }
            times[label].append(np.array(branch["inference_ns"], np.int64))
            counters["branch_moves"] += moves
            total = totals[label]
            total["observations"] += len(f)
            total["empty"] += int(f[:, 0].sum())
            total["crowded"] += int((f[:, 0] <= 2).sum())
            total["legal"] += int(f[:, 1].sum())
            total["corner"] += int(f[:, 2].sum())
            total["normal_score"] += branch["score"]
            key = str(1 << maximum)
            histogram = total["final_max_hist"] if branch["over"] else total["truncated_max_hist"]
            histogram[key] = histogram.get(key, 0) + 1
            if first8192 is not None:
                total["first8192_moves"].append(first8192)
                total["first8192_total_moves"].append(step + first8192)
            for sample in branch["same_board_samples"]:
                r = sample["relative_step"]
                expected = root_diagnostic(weights[i], b[r], p["paid"], ties[step + r])
                observed = {
                    key: value
                    for key, value in sample.items()
                    if key not in ("relative_step", "absolute_step", "score")
                }
                if clean_diag(expected) != clean_diag(observed) or sample["score"] != int(
                    scores[r]
                ):
                    raise ValueError("Visited-board same-state diagnostic differs")
                counters["sampled_states"][label] += 1
                counters["changed_samples"][label] += sample["changed"]
                if sample["changed"] and sum(e["trajectory"] == label for e in examples) < 5:
                    examples.append(
                        {
                            "id": state["id"],
                            "seed": seed,
                            "model": i,
                            "model_sha256": plan["models"][i]["sha256"],
                            "trajectory": label,
                            **sample,
                            "final_result": metric,
                        }
                    )
        games.append(compact)
        if n % 200 == 0:
            check_budget()
            print(f"audited games={n + 1}", flush=True)
    if counters["games"] != nseeds * 5:
        raise ValueError("Incomplete normal-start denominator")
    if any(
        hashlib.sha256(w.tobytes()).hexdigest() != expected
        for w, expected in zip(weights, model_hashes, strict=True)
    ):
        raise ValueError("Weights changed during read-only analysis")
    draws = np.random.default_rng(plan["bootstrap_seed"]).integers(nseeds, size=(5000, nseeds))
    conditions = {}
    comparisons = {}
    arrivals = int(arrival.sum())
    model_arrivals = arrival.sum(axis=0)
    for k, label in enumerate(("A", "B")):
        a = matrix[:, :, k][arrival == 1]
        ns = np.concatenate(times[label])
        total = totals[label]
        conditions[label] = {
            "game_unit_distributions": {
                name: summarize_values(a[:, m]) for m, name in enumerate(METRICS)
            },
            "wins8192": int(a[:, 0].sum()),
            "conditional8192": float(a[:, 0].mean()),
            "unconditional8192": float(a[:, 0].sum() / nseeds / 5),
            "reach2048": reach2048,
            "reach4096": arrivals,
            "natural_within500_count": int(a[:, 1].sum()),
            "observations": total["observations"],
            "board_weighted": {
                "mean_empty": total["empty"] / total["observations"],
                "crowded_fraction": total["crowded"] / total["observations"],
                "mean_legal": total["legal"] / total["observations"],
                "corner_fraction": total["corner"] / total["observations"],
            },
            "normal_start_mean_score": total["normal_score"] / (nseeds * 5),
            "inference": {
                "count": len(ns),
                "mean_ms": float(ns.mean() / 1e6),
                "p95_ms": float(np.quantile(ns, 0.95) / 1e6),
                "warm_jit": True,
                "scope": "actual visited root search+choose calls; "
                "excludes diagnostics/checkpoint I/O",
            },
            "natural_final_max_hist": total["final_max_hist"],
            "truncated_final_max_hist": total["truncated_max_hist"],
            "natural_end_count": int(a[:, METRICS.index("natural_end")].sum()),
            "truncated_count": int(len(a) - a[:, METRICS.index("natural_end")].sum()),
            "first8192_post_moves": summarize_values(total["first8192_moves"]),
            "first8192_total_moves": summarize_values(total["first8192_total_moves"]),
        }
    diff = matrix[:, :, 1] - matrix[:, :, 0]
    for m, name in enumerate(METRICS):
        per_model = diff[:, :, m].sum(axis=0) / model_arrivals
        mean = float(per_model.mean())
        width = float(student_t.ppf(0.975, 4) * per_model.std(ddof=1) / math.sqrt(5))
        block_sums = diff[:, :, m].sum(axis=1)
        rates = block_sums[draws].sum(axis=1) / arrival.sum(axis=1)[draws].sum(axis=1)
        comparisons[name] = {
            "pooled_game_paired_difference": float(diff[:, :, m].sum() / arrivals),
            "per_model": per_model.tolist(),
            "unweighted_model_mean_difference": mean,
            "five_model_t95": [mean - width, mean + width],
            "common_seed_cluster95": np.quantile(rates, [0.025, 0.975]).tolist(),
        }
    wins_a, wins_b = matrix[:, :, 0, 0], matrix[:, :, 1, 0]
    cells = {
        "both": int(((wins_a == 1) & (wins_b == 1)).sum()),
        "A_only": int(((wins_a == 1) & (wins_b == 0)).sum()),
        "B_only": int(((wins_a == 0) & (wins_b == 1)).sum()),
        "neither": int(((wins_a == 0) & (wins_b == 0) & (arrival == 1)).sum()),
    }
    model_stats = [
        {
            "model": i,
            "arrivals": int(model_arrivals[i]),
            "A_wins": int(wins_a[:, i].sum()),
            "B_wins": int(wins_b[:, i].sum()),
            "both": int(((wins_a[:, i] == 1) & (wins_b[:, i] == 1)).sum()),
        }
        for i in range(5)
    ]
    usable_first = [r for r in first_diagnostics if any(r["legal"])]
    first_stats = {
        "count": len(usable_first),
        "changed": sum(r["changed"] for r in usable_first),
        "changed_rate": sum(r["changed"] for r in usable_first) / len(usable_first),
        "same_board_inference": {
            label: summarize_values(
                [r["conditions"][label]["inference_ns"] / 1e6 for r in usable_first]
            )
            for label in ("A", "B")
        },
    }
    result = {
        "games": counters["games"],
        "arrivals": arrivals,
        "reach2048": reach2048,
        "conditions": conditions,
        "paired_cells": cells,
        "models": model_stats,
        "comparisons": comparisons,
        "first_decision": first_stats,
        "audit": counters,
        "canonical_completed_states_sha256": canonical.hexdigest(),
        "statistics_note": "Five-model t interval centers unweighted mean of model rates; "
        "common-seed bootstrap centers pooled arrival-weighted game difference. Separate "
        "uncertainties, not a joint interval; fixed five models; exploratory rare outcomes.",
    }
    write_json(ROOT / f"{output_prefix}analysis.json", result)
    write_json(ROOT / f"{output_prefix}games.json", games)
    write_json(ROOT / f"{output_prefix}first-decisions.json", first_diagnostics)
    write_json(ROOT / f"{output_prefix}changed-examples.json", examples)
    return result


def main():
    plan = json.loads(Path("configs/phase621-plan.json").read_text())
    if (
        digest(Path("configs/phase621-plan.json"))
        != json.loads((ROOT / "evaluation-start.json").read_text())["plan_sha256"]
    ):
        raise ValueError("Evaluation plan changed")
    result = analyze(plan, RUN / "evaluation")
    print(
        json.dumps(
            {
                "games": result["games"],
                "arrivals": result["arrivals"],
                "paired_cells": result["paired_cells"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
