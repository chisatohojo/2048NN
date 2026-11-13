"""Read-only, frozen-model residual diagnosis on saved non-evaluation positions."""

import hashlib
import json
import os
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np  # noqa: E402
import torch  # noqa: E402
from numba import njit  # noqa: E402

from learning_2048_phase14.kernel import choose  # noqa: E402
from learning_2048_phase61.model import load_checkpoint  # noqa: E402
from learning_2048_phase64.expectimax import action_values_depth  # noqa: E402
from learning_2048_phase66.kernel import student_values  # noqa: E402
from learning_2048_phase66.student import load_model  # noqa: E402
from scripts.experiment_phase68 import make_model  # noqa: E402

ROOT = Path("runs/phase68-main")
OUT = Path(os.environ.get("PHASE69_OUTPUT_DIR", "runs/phase69-analysis"))
ALPHAS = np.array([0.0, 0.1, 0.25, 0.5, 1.0])


@njit(cache=True)
def base_values(weights, boards, paid, masks):
    values = np.zeros((len(boards), 4), np.float64)
    for i in range(len(boards)):
        q, legal, _ = action_values_depth(weights, boards[i], 0, paid[i], 1)
        if not np.all(legal == masks[i]):
            raise ValueError("Legal mask mismatch")
        for a in range(4):
            if legal[a]:
                values[i, a] = q[a]
    return values


@njit(cache=True)
def decisions(boards, paid, masks, base, ties, params):
    delta = np.zeros((len(boards), 4), np.float64)
    actions = np.empty((len(boards), 5), np.int8)
    for i in range(len(boards)):
        out = student_values(boards[i], paid[i], masks[i], *params)
        for a in range(4):
            if masks[i, a]:
                delta[i, a] = 1024.0 * out[a]
        for j in range(5):
            q = np.full(4, -np.inf)
            for a in range(4):
                if masks[i, a]:
                    q[a] = base[i, a] + ALPHAS[j] * delta[i, a]
            actions[i, j] = choose(q, masks[i], ties[i])
    return delta, actions


def distributions(values):
    a = np.asarray(values, dtype=np.float64)
    return {
        "n": len(a),
        "mean": float(a.mean()),
        "quantiles_0_50_90_95_99_100": np.quantile(a, [0, 0.5, 0.9, 0.95, 0.99, 1]).tolist(),
    }


def counts(teacher, base, chosen, regret_base, regret):
    yes0, yes1 = base == teacher, chosen == teacher
    diff = regret - regret_base
    better, worse = diff < -1e-8, diff > 1e-8
    n = len(base)
    result = {
        "n": n,
        "teacher_agreement": float(yes1.mean()),
        "base_agreement": float(yes0.mean()),
        "changed": int((base != chosen).sum()),
        "A_correct_to_wrong": int((yes0 & ~yes1).sum()),
        "B_wrong_to_correct": int((~yes0 & yes1).sum()),
        "C_both_wrong": int((~yes0 & ~yes1).sum()),
        "D_both_correct": int((yes0 & yes1).sum()),
        "regret_better": int(better.sum()),
        "regret_worse": int(worse.sum()),
        "regret_same": int((~(better | worse)).sum()),
        "base_mean_regret": float(regret_base.mean()),
        "mean_regret": float(regret.mean()),
        "mean_regret_change": float(diff.mean()),
        "mean_improvement_when_better": float((-diff[better]).mean()) if better.any() else None,
        "mean_deterioration_when_worse": float(diff[worse].mean()) if worse.any() else None,
    }
    if (
        result["A_correct_to_wrong"]
        + result["B_wrong_to_correct"]
        + result["C_both_wrong"]
        + result["D_both_correct"]
        != n
    ):
        raise ValueError("Invalid partition")
    return result


def groups(boards, mask, teacher_q, delta, step, teacher, base, chosen, r0, r1):
    sorted_q = np.sort(np.where(mask, teacher_q, -np.inf), axis=1)
    gap = np.where(np.isfinite(sorted_q[:, -2]), sorted_q[:, -1] - sorted_q[:, -2], 0.0)
    maxdelta = np.max(np.where(mask, np.abs(delta), 0), axis=1)
    specs = {
        "max_tile_rank_bins_le7_8_9_10_ge11": np.digitize(np.max(boards, axis=1), [8, 9, 10, 11]),
        "empty_cells": np.sum(boards == 0, axis=1),
        "legal_actions": np.sum(mask, axis=1),
        "teacher_gap_bins_0_1_64_256_1024_4096": np.digitize(gap, [1e-9, 1, 64, 256, 1024, 4096]),
        "max_abs_residual_bins_16_64_256_1024_4096": np.digitize(
            maxdelta, [16, 64, 256, 1024, 4096]
        ),
        "step_bins_50_100_200_400_800_1600": np.digitize(step, [50, 100, 200, 400, 800, 1600]),
    }
    return {
        name: {
            str(int(x)): counts(teacher[z], base[z], chosen[z], r0[z], r1[z])
            for x in np.unique(ids)
            for z in [ids == x]
        }
        for name, ids in specs.items()
    }


def load_data(path):
    with np.load(path, allow_pickle=False) as f:
        return {
            k: f[k].copy() for k in ("boards", "paid", "base", "teacher", "mask", "actions", "ties")
        }


def source(paths, full=False):
    parts = []
    for path in paths:
        with np.load(path, allow_pickle=False) as f:
            n = len(f["boards"])
            item = {"boards": f["boards"].copy(), "paid": f["paid"].copy(), "step": np.arange(n)}
            if full:
                meta = json.loads(str(f["metadata"]))
                item.update(
                    {
                        "teacher": f["teacher_values"].copy(),
                        "mask": f["mask"].copy(),
                        "actions": f["actions"].copy(),
                        "ties": np.random.default_rng(meta["seed"] + 2**40).random(4000)[:n],
                    }
                )
            parts.append(item)
    return {k: np.concatenate([item[k] for item in parts]) for k in parts[0]}


def source_indices(i):
    teacher_train = source(
        sorted(Path(f"runs/phase66-main/teacher-data/model-{i}/train").glob("*.npz"))
    )
    teacher_val = source(
        sorted(Path(f"runs/phase66-main/teacher-data/model-{i}/validation").glob("*.npz")), True
    )
    one_train = source([ROOT / f"one-step-{i}-{j:02}.npz" for j in range(30)])
    one_val = source([ROOT / f"one-step-{i}-{j:02}.npz" for j in range(30, 40)])
    rng = np.random.default_rng(91000000000000 + i)
    t = rng.choice(len(teacher_train["boards"]), size=20000, replace=False)
    m0 = rng.choice(len(teacher_train["boards"]), size=10000, replace=False)
    m1 = rng.choice(len(one_train["boards"]), size=10000, replace=False)
    v0 = rng.choice(len(teacher_val["boards"]), size=1000, replace=False)
    v1 = rng.choice(len(one_val["boards"]), size=1000, replace=False)
    expected = {
        "T": (teacher_train, t, None, None),
        "M": (teacher_train, m0, one_train, m1),
        "fixed": (teacher_val, v0, one_val, v1),
    }
    out = {}
    for name, (a, ia, b, ib) in expected.items():
        source_board = (
            a["boards"][ia] if b is None else np.concatenate((a["boards"][ia], b["boards"][ib]))
        )
        source_paid = a["paid"][ia] if b is None else np.concatenate((a["paid"][ia], b["paid"][ib]))
        steps = a["step"][ia] if b is None else np.concatenate((a["step"][ia], b["step"][ib]))
        stored = load_data(ROOT / f"dataset-{i}-{'validation' if name == 'fixed' else name}.npz")
        if not np.array_equal(source_board, stored["boards"]) or not np.array_equal(
            source_paid, stored["paid"]
        ):
            raise ValueError("Sampling provenance mismatch")
        stored["step"] = steps
        out[name] = stored
    keep = np.ones(len(teacher_val["boards"]), dtype=bool)
    keep[v0] = False
    seen = {
        (board.tobytes(), bool(paid))
        for name in ("T", "M", "fixed")
        for board, paid in zip(out[name]["boards"], out[name]["paid"], strict=True)
    }
    for j in np.flatnonzero(keep):
        if (teacher_val["boards"][j].tobytes(), bool(teacher_val["paid"][j])) in seen:
            keep[j] = False
    out["heldout"] = {k: v[keep] for k, v in teacher_val.items()}
    return out


def checkpoint_updates(i, condition):
    initial = make_model(680000 + i).state_dict()
    previous = initial
    result = []
    for epoch in range(1, 5):
        path = ROOT / f"models/{i}/{condition}/epoch-{epoch:02}.pt"
        state = torch.load(path, map_location="cpu", weights_only=True)
        current = state["model"]
        norm = (
            sum(float((current[k] - previous[k]).double().square().sum()) for k in current) ** 0.5
        )
        result.append(
            {
                "epoch": epoch,
                "parameter_change_l2": norm,
                "logged_loss": state["history"][-1]["loss"],
            }
        )
        previous = current
    return result


def main():
    torch.set_num_threads(1)
    if OUT.exists():
        raise FileExistsError("Prior diagnostic output exists; preserve it")
    OUT.mkdir(parents=True)
    teachers = json.loads(Path("configs/phase67-preregistration.json").read_text())["teachers"]
    models = json.loads(Path("artifacts/phase68/trained-manifest.json").read_text())["models"]
    previous = json.loads(Path("artifacts/phase68/analysis.json").read_text())
    result = {
        "models": {},
        "alphas": ALPHAS.tolist(),
        "seed_policy": "No new games or evaluation seeds",
        "limitations": [
            "Heldout positions are disjoint from Phase 6.8 fixed samples but come from the same "
            "Phase 6.6 validation games, which were used in prior phases.",
            "Position-level rows share games and models; counts are not independent experiments.",
            "Gradients were not logged; checkpoint parameter differences are not gradient norms.",
        ],
    }
    fixed_regret, fixed_agree, fixed_steps = {x: 0.0 for x in "ABCDEF"}, {x: 0 for x in "ABCDEF"}, 0
    for i in range(5):
        teacher_file = teachers[str(i)]
        if (
            hashlib.sha256(Path(teacher_file["path"]).read_bytes()).hexdigest()
            != teacher_file["sha256"]
        ):
            raise ValueError("Teacher hash mismatch")
        weights, _ = load_checkpoint(teacher_file["path"])
        datasets = source_indices(i)
        datasets["heldout"]["base"] = base_values(
            weights,
            datasets["heldout"]["boards"],
            datasets["heldout"]["paid"],
            datasets["heldout"]["mask"],
        )
        for condition in "ABCD":
            rec = models[f"{i}/{condition}"]
            if hashlib.sha256(Path(rec["path"]).read_bytes()).hexdigest() != rec["sha256"]:
                raise ValueError("Residual hash mismatch")
            params, metadata = load_model(rec["path"])
            source_name = "T" if condition in "AC" else "M"
            training = datasets[source_name]
            q = np.sort(np.where(training["mask"], training["teacher"], -np.inf), axis=1)
            gap = np.where(np.isfinite(q[:, -2]), q[:, -1] - q[:, -2], 0)
            median = metadata["median_positive_gap"]
            norm = np.clip(gap / median, 0.25, 4).mean()
            entries = {}
            for label in ("training", "heldout", "fixed"):
                d = datasets[source_name if label == "training" else label]
                board, paid, mask, base, tq, truth, ties, steps = (
                    d[k]
                    for k in (
                        "boards",
                        "paid",
                        "mask",
                        "base",
                        "teacher",
                        "actions",
                        "ties",
                        "step",
                    )
                )
                delta, selected = decisions(board, paid, mask, base, ties, params)
                masked_base = np.where(mask, base, -np.inf)
                masked_after = np.where(mask, base + delta, -np.inf)
                rank_before = 1 + np.sum(masked_base[:, None, :] > masked_base[:, :, None], axis=2)
                rank_after = 1 + np.sum(masked_after[:, None, :] > masked_after[:, :, None], axis=2)
                idx = np.arange(len(board))
                best = np.max(np.where(mask, tq, -np.inf), axis=1)
                r0 = np.maximum(0, best - tq[idx, selected[:, 0]])
                r1 = np.maximum(0, best - tq[idx, selected[:, 4]])
                cat = counts(truth, selected[:, 0], selected[:, 4], r0, r1)
                cat["groups"] = groups(
                    board, mask, tq, delta, steps, truth, selected[:, 0], selected[:, 4], r0, r1
                )
                cat["alpha"] = {
                    str(float(a)): counts(
                        truth,
                        selected[:, 0],
                        selected[:, j],
                        r0,
                        np.maximum(0, best - tq[idx, selected[:, j]]),
                    )
                    for j, a in enumerate(ALPHAS)
                }
                logits = np.where(mask, (base + delta) / 1024, -np.inf)
                mx = logits.max(axis=1)
                ce = np.log(np.exp(logits - mx[:, None]).sum(axis=1)) + mx - logits[idx, truth]
                sorted_q = np.sort(np.where(mask, tq, -np.inf), axis=1)
                qgap = np.where(np.isfinite(sorted_q[:, -2]), sorted_q[:, -1] - sorted_q[:, -2], 0)
                gapweight = np.clip(qgap / median, 0.25, 4) / norm
                cat["scale"] = {
                    "base_q": distributions(base[mask]),
                    "teacher_q": distributions(tq[mask]),
                    "abs_residual": distributions(np.abs(delta[mask])),
                    "logit": distributions(logits[mask]),
                    "teacher_gap": distributions(qgap),
                    "gap_weight": distributions(gapweight),
                    "ce": float(ce.mean()),
                    "gap_weighted_ce": float((ce * gapweight).mean()),
                    "regularization": float(0.001 * np.mean((delta[mask] / 1024) ** 2)),
                    "teacher_class_counts": np.bincount(truth, minlength=4).tolist(),
                }
                cases = {}
                for kind, pos in (
                    ("improved", int(np.argmin(r1 - r0))),
                    ("worsened", int(np.argmax(r1 - r0))),
                ):
                    cases[kind] = {
                        "board_ranks": board[pos].tolist(),
                        "step": int(steps[pos]),
                        "paid2048": bool(paid[pos]),
                        "legal": mask[pos].tolist(),
                        "teacher_q": [
                            float(tq[pos, j]) if mask[pos, j] else None for j in range(4)
                        ],
                        "base_q": [float(base[pos, j]) if mask[pos, j] else None for j in range(4)],
                        "residual": [
                            float(delta[pos, j]) if mask[pos, j] else None for j in range(4)
                        ],
                        "rank_before": [
                            int(rank_before[pos, j]) if mask[pos, j] else None for j in range(4)
                        ],
                        "rank_after": [
                            int(rank_after[pos, j]) if mask[pos, j] else None for j in range(4)
                        ],
                        "teacher_action": int(truth[pos]),
                        "base_action": int(selected[pos, 0]),
                        "residual_action": int(selected[pos, 4]),
                        "base_regret": float(r0[pos]),
                        "residual_regret": float(r1[pos]),
                    }
                cat["examples"] = cases
                np.savez_compressed(
                    OUT / f"model-{i}-{condition}-{label}.npz",
                    boards=board,
                    paid=paid,
                    mask=mask,
                    base=base,
                    teacher=tq,
                    residual=delta,
                    actions=selected,
                    truth=truth,
                    rank_before=rank_before,
                    rank_after=rank_after,
                    step=steps,
                )
                entries[label] = cat
                if label == "fixed":
                    old = json.loads((ROOT / f"diagnostic-{i}.json").read_text())[condition]
                    if old["agreement"] != int((truth == selected[:, 4]).sum()) or not np.isclose(
                        old["regret_sum"], r1.sum(), rtol=1e-10, atol=1e-7
                    ):
                        raise ValueError("Phase 6.8 fixed diagnosis differs")
                    fixed_regret[condition] += r1.sum()
                    fixed_agree[condition] += (truth == selected[:, 4]).sum()
                    if condition == "A":
                        fixed_regret["E"] += r0.sum()
                        fixed_agree["E"] += (truth == selected[:, 0]).sum()
                        fixed_steps += len(board)
                        fixed_agree["F"] += len(board)
            result["models"][f"{i}/{condition}"] = {
                "sets": entries,
                "checkpoints": checkpoint_updates(i, condition),
                "model_sha256": rec["sha256"],
                "median_positive_gap_training": median,
            }
            print(f"model={i} condition={condition} complete", flush=True)
    for c in "ABCDEF":
        expected = previous["fixed_diagnostic"][c]
        if not np.isclose(
            fixed_regret[c] / fixed_steps, expected["mean_q_regret"], rtol=1e-10, atol=1e-8
        ) or not np.isclose(fixed_agree[c] / fixed_steps, expected["agreement"], atol=1e-12):
            raise ValueError(f"Saved Phase 6.8 aggregate mismatch: {c}")
    result["fixed_phase68_reproduced"] = True
    output = Path(os.environ.get("PHASE69_ANALYSIS_PATH", "artifacts/phase69/analysis.json"))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(f"Complete fixed_positions={fixed_steps}", flush=True)


if __name__ == "__main__":
    main()
