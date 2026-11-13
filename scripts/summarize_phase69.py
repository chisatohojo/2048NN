"""Reproducibly aggregate the saved position-level Phase 6.9 diagnosis."""

import json
from pathlib import Path

import numpy as np

from scripts.analyze_phase69 import ALPHAS


def main():
    raw = json.loads(Path("artifacts/phase69/analysis.json").read_text())
    result = {
        "conditions": {},
        "fixed_phase68_reproduced": raw["fixed_phase68_reproduced"],
        "limitations": raw["limitations"],
    }
    for c in "ABCD":
        results = {}
        for label in ("training", "heldout", "fixed"):
            cells = [raw["models"][f"{i}/{c}"]["sets"][label] for i in range(5)]
            n = sum(x["n"] for x in cells)
            cell = {"positions": n, "per_model_positions": [x["n"] for x in cells]}
            for key in ("teacher_agreement", "base_agreement", "mean_regret", "base_mean_regret"):
                cell[key] = sum(x[key] * x["n"] for x in cells) / n
            for key in (
                "changed",
                "A_correct_to_wrong",
                "B_wrong_to_correct",
                "C_both_wrong",
                "D_both_correct",
                "regret_better",
                "regret_worse",
                "regret_same",
            ):
                cell[key] = sum(x[key] for x in cells)
                cell[key + "_rate"] = cell[key] / n
            for name, num in (
                ("mean_improvement_when_better", "regret_better"),
                ("mean_deterioration_when_worse", "regret_worse"),
            ):
                cell[name] = (
                    sum((x[name] or 0) * x[num] for x in cells) / cell[num] if cell[num] else None
                )
            arrays = []
            for i in range(5):
                with np.load(f"runs/phase69-analysis/model-{i}-{c}-{label}.npz") as f:
                    arrays.append(
                        {k: f[k].copy() for k in ("mask", "base", "teacher", "residual", "truth")}
                    )
            totals = {"ce_base": 0.0, "ce_residual": 0.0, "squared_residual": 0.0, "legal_n": 0}
            all_abs, all_spread, all_margin = [], [], []
            for a in arrays:
                mask, base, delta, truth = (a[k] for k in ("mask", "base", "residual", "truth"))
                ix = np.arange(len(truth))
                for name, q in (("ce_base", base), ("ce_residual", base + delta)):
                    logits = np.where(mask, q / 1024, -np.inf)
                    maximum = logits.max(axis=1)
                    ce = (
                        np.log(np.exp(logits - maximum[:, None]).sum(axis=1))
                        + maximum
                        - logits[ix, truth]
                    )
                    totals[name] += float(ce.sum())
                totals["squared_residual"] += float(((delta[mask] / 1024) ** 2).sum())
                totals["legal_n"] += int(mask.sum())
                all_abs.append(np.abs(delta[mask]))
                all_spread.append(
                    np.max(np.where(mask, delta, -np.inf), axis=1)
                    - np.min(np.where(mask, delta, np.inf), axis=1)
                )
                vals = np.sort(np.where(mask, base, -np.inf), axis=1)
                margins = vals[:, -1] - vals[:, -2]
                all_margin.append(margins[np.isfinite(margins)])
            cell["cross_entropy_base"] = totals["ce_base"] / n
            cell["cross_entropy_residual"] = totals["ce_residual"] / n
            cell["regularization_residual"] = 0.001 * totals["squared_residual"] / totals["legal_n"]
            for key, values in (
                ("abs_residual_quantiles", all_abs),
                ("residual_action_spread_quantiles", all_spread),
                ("base_action_margin_quantiles", all_margin),
            ):
                cell[key] = np.quantile(np.concatenate(values), [0.5, 0.9, 0.95, 0.99]).tolist()
            cell["per_model_mean_regret"] = [x["mean_regret"] for x in cells]
            if label == "fixed":
                cell["alpha"] = {}
                for a in ALPHAS:
                    sub = [x["alpha"][str(float(a))] for x in cells]
                    cell["alpha"][str(float(a))] = {
                        "mean_regret": sum(v["mean_regret"] * v["n"] for v in sub) / n,
                        "teacher_agreement": sum(v["teacher_agreement"] * v["n"] for v in sub) / n,
                        "changed": sum(v["changed"] for v in sub),
                        "A_correct_to_wrong": sum(v["A_correct_to_wrong"] for v in sub),
                        "B_wrong_to_correct": sum(v["B_wrong_to_correct"] for v in sub),
                        "per_model_mean_regret": [v["mean_regret"] for v in sub],
                    }
            results[label] = cell
        results["checkpoint_parameter_change_l2"] = [
            raw["models"][f"{i}/{c}"]["checkpoints"] for i in range(5)
        ]
        result["conditions"][c] = results
    output = Path("artifacts/phase69/summary.json")
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if output.exists() and output.read_text() != payload:
        raise ValueError("Existing summary differs")
    if not output.exists():
        output.write_text(payload, encoding="utf-8")
    print("Summary saved or verified")


if __name__ == "__main__":
    main()
