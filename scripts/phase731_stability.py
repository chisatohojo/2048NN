"""Observe unchanged TD updates; warnings never modify weights or hyperparameters."""

import numpy as np

from scripts.phase613r_store import Store


class Monitor:
    def __init__(self, folder, limits, checkpoint=None):
        self.folder = folder
        self.limits = limits
        self.state = checkpoint.get("stability_state") if checkpoint else None
        if self.state is None:
            self.state = {
                "values": [],
                "targets": [],
                "errors": [],
                "window_values": [],
                "window_errors": [],
                "warnings": 0,
                "stopped": False,
            }

    def snapshot(self):
        return self.state

    def alert(self, level, reason, statistics):
        if level == "warning":
            self.state["warnings"] += 1
        if level == "stop":
            self.state["stopped"] = True
        store = Store(self.folder / "stability-alerts")
        store.save(
            len(store.load()),
            0,
            {
                "id": f"stability-{len(store.load())}",
                "level": level,
                "reason": reason,
                "statistics": statistics,
            },
        )
        if level == "stop":
            raise RuntimeError(
                f"Registered stability stop: {reason}; save complete state unchanged"
            )

    def observe(self, row, weights):
        value, target = row["value"], row["target"]
        error = target - value
        s = self.state
        if not np.isfinite([value, target, error]).all():
            s["nonfinite_observation"] = {
                "value": repr(value),
                "target": repr(target),
                "TD": repr(error),
            }
            self.alert("stop", "nonfinite", {"step": row["step"]})
        s["values"].append(value)
        s["targets"].append(target)
        s["errors"].append(error)
        s["window_values"].append(value)
        s["window_errors"].append(error)
        if not np.isfinite([value, target, error]).all():
            self.alert("stop", "nonfinite", {"step": row["step"]})
        if (
            abs(value) > self.limits["stop_point_abs_value"]
            or abs(error) > self.limits["stop_point_abs_TD"]
        ):
            self.alert(
                "stop", "point_magnitude", {"step": row["step"], "value": value, "TD": error}
            )
        if len(s["window_values"]) >= 4096:
            stats = {
                "step": row["step"],
                "mean_abs_value": float(np.mean(np.abs(s["window_values"]))),
                "mean_abs_TD": float(np.mean(np.abs(s["window_errors"]))),
            }
            if (
                stats["mean_abs_value"] > self.limits["stop_mean_abs_value"]
                or stats["mean_abs_TD"] > self.limits["stop_mean_abs_TD"]
            ):
                self.alert("stop", "rolling_magnitude", stats)
            if (
                stats["mean_abs_value"] > self.limits["warn_mean_abs_value"]
                or stats["mean_abs_TD"] > self.limits["warn_mean_abs_TD"]
            ):
                self.alert("warning", "rolling_magnitude", stats)
            s["window_values"] = []
            s["window_errors"] = []

    def block(self, complete, weights):
        s = self.state
        if not np.isfinite(weights).all():
            self.alert("stop", "nonfinite_weights", {"games": complete})
        v, t, e = [np.asarray(s[key], float) for key in ("values", "targets", "errors")]
        stats = {
            "id": f"block-{complete}",
            "games": complete,
            "updates": len(v),
            "mean_value": float(v.mean()),
            "value_quantiles": np.quantile(v, [0, 0.01, 0.25, 0.5, 0.75, 0.95, 0.99, 1]).tolist(),
            "max_abs_value": float(np.abs(v).max()),
            "mean_target": float(t.mean()),
            "mean_TD": float(e.mean()),
            "mean_abs_TD": float(np.abs(e).mean()),
            "TD_quantiles": np.quantile(e, [0, 0.01, 0.25, 0.5, 0.75, 0.95, 0.99, 1]).tolist(),
            "abs_TD_quantiles": np.quantile(np.abs(e), [0.5, 0.95, 0.99, 1]).tolist(),
            "weight_mean": float(weights.mean()),
            "weight_std": float(weights.std()),
            "weight_quantiles": np.quantile(weights, [0, 0.01, 0.5, 0.99, 1]).tolist(),
            "weight_max_abs": float(np.abs(weights).max()),
            "warnings_cumulative": s["warnings"],
            "nonfinite": 0,
        }
        Store(self.folder / "stability").save(complete, 0, stats)
        if (
            not np.isfinite(weights).all()
            or stats["weight_max_abs"] > self.limits["stop_weight_max_abs"]
        ):
            self.alert("stop", "weight_magnitude", stats)
        s["values"], s["targets"], s["errors"] = [], [], []
