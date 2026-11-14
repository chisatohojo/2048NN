"""Derive coarse-grid power and resource estimates from saved simulation."""

import json
from pathlib import Path


def main():
    data = json.loads(Path("artifacts/phase615/analysis.json").read_text())
    cost = data["cost"]
    out = {"scenario_grid": {}, "two_hour_seed_blocks": 4096,
           "two_hour_projection_note": "Extrapolation with no meaningful safety margin."}
    for scenario, item in data["simulations"].items():
        grid = item["grid"]
        records = {}
        for target in (0.8, 0.9):
            crossing = next((int(n) for n, result in grid.items()
                             if result["positive_power"] >= target), None)
            if crossing is None:
                records[str(target)] = None
            else:
                games = 5*crossing
                records[str(target)] = {"seed_blocks": crossing, "initial_games": games,
                    "expected_4096_checkpoints": crossing*cost["arrivals_per_seed_cluster"],
                    "seconds": 120+games*cost["wall_seconds_per_game"],
                    "bytes": games*cost["bytes_per_game"],
                    "power": grid[str(crossing)]["positive_power"],
                    "mc_se": grid[str(crossing)]["mc_se"]}
        out["scenario_grid"][scenario] = {"targets": records,
            "power_at_4096_seeds": grid["4096"]["positive_power"]}
    a, b = cost["a_segment_seconds"], cost["b_segment_seconds"]
    out["observed_incremental_branch_seconds"] = b-a
    out["observed_net_8192_successes"] = 10
    out["observed_segment_seconds_per_net_success"] = (b-a)/10
    out["observed_initial_games"] = 2000
    out["planning_note"] = ("Grid crossing is not a minimum sample size; estimates are "
                            "conditional on the five fixed models and assumed conversions.")
    path = Path("artifacts/phase615/summary.json")
    payload = json.dumps(out, indent=2, allow_nan=False)+"\n"
    if path.exists() and path.read_text() != payload:
        raise ValueError("Existing summary differs")
    if not path.exists():
        path.write_text(payload, encoding="utf-8")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
