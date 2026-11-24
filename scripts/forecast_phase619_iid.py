"""Optimistic independent-pair normal approximation, not a model-level test."""

import json
import math
from pathlib import Path
from statistics import NormalDist


def forecast(n, discordance, effect):
    normal = NormalDist()
    se_null = math.sqrt(discordance/n)
    se_alt = math.sqrt((discordance-effect**2)/n)
    threshold = normal.inv_cdf(.975)*se_null
    power = 1-normal.cdf((threshold-effect)/se_alt) + normal.cdf((-threshold-effect)/se_alt)
    return {"power": power, "approx_95pct_halfwidth": normal.inv_cdf(.975)*se_alt}


def main():
    source = json.loads(Path("artifacts/phase619/analysis-v2.json").read_text())
    n = source["cost"]["expected_arrivals"]
    result = {"expected_arrivals": n, "targets": {
        str(d): forecast(n, source["discordance"], d) for d in (.008, .01, .02)},
        "note": "Optimistic independent normal approximation: ignores clustering and "
                "between-model variation; not an independent-model power estimate."}
    out = Path("artifacts/phase619/forecast-iid.json")
    with out.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
