"""Worked optimizer examples written to results/optimizer_examples.csv."""

from __future__ import annotations

import pandas as pd

from pyroml.config import RESULTS_DIR
from pyroml.optimize import optimize
from pyroml.predictor import PyrolysisPredictor

CASES = {
    "waste HDPE, maximise oil": ({"hdpe_wt": 100, "is_waste": 1, "particle_size_mm": 3}, "oil", {}),
    "waste PP/PE/PS 40/40/20, maximise oil": ({"pp_wt": 40, "ldpe_wt": 40, "ps_wt": 20, "is_waste": 1, "particle_size_mm": 3}, "oil", {}),
    "waste HDPE, maximise gas (light olefins route)": ({"hdpe_wt": 100, "is_waste": 1, "particle_size_mm": 3}, "gas", {}),
    "virgin PP, fixed-bed only, maximise oil (risk-averse)": ({"pp_wt": 100, "is_waste": 0, "particle_size_mm": 3}, "oil", {"reactor_class": "fixed_bed"}),
}


def main() -> None:
    pred = PyrolysisPredictor.load()
    out = []
    for name, (feed, target, fixed) in CASES.items():
        risk = 1.0 if "risk-averse" in name else 0.0
        res = optimize(pred, feed, target=target, fixed=fixed, n_samples=3000, risk=risk, top_k=3)
        out.append(res.assign(case=name, target=target, risk=risk))
        print(f"\n== {name}\n", res[["catalyst_family", "reactor_class", "temperature_c", "reaction_time_min",
                                     "cat_to_plastic", target, f"{target}_lo", f"{target}_hi", "ad_status",
                                     "nearest_precedent_doi"]].round(2).to_string(index=False))
    pd.concat(out).to_csv(RESULTS_DIR / "optimizer_examples.csv", index=False)


if __name__ == "__main__":
    main()
