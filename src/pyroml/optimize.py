"""What-if optimizer: suggest literature-supported conditions that maximise a target product.

Example::

    from pyroml.predictor import PyrolysisPredictor
    from pyroml.optimize import optimize
    pred = PyrolysisPredictor.load()
    best = optimize(pred, {"hdpe_wt": 50, "pp_wt": 50, "is_waste": 1}, target="oil")

Search strategy
---------------
Tree ensembles are piecewise constant, so gradients are useless. Instead:

1. Enumerate catalyst family x reactor class pairs that have at least
   ``min_support`` literature runs (or the user-fixed ones).
2. Sample continuous conditions uniformly inside the 5th-95th percentile of
   what was actually reported for that catalyst family.
3. Score by ``mean - risk * sd`` of the target product, drop candidates the
   applicability domain calls extrapolation, refine the best ones locally.

The result is ranked candidates with 90 % intervals, AD status and the
nearest published experiment (DOI) as a precedent.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pyroml.config import PRODUCTS, SEED

CONT_VARS = ["temperature_c", "heating_rate_c_min", "reaction_time_min", "cat_to_plastic"]


def _bounds(rng_f: dict, ds: dict, c: str) -> tuple[float, float]:
    """5th-95th percentile for this catalyst family; global 1st-99th if the family never reports ``c``."""
    lo, _, hi = rng_f[c]
    if not (np.isfinite(lo) and np.isfinite(hi)):
        lo, _, hi = ds["global"][c]
    return lo, max(hi, lo + 1e-9)


def _candidates(pred, feed: dict, fixed: dict, n: int, min_support: int, rng: np.random.Generator) -> pd.DataFrame:
    ds = pred.design_space
    pairs = [tuple(k.split("|")) for k, v in ds["support"].items() if v >= min_support]
    if "catalyst_family" in fixed:
        pairs = [p for p in pairs if p[0] == fixed["catalyst_family"]]
    if "reactor_class" in fixed:
        pairs = [p for p in pairs if p[1] == fixed["reactor_class"]] or [(fixed.get("catalyst_family", "none"), fixed["reactor_class"])]
    pairs = [p for p in pairs if p[0] in ds["ranges"] and p[0] != "other_unspecified" and p[1] != "unknown"]
    if not pairs:
        raise ValueError("No literature-supported catalyst/reactor combination matches the fixed inputs")
    per = max(1, n // len(pairs))
    rows = []
    for fam, reactor in pairs:
        rng_f = ds["ranges"][fam]
        block = pd.DataFrame({c: rng.uniform(*_bounds(rng_f, ds, c), per) for c in CONT_VARS})
        block["catalyst_family"], block["reactor_class"] = fam, reactor
        block["operation_mode"] = ds["op_mode"].get(reactor, "batch")
        if fam == "none":
            block["catalytic_mode"], block["cat_to_plastic"] = "none", 0.0
        else:
            block["catalytic_mode"] = rng.choice(["in_situ", "ex_situ"], per)
            props = pred.family_props.loc[fam]
            for c in ["acidity_umol_g", "si_al", "sbet_m2_g"]:
                block[c] = props[c]
        rows.append(block)
    cand = pd.concat(rows, ignore_index=True)
    for k, v in {**feed, **fixed}.items():
        cand[k] = v
    return cand


def optimize(
    pred,
    feed: dict,
    target: str = "oil",
    fixed: dict | None = None,
    n_samples: int = 3000,
    risk: float = 0.0,
    min_support: int = 10,
    allow_extrapolation: bool = False,
    top_k: int = 5,
    seed: int = SEED,
) -> pd.DataFrame:
    """Rank candidate conditions for a given feedstock.

    Args:
        pred: a fitted :class:`pyroml.predictor.PyrolysisPredictor`.
        feed: feedstock description, e.g. ``{"hdpe_wt": 100, "is_waste": 1, "particle_size_mm": 3}``.
        target: ``"oil"``, ``"gas"`` or ``"solid"`` (distribution model, sums to 100).
        fixed: decision variables to hold constant, e.g. ``{"reactor_class": "fixed_bed"}``.
        n_samples: random candidates in the first stage.
        risk: risk aversion kappa in ``mean - kappa * sd`` (0 = maximise the mean).
        min_support: minimum literature runs per catalyst x reactor combination.
        allow_extrapolation: keep candidates flagged as extrapolation.
        top_k: number of suggestions returned.

    Returns:
        DataFrame of suggestions sorted by score, with predictions, intervals,
        AD status and the nearest literature precedent.
    """
    if target not in PRODUCTS:
        raise ValueError(f"target must be one of {PRODUCTS}")
    rng = np.random.default_rng(seed)
    fixed = dict(fixed or {})
    cand = _candidates(pred, feed, fixed, n_samples, min_support, rng)
    res = cand.join(pred.predict(cand))
    res["score"] = res[target] - risk * res[f"{target}_sd"]

    # Local refinement around the 20 best admissible points.
    ok = res if allow_extrapolation else res[res["ad_status"] != "extrapolation"]
    if ok.empty:
        raise ValueError("Every candidate is outside the applicability domain; relax the fixed inputs")
    seeds = ok.nlargest(20, "score")
    loc = seeds.loc[seeds.index.repeat(10), cand.columns].reset_index(drop=True)
    for c in CONT_VARS:
        if c in fixed:
            continue
        lo, hi = pred.design_space["global"][c][0], pred.design_space["global"][c][2]
        jitter = rng.normal(0, 0.05 * (hi - lo), len(loc))
        loc[c] = np.clip(loc[c] + jitter, lo, hi)
    # Catalyst ratio must stay inside the catalyst family's own reported range (never 0 for a catalyst).
    for fam, idx in loc.groupby("catalyst_family").groups.items():
        if fam == "none":
            loc.loc[idx, "cat_to_plastic"] = 0.0
        elif "cat_to_plastic" not in fixed:
            lo, hi = _bounds(pred.design_space["ranges"][fam], pred.design_space, "cat_to_plastic")
            loc.loc[idx, "cat_to_plastic"] = loc.loc[idx, "cat_to_plastic"].clip(max(lo, 1e-3), hi)
    loc_res = loc.join(pred.predict(loc))
    loc_res["score"] = loc_res[target] - risk * loc_res[f"{target}_sd"]
    allres = pd.concat([res, loc_res], ignore_index=True)
    if not allow_extrapolation:
        allres = allres[allres["ad_status"] != "extrapolation"]

    # Diversity: best candidate per catalyst family x reactor, then top_k overall.
    best = allres.sort_values("score", ascending=False).drop_duplicates(["catalyst_family", "reactor_class"]).head(top_k)
    nb = pred.ad.neighbours(best[cand.columns].pipe(_prep), n=1)
    best = best.reset_index(drop=True)
    best["nearest_precedent_doi"] = [n["doi"].iloc[0] for n in nb]
    best["nearest_precedent_run"] = [n["run_label"].iloc[0] for n in nb]
    best["nearest_precedent_oil"] = [n["oil_yield_wt"].iloc[0] for n in nb]
    cols = ["catalyst_family", "reactor_class", "catalytic_mode", *CONT_VARS,
            *[f"{p}{s}" for p in PRODUCTS for s in ("", "_lo", "_hi")], "oil_direct", "score",
            "ad_status", "ad_reasons", "nearest_precedent_doi", "nearest_precedent_run", "nearest_precedent_oil"]
    return best[cols]


def _prep(X: pd.DataFrame) -> pd.DataFrame:
    from pyroml.config import FEATURES
    from pyroml.predictor import prepare_features

    return prepare_features(X)[FEATURES]


def temperature_sweep(pred, conditions: dict, t_grid: np.ndarray | None = None) -> pd.DataFrame:
    """Predicted product slate versus temperature for otherwise fixed conditions."""
    t_grid = np.linspace(350, 700, 36) if t_grid is None else t_grid
    X = pd.DataFrame([{**conditions, "temperature_c": t} for t in t_grid])
    return X[["temperature_c"]].join(pred.predict(X))
