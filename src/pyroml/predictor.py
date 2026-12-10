"""Deployment predictor: calibrated ensembles + applicability domain, saved as one artefact.

Train with ``python -m pyroml.predictor`` (needs ``results/uq_oof_*.csv`` from
``pyroml.evaluate`` for the conformal scale factors).
"""

from __future__ import annotations

import json
from functools import partial
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd

from pyroml.config import (
    CATEGORICAL_FEATURES,
    CONVENTION_FEATURES,
    FEATURES,
    MODEL_DIR,
    POLYMER_COLS,
    PRODUCTS,
    RESULTS_DIR,
    SEED,
)
from pyroml.chemistry import blend_elemental
from pyroml.domain import ApplicabilityDomain
from pyroml.evaluate import ALPHA, close_members, conformal_scale
from pyroml.features import distribution_task, load_curated, oil_task
from pyroml.models import GroupBootstrapEnsemble, make_model

ARTEFACT = MODEL_DIR / "pyrolysis_predictor.joblib"
META_COLS = ["record_id", "doi", "run_label", "feedstock_class", "temperature_c", "catalyst_family",
             "reactor_class", "oil_yield_wt", "gas_yield_wt", "solid_yield_wt"]


@dataclass
class PyrolysisPredictor:
    """Oil-yield and product-distribution ensembles with 90 % conformal intervals.

    Attributes:
        oil_model: group-bootstrap LightGBM ensemble on oil yield.
        dist_model: group-bootstrap LightGBM ensemble predicting the three yields directly;
            each member's output is clipped at 0 and renormalised to 100 wt% (chosen over
            ILR coordinates because it was more accurate under grouped CV).
        oil_scale: conformal multiplier for the oil ensemble std.
        dist_scale: conformal multipliers (oil, gas, solid) for the distribution ensemble.
        ad: applicability domain fitted on the oil-task rows (the larger set).
        family_props: median catalyst properties per catalyst family (for defaults).
    """

    oil_model: GroupBootstrapEnsemble
    dist_model: GroupBootstrapEnsemble
    oil_scale: float
    dist_scale: np.ndarray
    ad: ApplicabilityDomain
    family_props: pd.DataFrame
    design_space: dict
    alpha: float = ALPHA

    # ------------------------------------------------------------------ #
    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        """Predict yields with intervals and AD status.

        Returns a frame with ``oil``/``gas``/``solid`` (distribution model, sum to 100),
        ``*_lo``/``*_hi`` 90 % intervals, ``oil_direct`` (+ interval) from the oil-only
        model, and the AD columns.
        """
        X = prepare_features(X)
        out = pd.DataFrame(index=X.index)
        m = close_members(self.dist_model.predict_members(X[FEATURES]))  # (B, n, 3)
        mu, sd = m.mean(0), m.std(0, ddof=1)
        for j, p in enumerate(PRODUCTS):
            half = self.dist_scale[j] * (sd[:, j] + 1e-3)
            out[p], out[f"{p}_sd"] = mu[:, j], sd[:, j]
            out[f"{p}_lo"], out[f"{p}_hi"] = np.clip(mu[:, j] - half, 0, 100), np.clip(mu[:, j] + half, 0, 100)
        mo, so = self.oil_model.predict_dist(X[FEATURES])
        half = self.oil_scale * (so + 1e-3)
        out["oil_direct"], out["oil_direct_sd"] = mo, so
        out["oil_direct_lo"], out["oil_direct_hi"] = np.clip(mo - half, 0, 100), np.clip(mo + half, 0, 100)
        return out.join(self.ad.assess(X[FEATURES]))

    def dist_slate(self, X: pd.DataFrame) -> np.ndarray:
        """Ensemble-mean product slate (n, 3), each row summing to 100 wt%."""
        return close_members(self.dist_model.predict_members(prepare_features(X)[FEATURES])).mean(axis=0)

    def save(self, path=ARTEFACT) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path=ARTEFACT) -> "PyrolysisPredictor":
        return joblib.load(path)


def prepare_features(X: pd.DataFrame) -> pd.DataFrame:
    """Complete a user-supplied condition table with derived features and defaults.

    Accepts polymer fractions (``*_wt``) and process/catalyst variables; fills the
    theoretical elemental features, ``other_wt``, convention covariates (standard
    convention = 0) and missing optional inputs with NaN.
    """
    X = X.copy()
    for c in POLYMER_COLS:
        X[c] = X.get(c, 0.0)
    X[POLYMER_COLS] = X[POLYMER_COLS].fillna(0.0).astype(float)
    s = X[POLYMER_COLS].sum(axis=1)
    if "other_wt" not in X:
        X["other_wt"] = (100 - s).clip(lower=0)
    el = blend_elemental(X[POLYMER_COLS].rename(columns=lambda c: c.replace("_wt", "")))
    for c in ["h_to_c_molar", "o_wt_theor", "cl_wt_theor"]:
        X[c] = el[c]
    for c in CONVENTION_FEATURES:
        X[c] = X.get(c, 0.0)
    for c in FEATURES:
        if c not in X:
            X[c] = "unknown" if c in CATEGORICAL_FEATURES else np.nan
    thermal = X["catalyst_family"].eq("none")
    X.loc[thermal, ["cat_to_plastic", "is_catalytic"]] = 0.0
    X.loc[thermal, "catalytic_mode"] = "none"
    X.loc[thermal, ["acidity_umol_g", "si_al", "sbet_m2_g"]] = np.nan
    X.loc[~thermal, "is_catalytic"] = 1.0
    for c in CATEGORICAL_FEATURES:
        X[c] = X[c].astype(str)
    return X


def design_space(df: pd.DataFrame) -> dict:
    """Data-supported ranges of the decision variables, used by the optimizer and the app."""
    cont = ["temperature_c", "heating_rate_c_min", "reaction_time_min", "cat_to_plastic"]
    ranges = {}
    for fam, d in df.groupby("catalyst_family"):
        q = d[cont].quantile([0.05, 0.5, 0.95])
        ranges[fam] = {c: tuple(float(v) for v in q[c]) for c in cont}
    support = df.groupby(["catalyst_family", "reactor_class"]).size()
    return {
        "ranges": ranges,
        "support": {f"{a}|{b}": int(n) for (a, b), n in support.items()},
        "op_mode": df.groupby("reactor_class")["operation_mode"].agg(lambda s: s.value_counts().index[0]).to_dict(),
        "global": {c: tuple(float(v) for v in df[c].quantile([0.01, 0.5, 0.99])) for c in cont + ["particle_size_mm"]},
    }


def train(n_members: int = 30) -> PyrolysisPredictor:
    """Fit the deployment predictor on all modelling rows."""
    df = load_curated()
    Xo, yo, go = oil_task(df)
    Xd, Yd, Zd, gd = distribution_task(df)
    oil = GroupBootstrapEnsemble(partial(make_model, "lightgbm"), n_members=n_members, random_state=SEED).fit(Xo, yo, go)
    dist = GroupBootstrapEnsemble(partial(make_model, "lightgbm", multi_output=True), n_members=n_members,
                                  random_state=SEED).fit(Xd, Yd, gd)
    # Conformal scale factors from out-of-paper residuals (written by pyroml.evaluate).
    uq_o = pd.read_csv(RESULTS_DIR / "uq_oof_oil.csv")
    oil_scale = conformal_scale(np.abs(yo - uq_o["mu_0"]) / (uq_o["sd_0"] + 1e-3))
    uq_d = pd.read_csv(RESULTS_DIR / "uq_oof_distribution.csv")
    dist_scale = np.array([conformal_scale(np.abs(Yd[:, j] - uq_d[f"mu_{j}"]) / (uq_d[f"sd_{j}"] + 1e-3))
                           for j in range(3)])
    meta = df.loc[df["use_oil_model"], META_COLS].reset_index(drop=True)
    ad = ApplicabilityDomain().fit(Xo, meta)
    cat = df[df["is_catalytic"] == 1]
    fam = cat.groupby("catalyst_family")[["acidity_umol_g", "si_al", "sbet_m2_g", "cat_to_plastic"]].median()
    fam["n_runs"] = cat.groupby("catalyst_family").size()
    pred = PyrolysisPredictor(oil, dist, oil_scale, dist_scale, ad, fam, design_space(df[df["use_oil_model"]]))
    pred.save()
    (MODEL_DIR / "predictor_info.json").write_text(json.dumps({
        "n_members": n_members, "oil_rows": int(len(yo)), "dist_rows": int(len(Yd)),
        "oil_conformal_scale": oil_scale, "dist_conformal_scale": dist_scale.tolist(),
        "ad_d95": float(ad.d95_), "ad_d99": float(ad.d99_)}, indent=2))
    return pred


if __name__ == "__main__":
    # Import through the package so pickled classes are referenced as
    # ``pyroml.predictor.*`` rather than ``__main__.*``.
    from pyroml import predictor as _mod

    _mod.train()
    print("saved", _mod.ARTEFACT)
