"""Applicability domain (AD): flags predictions that extrapolate beyond the data."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from pyroml.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from pyroml.features import linear_preprocessor

#: Variables whose range is checked (feedstock fractions are checked via kNN).
RANGE_CHECK: list[str] = [
    "temperature_c", "heating_rate_c_min", "reaction_time_min", "particle_size_mm",
    "cat_to_plastic", "acidity_umol_g", "si_al", "sbet_m2_g",
]


@dataclass
class ApplicabilityDomain:
    """Three-layer AD check fitted on the training feature table.

    1. *Range*: numeric inputs outside the 1st-99th percentile of the
       training data (computed among catalytic runs for catalyst properties).
    2. *Support*: number of training runs with the same catalyst family and
       reactor class (combination never or rarely seen -> extrapolation).
    3. *Distance*: mean distance to the k nearest training runs in the scaled
       feature space, compared with the same statistic inside the training set
       (leave-one-out). Above the 95th percentile -> "edge", above the 99th ->
       "extrapolation".

    Attributes:
        k: neighbours for the distance statistic.
        min_support: minimum runs for a catalyst x reactor combination.
    """

    k: int = 5
    min_support: int = 10
    bounds_: dict[str, tuple[float, float]] = field(default_factory=dict)

    def fit(self, X: pd.DataFrame, meta: pd.DataFrame | None = None) -> "ApplicabilityDomain":
        """Fit on the training features; ``meta`` (same rows) is kept for neighbour look-ups."""
        self.pre_ = linear_preprocessor().fit(X)
        Xt = self.pre_.transform(X)
        self.nn_ = NearestNeighbors(n_neighbors=self.k + 1).fit(Xt)
        d, _ = self.nn_.kneighbors(Xt)
        loo = d[:, 1:].mean(axis=1)
        self.d95_, self.d99_ = np.quantile(loo, [0.95, 0.99])
        cat = X["is_catalytic"] == 1
        for c in RANGE_CHECK:
            s = X.loc[cat, c] if c in {"acidity_umol_g", "si_al", "sbet_m2_g"} else X[c]
            s = s.dropna()
            self.bounds_[c] = (float(s.quantile(0.01)), float(s.quantile(0.99)))
        self.support_ = X.groupby(["catalyst_family", "reactor_class"]).size().to_dict()
        self.categories_ = {c: set(X[c].unique()) for c in CATEGORICAL_FEATURES}
        self.meta_ = meta.reset_index(drop=True) if meta is not None else None
        return self

    def assess(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return AD status and reasons for each row of ``X``."""
        Xt = self.pre_.transform(X)
        d, _ = self.nn_.kneighbors(Xt, n_neighbors=self.k)
        dist = d.mean(axis=1)
        out = []
        for i, (_, r) in enumerate(X.iterrows()):
            reasons, severe = [], False
            for c, (lo, hi) in self.bounds_.items():
                v = r[c]
                if pd.notna(v) and (v < lo or v > hi):
                    if not (c == "cat_to_plastic" and v == 0):
                        reasons.append(f"{c}={v:g} outside data range [{lo:g}, {hi:g}]")
                        severe = True
            for c, seen in self.categories_.items():
                if r[c] not in seen:
                    reasons.append(f"{c}='{r[c]}' never seen in training")
                    severe = True
            sup = self.support_.get((r["catalyst_family"], r["reactor_class"]), 0)
            if sup < self.min_support:
                reasons.append(f"only {sup} runs with catalyst_family='{r['catalyst_family']}' in reactor '{r['reactor_class']}'")
                severe = severe or sup == 0
            if dist[i] > self.d99_:
                reasons.append(f"far from all literature runs (kNN distance {dist[i]:.2f} > p99 {self.d99_:.2f})")
                severe = True
            elif dist[i] > self.d95_:
                reasons.append(f"sparse region (kNN distance {dist[i]:.2f} > p95 {self.d95_:.2f})")
            status = "extrapolation" if severe else ("edge" if reasons else "in_domain")
            out.append({"ad_status": status, "knn_distance": dist[i], "ad_reasons": "; ".join(reasons)})
        return pd.DataFrame(out, index=X.index)

    def neighbours(self, X: pd.DataFrame, n: int = 5) -> list[pd.DataFrame]:
        """Nearest literature runs (with DOI and reported yields) for each query row."""
        if self.meta_ is None:
            raise ValueError("fit() was called without meta")
        d, idx = self.nn_.kneighbors(self.pre_.transform(X), n_neighbors=n)
        return [self.meta_.iloc[ix].assign(distance=dd) for dd, ix in zip(d, idx)]
