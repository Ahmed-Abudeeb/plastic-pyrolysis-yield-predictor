"""Feature matrices and preprocessing pipelines."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from pyroml.compositional import ilr
from pyroml.config import (
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    CONVENTION_FEATURES,
    CURATED_CSV,
    FEATURES,
    GROUP_COL,
    NUMERIC_FEATURES,
    YIELD_COLS,
)

#: Right-skewed, strictly non-negative variables that get a log1p transform for
#: distance/gradient-based models (ridge, GP, MLP). Trees are invariant to it.
LOG_FEATURES: list[str] = [
    "heating_rate_c_min",
    "reaction_time_min",
    "particle_size_mm",
    "cat_to_plastic",
    "si_al",
    "acidity_umol_g",
]


def load_curated(path=CURATED_CSV) -> pd.DataFrame:
    """Read the curated CSV with stable dtypes."""
    df = pd.read_csv(path)
    for c in CATEGORICAL_FEATURES:
        df[c] = df[c].fillna("unknown").astype(str)
    return df


def oil_task(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Rows/targets for the single-output oil-yield task."""
    d = df[df["use_oil_model"]].reset_index(drop=True)
    return d[FEATURES], d["oil_yield_wt"].to_numpy(float), d[GROUP_COL].to_numpy()


def distribution_task(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Rows/targets for the 3-product task.

    Returns:
        X, Y_wt (n, 3) closed to 100 wt% in order oil, gas, solid, Z = ILR(Y), groups.
    """
    d = df[df["use_distribution_model"]].reset_index(drop=True)
    y = d[YIELD_COLS].to_numpy(float)
    y = 100.0 * y / y.sum(axis=1, keepdims=True)
    return d[FEATURES], y, ilr(y), d[GROUP_COL].to_numpy()


def _log1p_nonneg(x: np.ndarray) -> np.ndarray:
    return np.log1p(np.clip(x, 0, None))


def linear_preprocessor() -> ColumnTransformer:
    """Median-impute (+ missing indicators), log-transform skewed variables, scale, one-hot."""
    log_cols = [c for c in NUMERIC_FEATURES if c in LOG_FEATURES]
    lin_cols = [c for c in NUMERIC_FEATURES if c not in LOG_FEATURES]
    num_pipe = lambda log: make_pipeline(  # noqa: E731
        *( [FunctionTransformer(_log1p_nonneg, feature_names_out="one-to-one")] if log else [] ),
        SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
        StandardScaler(),
    )
    return ColumnTransformer(
        [
            ("num_log", num_pipe(True), log_cols),
            ("num", num_pipe(False), lin_cols + BINARY_FEATURES + CONVENTION_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ],
        verbose_feature_names_out=False,
    )


def tree_preprocessor() -> ColumnTransformer:
    """Keep NaN (handled natively by the tree learners) and one-hot the categoricals."""
    return ColumnTransformer(
        [
            ("num", "passthrough", NUMERIC_FEATURES + BINARY_FEATURES + CONVENTION_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ],
        verbose_feature_names_out=False,
    )


def make_pipeline_for(pre: ColumnTransformer, est) -> Pipeline:
    """Pipeline helper with named steps ``pre`` and ``model``."""
    return Pipeline([("pre", pre), ("model", est)])
