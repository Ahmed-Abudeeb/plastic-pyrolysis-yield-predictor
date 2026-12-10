"""Model zoo and the uncertainty-aware ensemble used for deployment.

Every model is an sklearn-compatible estimator that maps the raw feature
DataFrame to either one target (oil yield, wt%) or two ILR coordinates
(product distribution).
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import RidgeCV
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from pyroml.config import SEED
from pyroml.features import linear_preprocessor, make_pipeline_for, tree_preprocessor

MODEL_NAMES: list[str] = ["ridge", "random_forest", "xgboost", "lightgbm", "gaussian_process", "neural_net"]


class SeedEnsemble(BaseEstimator, RegressorMixin):
    """Average of the same estimator trained with different random seeds.

    Used for the MLP, whose results depend strongly on initialisation.
    """

    def __init__(self, estimator=None, n_members: int = 5, seed_param: str = "random_state"):
        self.estimator = estimator
        self.n_members = n_members
        self.seed_param = seed_param

    def fit(self, X, y):
        self.members_ = []
        for i in range(self.n_members):
            m = clone(self.estimator)
            _set_seed(m, self.seed_param, SEED + i)
            self.members_.append(m.fit(X, y))
        return self

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.members_], axis=0)


def _set_seed(est, name: str, value: int) -> None:
    params = {k: value for k in est.get_params() if k.endswith(name)}
    est.set_params(**params)


def _maybe_multi(est, multi_output: bool):
    return MultiOutputRegressor(est) if multi_output else est


def make_model(name: str, multi_output: bool = False):
    """Build a fresh, unfitted model pipeline.

    Args:
        name: one of :data:`MODEL_NAMES`.
        multi_output: True for the 2-D ILR target of the distribution task.
    """
    if name == "ridge":
        return make_pipeline_for(linear_preprocessor(), RidgeCV(alphas=np.logspace(-3, 3, 25)))
    if name == "random_forest":
        est = RandomForestRegressor(n_estimators=400, min_samples_leaf=2, max_features=0.5, n_jobs=-1, random_state=SEED)
        return make_pipeline_for(tree_preprocessor(), est)
    if name == "xgboost":
        est = XGBRegressor(
            n_estimators=600, learning_rate=0.03, max_depth=5, min_child_weight=3, subsample=0.8,
            colsample_bytree=0.7, reg_lambda=1.0, tree_method="hist", n_jobs=4, random_state=SEED,
        )
        return make_pipeline_for(tree_preprocessor(), est)  # XGBoost handles 2-D targets natively
    if name == "lightgbm":
        est = LGBMRegressor(
            # Selected on CV shuffles (seeds 11-13) disjoint from the reported ones (0-2); see README.
            n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=20, subsample=0.8,
            subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0, n_jobs=4, random_state=SEED, verbose=-1,
        )
        return make_pipeline_for(tree_preprocessor(), _maybe_multi(est, multi_output))
    if name == "gaussian_process":
        kernel = ConstantKernel(1.0, (1e-2, 1e2)) * Matern(length_scale=3.0, length_scale_bounds=(1e-1, 1e3), nu=2.5) \
            + WhiteKernel(0.3, (1e-3, 1e1))
        est = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=1, random_state=SEED)
        return make_pipeline_for(linear_preprocessor(), _maybe_multi(est, multi_output))
    if name == "neural_net":
        mlp = MLPRegressor(
            hidden_layer_sizes=(128, 64), alpha=1e-2, learning_rate_init=1e-3, max_iter=3000,
            early_stopping=True, validation_fraction=0.15, n_iter_no_change=50, random_state=SEED,
        )
        est = TransformedTargetRegressor(regressor=mlp, transformer=StandardScaler())
        return make_pipeline_for(linear_preprocessor(), SeedEnsemble(est, n_members=5))
    raise ValueError(f"unknown model {name!r}")


class GroupBootstrapEnsemble(BaseEstimator, RegressorMixin):
    """Bagging with *source papers* as the resampling unit.

    Resampling whole papers (rather than rows) makes member disagreement
    reflect between-laboratory variability, which dominates the error of
    literature-compiled data. ``predict_dist`` returns the member mean and
    standard deviation; the std is later calibrated with conformal prediction.

    Args:
        base_factory: zero-argument callable that returns a fresh estimator.
        n_members: number of bootstrap members.
        random_state: seed for the group resampling.
    """

    def __init__(self, base_factory: Callable[[], object] | None = None, n_members: int = 20, random_state: int = SEED):
        self.base_factory = base_factory
        self.n_members = n_members
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: np.ndarray, groups: np.ndarray):
        rng = np.random.default_rng(self.random_state)
        uniq = np.unique(groups)
        idx_by_group = {g: np.flatnonzero(groups == g) for g in uniq}
        self.members_ = []
        for _ in range(self.n_members):
            pick = rng.choice(uniq, size=len(uniq), replace=True)
            idx = np.concatenate([idx_by_group[g] for g in pick])
            self.members_.append(self.base_factory().fit(X.iloc[idx], y[idx]))
        return self

    def predict_members(self, X: pd.DataFrame) -> np.ndarray:
        """Member predictions, shape (n_members, n_samples[, n_outputs])."""
        return np.stack([m.predict(X) for m in self.members_])

    def predict_dist(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        p = self.predict_members(X)
        return p.mean(axis=0), p.std(axis=0, ddof=1)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.predict_members(X).mean(axis=0)
