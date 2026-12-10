"""Grouped CV leaves no paper on both sides; models produce valid outputs."""

import numpy as np
import pytest

from pyroml.compositional import ilr_inv
from pyroml.evaluate import conformal_scale, splitter
from pyroml.features import distribution_task, oil_task
from pyroml.models import MODEL_NAMES, GroupBootstrapEnsemble, make_model


def test_grouped_split_has_no_paper_leakage(curated):
    X, y, g = oil_task(curated)
    for tr, te in splitter(0).split(X, y, g):
        assert not set(g[tr]) & set(g[te])


@pytest.mark.parametrize("name", [m for m in MODEL_NAMES if m != "gaussian_process"])
def test_models_fit_and_predict_distribution(curated, name):
    X, Y, Z, g = distribution_task(curated)
    sub = np.arange(0, len(X), 4)
    m = make_model(name, multi_output=True).fit(X.iloc[sub], Z[sub])
    P = ilr_inv(m.predict(X.iloc[:20]))
    np.testing.assert_allclose(P.sum(1), 100)


def test_group_bootstrap_spread_positive(curated):
    X, y, g = oil_task(curated)
    ens = GroupBootstrapEnsemble(lambda: make_model("lightgbm"), n_members=4).fit(X, y, g)
    mu, sd = ens.predict_dist(X.iloc[:10])
    assert mu.shape == sd.shape == (10,)
    assert (sd > 0).all()


def test_conformal_quantile_finite_sample():
    s = np.arange(1, 101, dtype=float)
    assert conformal_scale(s, alpha=0.1) == 91.0
