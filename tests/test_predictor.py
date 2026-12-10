"""End-to-end checks on the saved deployment artefact (skipped if not trained)."""

import pandas as pd
import pytest

from pyroml.predictor import ARTEFACT, PyrolysisPredictor


@pytest.fixture(scope="module")
def pred():
    if not ARTEFACT.exists():
        pytest.skip("predictor not trained; run `python -m pyroml.predictor`")
    return PyrolysisPredictor.load()


BASE = {"pp_wt": 100, "is_waste": 0, "temperature_c": 450, "heating_rate_c_min": 10, "reaction_time_min": 60,
        "particle_size_mm": 3, "reactor_class": "batch", "operation_mode": "batch", "catalyst_family": "none"}


def test_prediction_is_closed_and_ordered(pred):
    out = pred.predict(pd.DataFrame([BASE]))
    r = out.iloc[0]
    assert r[["oil", "gas", "solid"]].sum() == pytest.approx(100, abs=1e-6)
    for p in ("oil", "gas", "solid", "oil_direct"):
        assert r[f"{p}_lo"] <= r[p] <= r[f"{p}_hi"]
    assert r["ad_status"] in {"in_domain", "edge"}


def test_extrapolation_is_flagged(pred):
    far = {**BASE, "temperature_c": 1100, "reaction_time_min": 2000}
    assert pred.predict(pd.DataFrame([far])).iloc[0]["ad_status"] == "extrapolation"


def test_optimizer_respects_domain(pred):
    from pyroml.optimize import optimize

    best = optimize(pred, {"hdpe_wt": 100, "is_waste": 1, "particle_size_mm": 3}, target="oil", n_samples=600, top_k=3)
    assert len(best) >= 1
    assert (best["ad_status"] != "extrapolation").all()
    assert best["oil"].is_monotonic_decreasing


def test_optimizer_catalytic_candidates_have_catalyst(pred):
    from pyroml.optimize import optimize

    best = optimize(pred, {"hdpe_wt": 100, "is_waste": 1}, target="gas", n_samples=600, top_k=5)
    cat = best[best["catalyst_family"] != "none"]
    assert (cat["cat_to_plastic"] > 0).all()
