"""Integrity and provenance invariants of the curated dataset."""

import re

import numpy as np

from pyroml.build_dataset import classify_catalyst
from pyroml.config import POLYMER_COLS, YIELD_COLS

DOI_RE = re.compile(r"^10\.\d{4,9}/\S+$")


def test_every_row_has_doi_and_evidence(curated):
    assert curated["doi"].str.match(DOI_RE).all()
    assert (curated["run_label"].str.len() > 0).all()
    assert (curated["yield_evidence"].str.len() > 0).all()
    assert curated["record_id"].is_unique


def test_yields_within_physical_bounds_for_modelling_rows(curated):
    m = curated[curated["use_oil_model"]]
    assert m["oil_yield_wt"].between(0, 100).all()
    d = curated[curated["use_distribution_model"]]
    assert d[YIELD_COLS].notna().all().all()
    assert d["closure_wt"].between(90, 110).all()


def test_composition_rules(curated):
    known = curated[curated["polymer_sum_wt"].fillna(0) > 0]
    assert (known["polymer_sum_wt"] <= 100.5).all()
    assert known[POLYMER_COLS].notna().all().all()
    np.testing.assert_allclose(known[POLYMER_COLS].sum(1) + known["other_wt"], 100, atol=0.6)


def test_thermal_runs_have_no_catalyst_descriptors(curated):
    th = curated[curated["is_catalytic"] == 0]
    assert (th["cat_to_plastic"] == 0).all()
    assert th[["acidity_umol_g", "si_al", "sbet_m2_g"]].isna().all().all()
    assert (th["catalyst_family"] == "none").all()


def test_cat_to_plastic_consistent_with_reported_ratio(curated):
    c = curated.dropna(subset=["plastic_to_cat"])
    c = c[c["is_catalytic"] == 1]
    np.testing.assert_allclose(c["cat_to_plastic"] * c["plastic_to_cat"], 1.0, rtol=1e-9)


def test_catalyst_rules():
    assert classify_catalyst("Fig. 3, HZSM-5, 450 C", "") == "zsm5"
    assert classify_catalyst("Table 2, US-Y, 400 C", "NON-ZSM-5.") == "y_zeolite"
    assert classify_catalyst("Table 1, red mud", "NON-ZSM-5 catalyst") == "metal_oxide_salt"
    assert classify_catalyst("Run X7", "NON-ZSM-5.") == "other_unspecified"
