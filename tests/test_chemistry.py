"""Stoichiometric elemental composition."""

import pandas as pd
import pytest

from pyroml.chemistry import POLYMER_ELEMENTAL, blend_elemental


def test_known_polymer_compositions():
    assert POLYMER_ELEMENTAL.loc["hdpe", "C"] == pytest.approx(85.63, abs=0.02)
    assert POLYMER_ELEMENTAL.loc["ps", "C"] == pytest.approx(92.26, abs=0.02)
    assert POLYMER_ELEMENTAL.loc["pet", "O"] == pytest.approx(33.30, abs=0.02)
    assert POLYMER_ELEMENTAL.loc["pvc", "Cl"] == pytest.approx(56.72, abs=0.02)
    assert POLYMER_ELEMENTAL.sum(axis=1).round(6).eq(100).all()


def test_blend_hc_ratio():
    f = pd.DataFrame([{"hdpe": 100}, {"ps": 100}, {"hdpe": 50, "ps": 50}, {}]).reindex(
        columns=["hdpe", "ldpe", "lldpe", "pp", "ps", "pet", "pvc"])
    out = blend_elemental(f)
    assert out.loc[0, "h_to_c_molar"] == pytest.approx(2.0, abs=1e-3)
    assert out.loc[1, "h_to_c_molar"] == pytest.approx(1.0, abs=1e-3)
    assert 1.0 < out.loc[2, "h_to_c_molar"] < 2.0
    assert out.loc[3].isna().all()
