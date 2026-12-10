"""Deterministic chemistry helpers (no fitted parameters, no literature estimates).

The theoretical elemental composition of each polymer is computed from the
stoichiometry of its repeat unit. For a blend, the mass-weighted average over
the *identified* polymer fractions is used. These are labelled ``*_theor``
because they are not measured ultimate analyses: additives, fillers, moisture
and contamination of real waste are not captured.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ATOMIC_MASS: dict[str, float] = {"C": 12.011, "H": 1.008, "O": 15.999, "Cl": 35.45}

#: Repeat-unit formulas. PE grades and PP share the (CH2)n stoichiometry.
REPEAT_UNITS: dict[str, dict[str, int]] = {
    "hdpe": {"C": 2, "H": 4},
    "ldpe": {"C": 2, "H": 4},
    "lldpe": {"C": 2, "H": 4},
    "pp": {"C": 3, "H": 6},
    "ps": {"C": 8, "H": 8},
    "pet": {"C": 10, "H": 8, "O": 4},
    "pvc": {"C": 2, "H": 3, "Cl": 1},
}


def mass_fractions(formula: dict[str, int]) -> dict[str, float]:
    """Return elemental mass fractions (wt%) of a repeat unit."""
    total = sum(ATOMIC_MASS[el] * n for el, n in formula.items())
    return {el: 100.0 * ATOMIC_MASS[el] * formula.get(el, 0) / total for el in ATOMIC_MASS}


POLYMER_ELEMENTAL: pd.DataFrame = pd.DataFrame(
    {p: mass_fractions(f) for p, f in REPEAT_UNITS.items()}
).T  # index: polymer, columns: C, H, O, Cl (wt%)


def blend_elemental(fractions: pd.DataFrame) -> pd.DataFrame:
    """Mass-weighted theoretical elemental composition of polymer blends.

    Args:
        fractions: DataFrame with one column per polymer in :data:`REPEAT_UNITS`
            (wt% of feed). Missing values are treated as 0. Rows whose polymer
            fractions sum to 0 return NaN.

    Returns:
        DataFrame with columns ``c_wt_theor``, ``h_wt_theor``, ``o_wt_theor``,
        ``cl_wt_theor`` (normalised to the identified polymer fraction) and
        ``h_to_c_molar``.
    """
    polys = list(REPEAT_UNITS)
    w = fractions[polys].fillna(0.0).to_numpy(dtype=float)
    s = w.sum(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        wn = np.where(s > 0, w / s, np.nan)
    comp = wn @ POLYMER_ELEMENTAL.loc[polys].to_numpy()
    out = pd.DataFrame(comp, columns=["c_wt_theor", "h_wt_theor", "o_wt_theor", "cl_wt_theor"], index=fractions.index)
    out["h_to_c_molar"] = (out["h_wt_theor"] / ATOMIC_MASS["H"]) / (out["c_wt_theor"] / ATOMIC_MASS["C"])
    return out
