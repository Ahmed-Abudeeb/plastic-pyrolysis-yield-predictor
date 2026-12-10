"""Compositional-data transforms for product distributions (oil, gas, solid).

Yields are parts of a whole, so models are fitted on isometric log-ratio (ILR)
coordinates and predictions are mapped back with the inverse transform. This
guarantees positive yields that sum to exactly 100 wt% without post-hoc
clipping.

Zeros (e.g. no char from a fluidised bed) are replaced multiplicatively with a
small ``delta`` before taking logs. ``delta`` is chosen at the scale of the
reading error of digitised literature values (about 0.5 wt%).
"""

from __future__ import annotations

import numpy as np

DEFAULT_DELTA = 0.5  # wt%


def helmert_basis(d: int) -> np.ndarray:
    """Orthonormal (d-1, d) contrast matrix (pivot / Helmert type) for ILR.

    Row ``i`` contrasts part ``i`` against the geometric mean of parts ``i+1..d-1``.
    """
    v = np.zeros((d - 1, d))
    for i in range(d - 1):
        k = d - i - 1
        v[i, i] = np.sqrt(k / (k + 1))
        v[i, i + 1 :] = -1.0 / np.sqrt(k * (k + 1))
    return v


def close(x: np.ndarray, total: float = 100.0) -> np.ndarray:
    """Rescale each row to sum to ``total``."""
    x = np.asarray(x, dtype=float)
    return total * x / x.sum(axis=1, keepdims=True)


def replace_zeros(x: np.ndarray, delta: float = DEFAULT_DELTA, total: float = 100.0) -> np.ndarray:
    """Multiplicative zero replacement (Martín-Fernández et al., 2003).

    Zeros are set to ``delta`` and the non-zero parts are shrunk so the row
    total is preserved; ratios between non-zero parts are unchanged.
    """
    x = close(x, total)
    zero = x <= 0
    n_zero = zero.sum(axis=1, keepdims=True)
    scale = 1.0 - n_zero * delta / total
    return np.where(zero, delta, x * scale)


def ilr(x: np.ndarray, delta: float = DEFAULT_DELTA) -> np.ndarray:
    """Isometric log-ratio transform of compositions (rows) -> (n, d-1)."""
    x = replace_zeros(np.atleast_2d(x), delta)
    clr = np.log(x) - np.log(x).mean(axis=1, keepdims=True)
    return clr @ helmert_basis(x.shape[1]).T


def ilr_inv(z: np.ndarray, total: float = 100.0) -> np.ndarray:
    """Inverse ILR: coordinates (n, d-1) -> compositions summing to ``total``."""
    z = np.atleast_2d(z)
    clr = z @ helmert_basis(z.shape[1] + 1)
    e = np.exp(clr - clr.max(axis=1, keepdims=True))
    return close(e, total)
