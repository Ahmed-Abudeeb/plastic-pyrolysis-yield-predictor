"""ILR transform: invertibility, closure, zero handling."""

import numpy as np
import pytest

from pyroml.compositional import close, helmert_basis, ilr, ilr_inv, replace_zeros


def test_basis_is_orthonormal_and_zero_sum():
    v = helmert_basis(3)
    np.testing.assert_allclose(v @ v.T, np.eye(2), atol=1e-12)
    np.testing.assert_allclose(v.sum(axis=1), 0, atol=1e-12)


@pytest.mark.parametrize("y", [[60, 30, 10], [95.0, 4.5, 0.5], [33.3, 33.3, 33.4]])
def test_roundtrip(y):
    y = np.array([y], float)
    np.testing.assert_allclose(ilr_inv(ilr(y)), close(y), rtol=1e-9)


def test_inverse_always_sums_to_100_and_positive():
    z = np.random.default_rng(0).normal(0, 5, (500, 2))
    out = ilr_inv(z)
    np.testing.assert_allclose(out.sum(axis=1), 100)
    assert (out > 0).all()


def test_zero_replacement_preserves_total_and_ratios():
    x = np.array([[80.0, 20.0, 0.0]])
    r = replace_zeros(x, delta=0.5)
    assert r.sum() == pytest.approx(100)
    assert r[0, 2] == 0.5
    assert r[0, 0] / r[0, 1] == pytest.approx(4.0)
