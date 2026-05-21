"""Tests for ``mmd_critic.kernels``."""

from __future__ import annotations

import numpy as np
import pytest

from mmd_critic.kernels import auto_gamma, rbf_kernel


def test_rbf_kernel_symmetric_diagonal_one_and_in_unit_interval():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((40, 8))

    K = rbf_kernel(X, gamma=0.3)

    assert K.shape == (40, 40)
    # Symmetric (exact, since we symmetrize internally).
    np.testing.assert_allclose(K, K.T, atol=0.0)
    # Diagonal of ones.
    np.testing.assert_allclose(np.diag(K), 1.0, atol=1e-12)
    # Values strictly positive and bounded above by 1.
    assert np.all(K > 0.0)
    assert np.all(K <= 1.0 + 1e-12)


def test_rbf_kernel_identical_rows_yield_all_ones():
    # If every row of X is identical, all pairwise distances are zero, so
    # K = exp(0) = 1 everywhere.
    X = np.tile(np.array([[1.0, 2.0, 3.0]]), (10, 1))
    K = rbf_kernel(X, gamma=0.5)
    np.testing.assert_allclose(K, np.ones((10, 10)), atol=1e-12)


def test_auto_gamma_returns_positive_float():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((100, 5))
    gamma = auto_gamma(X)
    assert isinstance(gamma, float)
    assert gamma > 0.0
    assert np.isfinite(gamma)


def test_auto_gamma_used_when_gamma_none_matches_explicit_call():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((30, 4))
    gamma = auto_gamma(X)
    K_auto = rbf_kernel(X, gamma=None)
    K_explicit = rbf_kernel(X, gamma=gamma)
    np.testing.assert_allclose(K_auto, K_explicit, atol=1e-12)


def test_auto_gamma_rejects_degenerate_input():
    # All-zero pairwise distances -> cannot compute a meaningful bandwidth.
    X = np.zeros((5, 3))
    with pytest.raises(ValueError):
        auto_gamma(X)
