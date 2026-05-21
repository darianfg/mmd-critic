"""Kernel functions for MMD-critic.

Provides the RBF (Gaussian) kernel and the median heuristic for selecting
its bandwidth automatically.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import pairwise_distances


def auto_gamma(X: np.ndarray, n_samples: int = 1000, random_state: int = 0) -> float:
    """Estimate an RBF gamma via the median heuristic.

    Uses ``gamma = 1 / (2 * median(d^2))`` on a random subsample of rows for
    efficiency, where ``d`` are pairwise Euclidean distances between distinct
    points. Distances of zero (self-pairs or duplicates) are filtered out
    before taking the median so they do not collapse the bandwidth to zero.

    Args:
        X: Data matrix of shape ``(n, d)``.
        n_samples: Maximum number of rows to subsample for the heuristic.
        random_state: Seed for the subsampling RNG.

    Returns:
        A strictly positive float ``gamma``.

    Raises:
        ValueError: If ``X`` is empty or has fewer than two rows, or if all
            pairwise distances within the subsample are zero (degenerate data).
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"X must be 2D, got shape {X.shape}")
    n = X.shape[0]
    if n < 2:
        raise ValueError(f"auto_gamma needs at least 2 samples, got {n}")

    if n > n_samples:
        rng = np.random.default_rng(random_state)
        idx = rng.choice(n, size=n_samples, replace=False)
        Xs = X[idx]
    else:
        Xs = X

    dists = pairwise_distances(Xs, metric="euclidean")
    iu = np.triu_indices_from(dists, k=1)
    upper = dists[iu]
    upper = upper[upper > 0]
    if upper.size == 0:
        raise ValueError("All pairwise distances are zero; cannot fit gamma.")
    median_sq = float(np.median(upper) ** 2)
    return 1.0 / (2.0 * median_sq)


def rbf_kernel(X: np.ndarray, gamma: float | None = None) -> np.ndarray:
    """Compute the RBF (Gaussian) kernel matrix on ``X``.

    ``K[i, j] = exp(-gamma * ||x_i - x_j||^2)``.

    Args:
        X: Data matrix of shape ``(n, d)``.
        gamma: Bandwidth parameter. If ``None``, computed via :func:`auto_gamma`.

    Returns:
        A symmetric kernel matrix of shape ``(n, n)`` with values in ``(0, 1]``
        and ones on the diagonal.
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError(f"X must be 2D, got shape {X.shape}")
    if gamma is None:
        gamma = auto_gamma(X)
    if gamma <= 0:
        raise ValueError(f"gamma must be > 0, got {gamma}")

    sq_dists = pairwise_distances(X, metric="sqeuclidean")
    K = np.exp(-gamma * sq_dists)
    # Symmetrize to clean up floating-point asymmetries from pairwise_distances.
    K = 0.5 * (K + K.T)
    np.fill_diagonal(K, 1.0)
    return K
