"""Tests for ``mmd_critic.core``.

These cover the six properties listed in the project brief:

1. Submodularity of marginal gains for the paper's ``J_b`` surrogate.
2. The first greedy prototype equals ``argmax_i colsum[i] − |K[i,i]|``.
3. ``select_prototypes`` beats random selection on ``mmd_squared`` in ≥95% of
   trials.
4. The witness function summed over the dataset has expectation zero when
   prototypes are a uniform random subsample (the property hinted at in the
   brief).
5. ``select_criticisms`` returns unique indices disjoint from the prototypes.
6. ``logdet`` criticisms are more diverse than ``none`` criticisms.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import pairwise_distances

from mmd_critic.core import (
    mmd_squared,
    select_criticisms,
    select_prototypes,
    witness_function,
)
from mmd_critic.kernels import rbf_kernel


def _J_b(K: np.ndarray, S) -> float:
    """Reference implementation of J_b (Eq. 6 of Kim et al. 2016).

    J_b(S) = (2 / (n m)) Σ_{i∈[n], j∈S} K[i,j] − (1 / m²) Σ_{i,j∈S} K[i,j].
    """
    S = np.asarray(S, dtype=int)
    n = K.shape[0]
    m = S.size
    return 2.0 / (n * m) * K[:, S].sum() - K[np.ix_(S, S)].sum() / (m * m)


def _mean_upper_triangle(M: np.ndarray) -> float:
    iu = np.triu_indices_from(M, k=1)
    return float(M[iu].mean())


def test_submodularity_marginal_gains_diminish():
    # RBF kernel on random points -> strictly positive PSD K. Theorem 1 of
    # Kim et al. 2016 guarantees J_b is monotone submodular for any PSD K, so
    # the marginal gain of adding a fixed candidate x to a growing chain S
    # should be non-increasing in |S|.
    rng = np.random.default_rng(42)
    n = 50
    X = rng.standard_normal((n, 5))
    K = rbf_kernel(X, gamma=0.5)

    perm = rng.permutation(n)
    x = int(perm[0])
    chain = [int(i) for i in perm[1:9]]  # 8 base elements, none equal to x

    deltas = [
        _J_b(K, chain[:k] + [x]) - _J_b(K, chain[:k])
        for k in range(1, len(chain) + 1)
    ]

    for i in range(len(deltas) - 1):
        assert deltas[i] + 1e-9 >= deltas[i + 1], (
            f"Submodularity violated between |S|={i + 1} and |S|={i + 2}: "
            f"Δ={deltas[i]:.6g} then Δ={deltas[i + 1]:.6g}"
        )


def test_first_prototype_matches_closed_form():
    # With |S|=0 the BRIEF's greedy increment reduces to
    #     Δ(c) = colsum[c] − |K[c, c]|,
    # so the first prototype must be argmax of that quantity.
    rng = np.random.default_rng(0)
    n = 40
    A = rng.standard_normal((n, n))
    K = A @ A.T  # PSD

    colsum = (2.0 / n) * K.sum(axis=0)
    expected = int(np.argmax(colsum - np.abs(np.diag(K))))

    chosen = select_prototypes(K, num_prototypes=1)
    assert chosen.shape == (1,)
    assert int(chosen[0]) == expected


def test_select_prototypes_beats_random_on_mmd_squared():
    # Greedy MMD-critic should beat a uniformly random subset of the same
    # size in ≥95 out of 100 trials.
    rng = np.random.default_rng(0)
    n = 80
    X = rng.standard_normal((n, 5))
    K = rbf_kernel(X, gamma=0.5)
    m = 8

    greedy = select_prototypes(K, num_prototypes=m)
    greedy_mmd = mmd_squared(K, greedy)

    wins = 0
    for _ in range(100):
        rand = rng.choice(n, size=m, replace=False)
        if greedy_mmd < mmd_squared(K, rand):
            wins += 1
    assert wins >= 95, f"Greedy beat random in only {wins}/100 trials"


def test_witness_sum_is_zero_in_expectation_over_random_prototypes():
    # If prototypes are sampled uniformly at random, E[Σ_i w(x_i)] = 0:
    #   Σ_i w(x_i) = K_total / n − (1/m) Σ_{p∈P} colsum(p),
    #   E[(1/m) Σ_{p∈P} colsum(p)] = mean_i colsum(i) = K_total / n.
    # We check this Monte-Carlo style and ask that the mean is within
    # 4 standard errors of zero (very loose; flakes once in ~15k runs).
    rng = np.random.default_rng(7)
    n = 30
    X = rng.standard_normal((n, 4))
    K = rbf_kernel(X, gamma=0.5)
    m = 5
    n_trials = 1000

    sums = np.empty(n_trials)
    for t in range(n_trials):
        protos = rng.choice(n, size=m, replace=False)
        sums[t] = witness_function(K, protos).sum()

    mean = float(sums.mean())
    se = float(sums.std(ddof=1)) / np.sqrt(n_trials)
    assert abs(mean) <= 4.0 * se, f"E[Σw] should be 0; got mean={mean:.4g}, se={se:.4g}"


def test_criticisms_unique_and_disjoint_from_prototypes():
    rng = np.random.default_rng(3)
    n = 30
    X = rng.standard_normal((n, 4))
    K = rbf_kernel(X, gamma=0.5)

    protos = select_prototypes(K, num_prototypes=5)
    crits = select_criticisms(K, protos, num_criticisms=5)

    assert crits.shape == (5,)
    # No duplicates among criticisms.
    assert len(np.unique(crits)) == crits.size
    # No overlap with prototypes.
    assert np.intersect1d(crits, protos).size == 0


def test_logdet_criticisms_more_diverse_than_none():
    # The logdet regularizer should spread criticisms out in input space; the
    # plain |w| version ('none') tends to cluster on the highest-witness mode.
    # We check this on a deliberately multi-modal dataset where the contrast
    # is pronounced.
    rng = np.random.default_rng(1)
    # Three Gaussian blobs in 2D — one of them under-represented by the
    # prototypes, which makes |w| high all over that blob, so 'none' will pick
    # near-duplicates within it while logdet picks across blobs/modes.
    centers = np.array([[0.0, 0.0], [6.0, 0.0], [0.0, 6.0]])
    sizes = [40, 40, 40]
    Xs = []
    for c, s in zip(centers, sizes):
        Xs.append(c + 0.4 * rng.standard_normal((s, 2)))
    X = np.vstack(Xs)
    n = X.shape[0]

    K = rbf_kernel(X, gamma=0.5)
    protos = select_prototypes(K, num_prototypes=3)
    n_crit = 6

    crit_logdet = select_criticisms(K, protos, n_crit, regularizer="logdet")
    crit_none = select_criticisms(K, protos, n_crit, regularizer="none")

    d_logdet = _mean_upper_triangle(pairwise_distances(X[crit_logdet]))
    d_none = _mean_upper_triangle(pairwise_distances(X[crit_none]))

    assert d_logdet > d_none, (
        f"Expected logdet criticisms to be more diverse than 'none': "
        f"d_logdet={d_logdet:.4f}, d_none={d_none:.4f}"
    )
    # Sanity: both should also exclude protos and be unique.
    assert np.intersect1d(crit_logdet, protos).size == 0
    assert np.intersect1d(crit_none, protos).size == 0
    assert np.unique(crit_logdet).size == n_crit
    assert np.unique(crit_none).size == n_crit
    assert n == sum(sizes)
