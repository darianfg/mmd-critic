"""MMD-critic core algorithms (NumPy only).

Implements the greedy prototype and criticism selection described in
Kim, Khanna, Koyejo, "Examples are not Enough, Learn to Criticize! Criticism
for Interpretability", NeurIPS 2016.

Reference implementations consulted:
    - BeenKim/MMD-critic (original, paper-faithful arithmetic).
    - maxidl/MMD-critic (clean structure and logdet regularizer).
"""

from __future__ import annotations

import numpy as np

# Small ridge added on the diagonal before inverting and inside ``log`` for the
# logdet regularizer. Keeps the Schur complement strictly positive against
# floating-point noise when criticism candidates are near-duplicates.
_LOGDET_EPS = 1e-8


def _resolve_candidates(
    K: np.ndarray, candidate_indices: np.ndarray | None
) -> np.ndarray:
    """Return a 1D int array of valid candidate row indices into ``K``."""
    n = K.shape[0]
    if candidate_indices is None:
        return np.arange(n, dtype=np.int64)
    cands = np.unique(np.asarray(candidate_indices, dtype=np.int64))
    if cands.size == 0:
        raise ValueError("candidate_indices is empty")
    if cands.min() < 0 or cands.max() >= n:
        raise ValueError(
            f"candidate_indices out of range for K of size {n}: "
            f"[{cands.min()}, {cands.max()}]"
        )
    return cands


def select_prototypes(
    K: np.ndarray,
    num_prototypes: int,
    candidate_indices: np.ndarray | None = None,
) -> np.ndarray:
    """Greedy submodular selection of prototypes (Algorithm 1 of the paper).

    Maximizes the linear-MMD surrogate ``J_b(S)`` (Eq. 6) using the greedy
    increment form from BeenKim/MMD-critic:

        colsum[c] = (2 / n) * sum_i K[i, c]
        first step:        Δ(c) = colsum[c] - |K[c, c]|
        subsequent steps:  Δ(c) = colsum[c]
                                  - (2 * sum_{s in S} K[s, c] + K[c, c])
                                    / (|S| + 1)

    ``n`` is always ``K.shape[0]`` (the full dataset for this class), so that
    the surrogate compares the prototype set against the full empirical
    distribution regardless of the candidate pool.

    Args:
        K: Symmetric PSD kernel matrix of shape ``(n, n)``.
        num_prototypes: Number of prototypes to select.
        candidate_indices: Optional subset of row indices to choose from. If
            ``None``, all rows are eligible.

    Returns:
        A 1D ``int64`` array of length ``num_prototypes`` with selected indices
        in the original coordinate system of ``K``. Order is the order of
        greedy selection.

    Raises:
        ValueError: If ``num_prototypes`` is non-positive or exceeds the number
            of candidates, or if shape constraints are violated.
    """
    if K.ndim != 2 or K.shape[0] != K.shape[1]:
        raise ValueError(f"K must be a square 2D matrix, got shape {K.shape}")
    if num_prototypes <= 0:
        raise ValueError(f"num_prototypes must be > 0, got {num_prototypes}")

    n = K.shape[0]
    cands = _resolve_candidates(K, candidate_indices)
    if num_prototypes > cands.size:
        raise ValueError(
            f"num_prototypes={num_prototypes} > number of candidates={cands.size}"
        )

    colsum = (2.0 / n) * K.sum(axis=0)
    K_diag = np.diag(K)

    selected: list[int] = []
    selected_mask = np.zeros(n, dtype=bool)

    # avail_mask: candidates not yet picked. Boolean mask over `cands`.
    avail = np.ones(cands.size, dtype=bool)

    # Running sum_{s in S} K[s, c] for every c in the dataset (length n).
    # Updated incrementally each step by adding K[new_s, :].
    K_S_sum_to_c = np.zeros(n, dtype=np.float64)

    for step in range(num_prototypes):
        avail_idx = cands[avail]  # global indices still up for grabs

        if step == 0:
            # First step: Δ(c) = colsum[c] - |K[c, c]|.
            gains = colsum[avail_idx] - np.abs(K_diag[avail_idx])
        else:
            # Δ(c) = colsum[c] - (2 * Σ_{s∈S} K[s, c] + K[c, c]) / (|S| + 1).
            gains = colsum[avail_idx] - (
                2.0 * K_S_sum_to_c[avail_idx] + K_diag[avail_idx]
            ) / (len(selected) + 1)

        best_local = int(np.argmax(gains))
        best_global = int(avail_idx[best_local])

        selected.append(best_global)
        selected_mask[best_global] = True
        # Mark that global index unavailable: find its position in `cands`.
        # Faster than np.where because we know it's in `avail_idx`.
        pos = int(np.searchsorted(cands, best_global))
        avail[pos] = False

        K_S_sum_to_c += K[best_global, :]

    return np.asarray(selected, dtype=np.int64)


def witness_function(
    K: np.ndarray, prototype_indices: np.ndarray
) -> np.ndarray:
    """Empirical witness function w(x) = μ_P(x) − μ_Q(x).

    For every dataset point ``x_i``:

        w(x_i) = (1 / n) * Σ_j K[i, j] − (1 / m) * Σ_{p ∈ P} K[i, p]

    Large ``|w|`` flags regions where the prototype set is a poor stand-in for
    the data — exactly the regions criticisms should highlight.

    Args:
        K: Symmetric kernel matrix of shape ``(n, n)``.
        prototype_indices: Indices of the selected prototypes.

    Returns:
        A 1D float array of length ``n`` with the witness values.
    """
    if K.ndim != 2 or K.shape[0] != K.shape[1]:
        raise ValueError(f"K must be square, got shape {K.shape}")
    protos = np.asarray(prototype_indices, dtype=np.int64)
    if protos.size == 0:
        raise ValueError("prototype_indices is empty")
    return K.mean(axis=1) - K[:, protos].mean(axis=1)


def mmd_squared(K: np.ndarray, S: np.ndarray) -> float:
    """Biased empirical MMD² between the full dataset and the subset ``S``.

        MMD²(X, X_S) = (1 / n²)   Σ_{i,j}      K[i, j]
                     − (2 / n m)  Σ_{i, s∈S}   K[i, s]
                     + (1 / m²)   Σ_{s, s'∈S}  K[s, s']

    Args:
        K: Symmetric kernel matrix of shape ``(n, n)``.
        S: Indices of the subset (e.g., selected prototypes).

    Returns:
        Scalar MMD². May be slightly negative due to floating-point cancellation
        when ``S`` is highly representative; clip downstream if needed.
    """
    if K.ndim != 2 or K.shape[0] != K.shape[1]:
        raise ValueError(f"K must be square, got shape {K.shape}")
    S = np.asarray(S, dtype=np.int64)
    if S.size == 0:
        raise ValueError("S is empty")
    n = K.shape[0]
    m = S.size

    term_xx = K.sum() / (n * n)
    term_xs = K[:, S].sum() / (n * m)
    term_ss = K[np.ix_(S, S)].sum() / (m * m)
    return float(term_xx - 2.0 * term_xs + term_ss)


def _block_inverse_update(
    K_CC_inv: np.ndarray,
    b: np.ndarray,
    c_val: float,
) -> np.ndarray:
    """Incrementally extend the inverse of K[C, C] when a new index is added.

    Given ``A_inv = K[C, C]⁻¹``, ``b = K[C, new]``, ``c_val = K[new, new]``,
    returns the inverse of the bordered matrix

        [[ A   b ],
         [ bᵀ  c ]]

    via the Schur-complement block formula. O(|C|²) per update.
    """
    Ainv_b = K_CC_inv @ b
    schur = c_val - b @ Ainv_b
    if schur < _LOGDET_EPS:
        schur = _LOGDET_EPS
    inv_s = 1.0 / schur

    k = K_CC_inv.shape[0]
    out = np.empty((k + 1, k + 1), dtype=np.float64)
    out[:k, :k] = K_CC_inv + np.outer(Ainv_b, Ainv_b) * inv_s
    out[:k, k] = -Ainv_b * inv_s
    out[k, :k] = -Ainv_b * inv_s
    out[k, k] = inv_s
    return out


def select_criticisms(
    K: np.ndarray,
    prototype_indices: np.ndarray,
    num_criticisms: int,
    regularizer: str = "logdet",
    candidate_indices: np.ndarray | None = None,
) -> np.ndarray:
    """Greedy selection of criticisms via regularized witness magnitude.

    Implements Eq. 9–10 of the paper. For each candidate ``c`` (drawn from the
    pool, excluding prototypes), the score at step ``t`` is

        score(c) = |w(c)| + r(c | C_t)

    where ``C_t`` are the criticisms already selected at step ``t`` and ``r``
    is the regularizer increment:

        * ``'logdet'``: log of the Schur complement of ``K[C_t ∪ {c}, …]``
          relative to ``K[C_t, C_t]`` — equivalent to the increment of
          ``log det K[C_t ∪ {c}, C_t ∪ {c}]``. Encourages diversity.
        * ``'none'``: zero. Pure ``|w|`` ranking.

    ``K[C_t, C_t]⁻¹`` is maintained incrementally using a block formula so
    each new criticism costs O(|C_t|²) rather than O(|C_t|³).

    Args:
        K: Symmetric kernel matrix of shape ``(n, n)``.
        prototype_indices: Indices of selected prototypes; excluded from the
            candidate pool so prototypes are never picked as criticisms too.
        num_criticisms: Number of criticisms to select.
        regularizer: ``'logdet'`` (recommended) or ``'none'``.
        candidate_indices: Optional subset of row indices to choose from. If
            ``None``, all rows except prototypes are eligible.

    Returns:
        A 1D ``int64`` array of length ``num_criticisms`` with selected
        indices, in greedy-selection order.

    Raises:
        ValueError: On invalid arguments (bad shape, unknown regularizer,
            too few candidates, etc.).
    """
    if K.ndim != 2 or K.shape[0] != K.shape[1]:
        raise ValueError(f"K must be square, got shape {K.shape}")
    if num_criticisms <= 0:
        raise ValueError(f"num_criticisms must be > 0, got {num_criticisms}")
    if regularizer not in ("logdet", "none"):
        raise ValueError(f"Unknown regularizer {regularizer!r}; use 'logdet' or 'none'")

    protos = np.unique(np.asarray(prototype_indices, dtype=np.int64))
    n = K.shape[0]
    if protos.size and (protos.min() < 0 or protos.max() >= n):
        raise ValueError(f"prototype_indices out of range for K of size {n}")

    base_cands = _resolve_candidates(K, candidate_indices)
    # Prototypes can never also be criticisms.
    cands = np.setdiff1d(base_cands, protos, assume_unique=False)
    if num_criticisms > cands.size:
        raise ValueError(
            f"num_criticisms={num_criticisms} > available candidates={cands.size}"
        )

    abs_w = np.abs(witness_function(K, protos))
    K_diag = np.diag(K)

    if regularizer == "none":
        # No diversity term — greedy reduces to top-k by |w(c)|.
        scores = abs_w[cands]
        order = np.argsort(-scores, kind="stable")[:num_criticisms]
        return cands[order].astype(np.int64)

    # 'logdet' regularizer with incremental inverse update.
    selected: list[int] = []
    avail = np.ones(cands.size, dtype=bool)
    K_CC_inv = np.zeros((0, 0), dtype=np.float64)

    for step in range(num_criticisms):
        avail_pos = np.flatnonzero(avail)
        avail_global = cands[avail_pos]

        if step == 0:
            # log det K[{c}, {c}] = log K[c, c].
            log_term = np.log(np.maximum(K_diag[avail_global], _LOGDET_EPS))
        else:
            C = np.asarray(selected, dtype=np.int64)
            K_aC = K[np.ix_(avail_global, C)]              # (|avail|, |C|)
            tmp = K_aC @ K_CC_inv                          # (|avail|, |C|)
            # Schur diagonal: K[c,c] − K[c,C] @ K_CC⁻¹ @ K[C,c].
            schur = K_diag[avail_global] - np.einsum("ij,ij->i", tmp, K_aC)
            log_term = np.log(np.maximum(schur, _LOGDET_EPS))

        scores = abs_w[avail_global] + log_term
        best_local = int(np.argmax(scores))
        best_global = int(avail_global[best_local])
        avail[avail_pos[best_local]] = False

        # Extend K_CC_inv with the newly added index.
        if step == 0:
            K_CC_inv = np.array(
                [[1.0 / max(K_diag[best_global], _LOGDET_EPS)]], dtype=np.float64
            )
        else:
            C = np.asarray(selected, dtype=np.int64)
            b = K[C, best_global]
            K_CC_inv = _block_inverse_update(
                K_CC_inv, b, float(K_diag[best_global])
            )
        selected.append(best_global)

    return np.asarray(selected, dtype=np.int64)
