"""Tests for ``mmd_critic.pipeline``.

The brief's required integration test (3 classes × 10 images each, with
n_prototypes=2 + n_criticisms=1, verifying the output structure) is
``test_pipeline_integration_synthetic``. The remaining tests are extras
covering policy decisions made in this phase (small-class clipping, gamma
modes) and one determinism test that should catch silent regressions on
the greedy ordering.

All tests use ``fit_from_arrays`` so they don't need to run CLIP. The
end-to-end CLIP test lives in ``scripts/smoke_phase3.py``.
"""

from __future__ import annotations

import logging

import numpy as np
import pytest

from mmd_critic.pipeline import MMDCriticPipeline


def _synthetic_dataset(
    n_classes: int = 3,
    n_per_class: int = 10,
    dim: int = 8,
    seed: int = 0,
) -> tuple[np.ndarray, list[str], np.ndarray, list[str]]:
    """Build a synthetic CLIP-like dataset: cluster per class, L2-normalized."""
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((n_classes, dim)) * 3.0
    embeddings = np.vstack(
        [centers[c] + rng.standard_normal((n_per_class, dim)) for c in range(n_classes)]
    ).astype(np.float32)
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
    labels = np.repeat(np.arange(n_classes, dtype=np.int64), n_per_class)
    class_names = [f"class_{c}" for c in range(n_classes)]
    image_paths = [
        f"/fake/{class_names[int(labels[i])]}/img_{i:03d}.png"
        for i in range(labels.size)
    ]
    return embeddings, image_paths, labels, class_names


def test_pipeline_integration_synthetic():
    """Brief Phase 3 integration test: 3 classes × 10 imgs, 2 protos + 1 crit."""
    emb, paths, labels, class_names = _synthetic_dataset(3, 10)
    pipe = MMDCriticPipeline(regularizer="logdet").fit_from_arrays(
        emb, paths, labels, class_names
    )
    results = pipe.select(n_prototypes=2, n_criticisms=1)

    assert set(results.keys()) == set(class_names)
    for cls in class_names:
        r = results[cls]
        # All required fields present.
        for key in (
            "prototypes",
            "criticisms",
            "prototype_indices_global",
            "criticism_indices_global",
            "mmd_squared",
            "gamma",
            "n_class_images",
        ):
            assert key in r, f"Missing key {key!r} for class {cls!r}"
        # Counts match request.
        assert len(r["prototypes"]) == 2
        assert len(r["criticisms"]) == 1
        assert len(r["prototype_indices_global"]) == 2
        assert len(r["criticism_indices_global"]) == 1
        # Path <-> global-index mapping is consistent.
        for path, idx in zip(r["prototypes"], r["prototype_indices_global"]):
            assert path == paths[idx]
        for path, idx in zip(r["criticisms"], r["criticism_indices_global"]):
            assert path == paths[idx]
        # All selected images come from the class being summarized.
        for idx in r["prototype_indices_global"] + r["criticism_indices_global"]:
            assert paths[idx].startswith(f"/fake/{cls}/")
        # Prototypes and criticisms are disjoint within the class.
        assert not (
            set(r["prototype_indices_global"]) & set(r["criticism_indices_global"])
        )
        # mmd_squared is a finite float (may be small/negative on synthetic data).
        assert isinstance(r["mmd_squared"], float)
        assert np.isfinite(r["mmd_squared"])
        assert r["n_class_images"] == 10


def test_pipeline_determinism():
    """Same inputs + same params must yield identical selections."""
    emb, paths, labels, class_names = _synthetic_dataset(3, 12, seed=1)

    r1 = (
        MMDCriticPipeline(regularizer="logdet")
        .fit_from_arrays(emb, paths, labels, class_names)
        .select(n_prototypes=3, n_criticisms=2)
    )
    r2 = (
        MMDCriticPipeline(regularizer="logdet")
        .fit_from_arrays(emb.copy(), list(paths), labels.copy(), list(class_names))
        .select(n_prototypes=3, n_criticisms=2)
    )

    assert r1.keys() == r2.keys()
    for cls in r1:
        assert r1[cls]["prototypes"] == r2[cls]["prototypes"]
        assert r1[cls]["criticisms"] == r2[cls]["criticisms"]
        assert r1[cls]["prototype_indices_global"] == r2[cls]["prototype_indices_global"]
        assert r1[cls]["criticism_indices_global"] == r2[cls]["criticism_indices_global"]
        assert r1[cls]["mmd_squared"] == r2[cls]["mmd_squared"]
        assert r1[cls]["gamma"] == r2[cls]["gamma"]


def test_pipeline_clips_small_classes(caplog):
    """Class with fewer images than requested: keep prototypes, log INFO."""
    emb, paths, labels, class_names = _synthetic_dataset(2, n_per_class=4)
    pipe = MMDCriticPipeline().fit_from_arrays(emb, paths, labels, class_names)

    with caplog.at_level(logging.INFO, logger="mmd_critic.pipeline"):
        results = pipe.select(n_prototypes=5, n_criticisms=2)

    # 4 imgs/class, requested 5+2=7. Clip to 4 prototypes + 0 criticisms.
    for cls in class_names:
        assert len(results[cls]["prototypes"]) == 4
        assert len(results[cls]["criticisms"]) == 0
    assert any("reducing to" in rec.message for rec in caplog.records), (
        "Expected an INFO log explaining the clip."
    )


def test_pipeline_drops_nan_embeddings(caplog):
    emb, paths, labels, class_names = _synthetic_dataset(2, n_per_class=5)
    # Corrupt 2 embeddings (one per class).
    emb[0] = np.nan
    emb[7] = np.nan

    with caplog.at_level(logging.WARNING, logger="mmd_critic.pipeline"):
        pipe = MMDCriticPipeline().fit_from_arrays(emb, paths, labels, class_names)

    assert pipe.embeddings.shape[0] == 8
    assert len(pipe.image_paths) == 8
    # The dropped paths must be gone.
    assert paths[0] not in pipe.image_paths
    assert paths[7] not in pipe.image_paths
    assert any("Dropping 2" in rec.message for rec in caplog.records)


def test_pipeline_explicit_gamma_used_for_all_classes():
    emb, paths, labels, class_names = _synthetic_dataset(2, 10)
    pipe = MMDCriticPipeline(gamma=0.7).fit_from_arrays(
        emb, paths, labels, class_names
    )
    results = pipe.select(n_prototypes=2, n_criticisms=1)
    for cls in results:
        assert results[cls]["gamma"] == 0.7


def test_pipeline_per_class_gamma_differs_when_scales_differ():
    """With per_class_gamma=True, tight and wide clusters get different γ."""
    rng = np.random.default_rng(0)
    centers = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float32)
    tight = centers[0] + 0.01 * rng.standard_normal((20, 3)).astype(np.float32)
    wide = centers[1] + 1.0 * rng.standard_normal((20, 3)).astype(np.float32)
    emb = np.vstack([tight, wide])
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    labels = np.array([0] * 20 + [1] * 20, dtype=np.int64)
    class_names = ["tight", "wide"]
    paths = [
        f"/fake/{class_names[int(labels[i])]}/img_{i:03d}.png"
        for i in range(len(labels))
    ]

    pipe = MMDCriticPipeline(per_class_gamma=True).fit_from_arrays(
        emb, paths, labels, class_names
    )
    results = pipe.select(n_prototypes=3, n_criticisms=2)

    # Tight cluster -> small median distance -> large γ; wide cluster -> small γ.
    assert results["tight"]["gamma"] > results["wide"]["gamma"]


def test_pipeline_rejects_select_before_fit():
    pipe = MMDCriticPipeline()
    with pytest.raises(RuntimeError):
        pipe.select(n_prototypes=2, n_criticisms=1)


def test_pipeline_rejects_conflicting_gamma_config():
    with pytest.raises(ValueError):
        MMDCriticPipeline(gamma=0.5, per_class_gamma=True)


def test_pipeline_rejects_bad_regularizer():
    with pytest.raises(ValueError):
        MMDCriticPipeline(regularizer="invalid")
