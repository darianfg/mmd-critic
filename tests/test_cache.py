"""Tests for ``mmd_critic.cache``."""

from __future__ import annotations

import numpy as np
from PIL import Image

from mmd_critic.cache import (
    _dataset_fingerprint,
    get_cache_path,
    load_embeddings,
    save_embeddings,
)


def _make_dataset(root, n_classes=2, n_per_class=2):
    for c in range(n_classes):
        cls_dir = root / f"cls_{c}"
        cls_dir.mkdir()
        for i in range(n_per_class):
            arr = np.full((16, 16, 3), c * 50 + i, dtype=np.uint8)
            Image.fromarray(arr).save(cls_dir / f"img_{i}.png")


def _list_paths(root):
    return sorted(str(p) for p in root.rglob("*.png"))


def test_cache_roundtrip_returns_identical_arrays(tmp_path):
    cache_dir = tmp_path / "cache"
    dataset_root = tmp_path / "data"
    dataset_root.mkdir()
    _make_dataset(dataset_root)
    paths = _list_paths(dataset_root)
    class_names = ["cls_0", "cls_1"]
    labels = np.array([0, 0, 1, 1], dtype=np.int64)
    rng = np.random.default_rng(0)
    embeddings = rng.standard_normal((4, 8)).astype(np.float32)

    cache_path = get_cache_path(
        cache_dir, dataset_root, "ViT-B-32", "openai", paths, class_names
    )
    fingerprint = _dataset_fingerprint(
        dataset_root, paths, class_names, "ViT-B-32", "openai"
    )
    save_embeddings(
        cache_path,
        embeddings,
        paths,
        labels,
        class_names,
        metadata={"fingerprint": fingerprint, "model": "ViT-B-32"},
    )

    loaded = load_embeddings(cache_path, expected_fingerprint=fingerprint)
    assert loaded is not None
    np.testing.assert_array_equal(loaded["embeddings"], embeddings)
    np.testing.assert_array_equal(loaded["labels"], labels)
    assert loaded["image_paths"] == paths
    assert loaded["class_names"] == class_names
    assert loaded["fingerprint"] == fingerprint
    assert loaded["metadata"]["model"] == "ViT-B-32"


def test_cache_returns_none_when_fingerprint_mismatches(tmp_path):
    cache_dir = tmp_path / "cache"
    dataset_root = tmp_path / "data"
    dataset_root.mkdir()
    _make_dataset(dataset_root)
    paths = _list_paths(dataset_root)
    class_names = ["cls_0", "cls_1"]
    labels = np.array([0, 0, 1, 1], dtype=np.int64)
    embeddings = np.zeros((4, 8), dtype=np.float32)

    cache_path = get_cache_path(
        cache_dir, dataset_root, "ViT-B-32", "openai", paths, class_names
    )
    fp = _dataset_fingerprint(dataset_root, paths, class_names, "ViT-B-32", "openai")
    save_embeddings(cache_path, embeddings, paths, labels, class_names, {"fingerprint": fp})

    # Wrong fingerprint -> miss
    assert load_embeddings(cache_path, expected_fingerprint="WRONG") is None
    # Right fingerprint -> hit
    assert load_embeddings(cache_path, expected_fingerprint=fp) is not None


def test_cache_invalidated_when_image_size_changes(tmp_path):
    """Manual file replacement (same path, different content) must bust cache."""
    dataset_root = tmp_path / "data"
    dataset_root.mkdir()
    _make_dataset(dataset_root)
    paths = _list_paths(dataset_root)
    class_names = ["cls_0", "cls_1"]

    fp_before = _dataset_fingerprint(
        dataset_root, paths, class_names, "ViT-B-32", "openai"
    )
    # Replace one image with a bigger one (different byte count -> different size).
    p = paths[0]
    big = np.full((128, 128, 3), 17, dtype=np.uint8)
    Image.fromarray(big).save(p)
    fp_after = _dataset_fingerprint(
        dataset_root, paths, class_names, "ViT-B-32", "openai"
    )
    assert fp_before != fp_after


def test_cache_invalidated_when_model_changes(tmp_path):
    dataset_root = tmp_path / "data"
    dataset_root.mkdir()
    _make_dataset(dataset_root)
    paths = _list_paths(dataset_root)
    class_names = ["cls_0", "cls_1"]

    fp_a = _dataset_fingerprint(dataset_root, paths, class_names, "ViT-B-32", "openai")
    fp_b = _dataset_fingerprint(dataset_root, paths, class_names, "ViT-L-14", "openai")
    fp_c = _dataset_fingerprint(dataset_root, paths, class_names, "ViT-B-32", "laion400m_e32")
    assert fp_a != fp_b
    assert fp_a != fp_c
    assert fp_b != fp_c


def test_load_returns_none_when_file_missing(tmp_path):
    assert load_embeddings(tmp_path / "nope.npz") is None
