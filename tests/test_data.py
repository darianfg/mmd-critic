"""Tests for ``mmd_critic.data``."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from mmd_critic.data import load_imagefolder


def _write_random_image(path, size=(32, 32), seed=0):
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)
    Image.fromarray(arr).save(path)


def _build_synthetic_imagefolder(root, n_classes=3, n_per_class=2):
    for c in range(n_classes):
        cls_dir = root / f"class_{c}"
        cls_dir.mkdir()
        for i in range(n_per_class):
            _write_random_image(cls_dir / f"img_{i:03d}.png", seed=c * 100 + i)


def test_load_imagefolder_synthetic(tmp_path):
    _build_synthetic_imagefolder(tmp_path, n_classes=3, n_per_class=2)
    paths, labels, class_names = load_imagefolder(tmp_path)

    assert len(paths) == 6
    assert labels.shape == (6,)
    assert labels.dtype == np.int64
    assert set(labels.tolist()) == {0, 1, 2}
    assert class_names == ["class_0", "class_1", "class_2"]
    # Labels are grouped by class (loader processes classes in sorted order)
    assert labels.tolist() == [0, 0, 1, 1, 2, 2]
    # All paths absolute and exist
    for p in paths:
        assert p.startswith("/")
        from pathlib import Path

        assert Path(p).is_file()


def test_load_imagefolder_skips_empty_class_and_hidden_and_unsupported(tmp_path, caplog):
    # class_0: 2 valid images plus a hidden file and an unsupported extension
    (tmp_path / "class_0").mkdir()
    _write_random_image(tmp_path / "class_0" / "a.png")
    _write_random_image(tmp_path / "class_0" / "b.jpg")
    (tmp_path / "class_0" / ".DS_Store").write_bytes(b"")
    (tmp_path / "class_0" / "notes.txt").write_text("ignore me")
    # class_empty: present but contains no valid images -> warning and skip
    (tmp_path / "class_empty").mkdir()
    (tmp_path / "class_empty" / ".hidden").write_bytes(b"")
    # hidden top-level dir: should not appear as a class
    (tmp_path / ".cache").mkdir()
    _write_random_image(tmp_path / ".cache" / "ignored.png")
    # class_1: 1 valid image
    (tmp_path / "class_1").mkdir()
    _write_random_image(tmp_path / "class_1" / "x.png")

    with caplog.at_level("WARNING"):
        paths, labels, class_names = load_imagefolder(tmp_path)

    assert class_names == ["class_0", "class_1"]
    assert len(paths) == 3
    assert labels.tolist() == [0, 0, 1]
    assert any("class_empty" in rec.message for rec in caplog.records)


def test_load_imagefolder_raises_on_missing_root(tmp_path):
    missing = tmp_path / "does_not_exist"
    with pytest.raises(FileNotFoundError):
        load_imagefolder(missing)


def test_load_imagefolder_raises_on_no_classes(tmp_path):
    # Empty directory: no class subdirs -> ValueError
    with pytest.raises(ValueError):
        load_imagefolder(tmp_path)
