"""Tests for ``mmd_critic.visualize``."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from mmd_critic.visualize import (
    create_class_grid,
    create_summary_grid,
    sanitize_filename,
)


def _write_image(path: Path, size: tuple[int, int] = (100, 80), color: int = 100) -> None:
    arr = np.full((size[1], size[0], 3), color, dtype=np.uint8)
    Image.fromarray(arr).save(path)


def _verify_png(path: str | Path) -> Image.Image:
    """Open and validate a PNG; return it for further assertions."""
    img = Image.open(path)
    img.verify()  # raises on corruption
    return Image.open(path)  # re-open (verify() leaves file unusable)


# ---- sanitize_filename --------------------------------------------------------


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("clase a", "clase_a"),
        ("clase/test", "clase_test"),
        ("foo-bar_2", "foo-bar_2"),
        ("¿qué tal?", "qu_tal"),
        ("    ", "unnamed"),
        ("---", "unnamed"),
        ("___", "unnamed"),
        ("nv", "nv"),
        ("scrub / forest!", "scrub_forest"),
    ],
)
def test_sanitize_filename(raw, expected):
    assert sanitize_filename(raw) == expected


# ---- create_class_grid --------------------------------------------------------


def test_create_class_grid_produces_valid_png(tmp_path):
    img_paths = []
    for i in range(3):
        p = tmp_path / f"img_{i}.png"
        _write_image(p, color=80 * i + 30)
        img_paths.append(str(p))

    out = tmp_path / "class_test.png"
    returned = create_class_grid(
        "test_class",
        prototype_paths=img_paths[:2],
        criticism_paths=[img_paths[2]],
        output_path=out,
        thumb_size=64,
    )

    assert returned == str(out)
    img = _verify_png(out)
    assert img.format == "PNG"
    # Canvas should be at least wide enough for label + 2 thumbs and tall
    # enough for title + 2 rows.
    assert img.size[0] > 2 * 64
    assert img.size[1] > 2 * 64


def test_create_class_grid_handles_broken_image(tmp_path):
    good = tmp_path / "good.png"
    _write_image(good)
    bad = tmp_path / "bad.png"
    bad.write_text("definitely not an image")
    missing = tmp_path / "missing.png"  # never created

    out = tmp_path / "class.png"
    create_class_grid(
        "with_broken",
        prototype_paths=[str(good), str(bad)],
        criticism_paths=[str(missing)],
        output_path=out,
        thumb_size=48,
    )
    img = _verify_png(out)
    assert img.format == "PNG"


def test_create_class_grid_with_only_prototypes(tmp_path):
    good = tmp_path / "g.png"
    _write_image(good)
    out = tmp_path / "p_only.png"
    create_class_grid(
        "p_only", [str(good)], criticism_paths=[], output_path=out, thumb_size=64
    )
    img = _verify_png(out)
    assert img.size[0] > 0
    assert img.size[1] > 0


# ---- create_summary_grid -----------------------------------------------------


def _make_results(tmp_path: Path, n_classes: int, n_p: int = 2, n_c: int = 1) -> dict:
    img = tmp_path / "ph.png"
    _write_image(img, size=(60, 60))
    results: dict = {}
    for i in range(n_classes):
        results[f"cls_{i:02d}"] = {
            "prototypes": [str(img)] * n_p,
            "criticisms": [str(img)] * n_c,
            "prototype_indices_global": list(range(n_p)),
            "criticism_indices_global": list(range(n_c)),
            "mmd_squared": 0.001 * (i + 1),
            "gamma": 1.0,
            "n_class_images": 10 + i,
        }
    return results


def test_create_summary_grid_single_page(tmp_path):
    results = _make_results(tmp_path, n_classes=4)
    out = tmp_path / "summary.png"
    written = create_summary_grid(results, out, thumb_size=40, max_classes_per_page=10)

    assert written == [str(out)]
    img = _verify_png(out)
    assert img.format == "PNG"


def test_create_summary_grid_paginates_when_many_classes(tmp_path):
    results = _make_results(tmp_path, n_classes=27)
    out = tmp_path / "summary.png"
    written = create_summary_grid(
        results, out, thumb_size=32, max_classes_per_page=10
    )
    # 27 classes / 10 per page -> 3 pages.
    assert len(written) == 3
    assert {Path(p).name for p in written} == {
        "summary_001.png",
        "summary_002.png",
        "summary_003.png",
    }
    for p in written:
        _verify_png(p)


def test_create_summary_grid_handles_empty_results(tmp_path, caplog):
    out = tmp_path / "summary.png"
    written = create_summary_grid({}, out)
    assert written == []
    assert not out.exists()
    assert any("empty" in rec.message for rec in caplog.records)


def test_create_summary_grid_truncates_to_max_per_row(tmp_path):
    """If a class has more protos than max_per_row, we still render OK."""
    img = tmp_path / "ph.png"
    _write_image(img)
    results = {
        "many": {
            "prototypes": [str(img)] * 12,
            "criticisms": [str(img)] * 12,
            "mmd_squared": 0.5,
            "n_class_images": 50,
        }
    }
    out = tmp_path / "summary.png"
    written = create_summary_grid(results, out, thumb_size=32, max_per_row=4)
    assert len(written) == 1
    _verify_png(written[0])
