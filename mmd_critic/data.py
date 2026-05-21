"""ImageFolder dataset loader.

Only enumerates files and labels — images are *not* opened here. Decoding is
deferred to the embedder so memory stays bounded even on multi-GB datasets
(HAM10000-class scale).
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

# Recognized image extensions (lowercased; compared case-insensitively).
_IMAGE_EXTS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
)


def _is_image(path: Path) -> bool:
    return (
        path.is_file()
        and not path.name.startswith(".")
        and path.suffix.lower() in _IMAGE_EXTS
    )


def load_imagefolder(root: str | Path) -> tuple[list[str], np.ndarray, list[str]]:
    """Enumerate an ImageFolder-style dataset.

    Each immediate subdirectory of ``root`` is treated as a class; image files
    inside become its samples. Hidden files and unsupported extensions are
    ignored. Empty class directories trigger a warning and are skipped.

    Args:
        root: Path to the dataset root.

    Returns:
        Tuple ``(image_paths, labels, class_names)``:
            * ``image_paths``: absolute string paths, grouped by class in the
              order ``class_names`` defines, and sorted within each class.
            * ``labels``: ``int64`` array of length ``len(image_paths)`` giving
              the class index of each image.
            * ``class_names``: sorted list of class names with at least one
              valid image.

    Raises:
        FileNotFoundError: ``root`` does not exist or is not a directory.
        ValueError: ``root`` contains no class subdirectories with images.
    """
    root_path = Path(root).expanduser().resolve()
    if not root_path.is_dir():
        raise FileNotFoundError(f"Dataset root does not exist or is not a dir: {root}")

    class_dirs = sorted(
        p for p in root_path.iterdir() if p.is_dir() and not p.name.startswith(".")
    )
    if not class_dirs:
        raise ValueError(f"No class subdirectories found under {root_path}")

    image_paths: list[str] = []
    labels: list[int] = []
    class_names: list[str] = []

    for cls_dir in class_dirs:
        files = sorted(p for p in cls_dir.rglob("*") if _is_image(p))
        if not files:
            logger.warning("Class directory %s contains no images; skipping.", cls_dir)
            continue
        cls_idx = len(class_names)
        class_names.append(cls_dir.name)
        image_paths.extend(str(p) for p in files)
        labels.extend([cls_idx] * len(files))

    if not class_names:
        raise ValueError(
            f"No classes with images found under {root_path}; "
            f"checked extensions: {sorted(_IMAGE_EXTS)}"
        )

    return image_paths, np.asarray(labels, dtype=np.int64), class_names
