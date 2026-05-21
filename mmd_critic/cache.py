"""On-disk caching of CLIP embeddings.

A cached file is identified by a SHA-256 hash over:
    * the sorted list of image paths *relative to the dataset root*,
    * the class-name list,
    * the file size of each image (cheap mtime-equivalent that catches
      manual additions/replacements without forcing the user to bust the
      cache by hand — see operator note in Phase 2),
    * the model name and pretrained tag.

If any of these change, the cache key changes and we fall through to a
fresh embedding pass.
"""

from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

_CACHE_FORMAT_VERSION = 1


def _dataset_fingerprint(
    dataset_root: str | Path,
    image_paths: list[str],
    class_names: list[str],
    model_name: str,
    pretrained: str,
) -> str:
    """Compute the SHA-256 cache key for a (dataset, model) pair."""
    root = Path(dataset_root).expanduser().resolve()
    hasher = hashlib.sha256()

    hasher.update(f"v{_CACHE_FORMAT_VERSION}\n".encode())
    hasher.update(f"model={model_name}\n".encode())
    hasher.update(f"pretrained={pretrained}\n".encode())

    hasher.update(b"classes\n")
    for name in class_names:
        hasher.update(name.encode())
        hasher.update(b"\n")

    hasher.update(b"images\n")
    # Sort by relative path so order is stable across runs even if the input
    # list comes back in a different order.
    rel_with_size: list[tuple[str, int]] = []
    for p in image_paths:
        p_path = Path(p)
        try:
            rel = str(p_path.resolve().relative_to(root))
        except ValueError:
            # Not under root (shouldn't normally happen); fall back to the
            # absolute path to keep the fingerprint deterministic.
            rel = str(p_path.resolve())
        try:
            size = os.path.getsize(p_path)
        except OSError:
            size = -1
        rel_with_size.append((rel, size))
    rel_with_size.sort()
    for rel, size in rel_with_size:
        hasher.update(f"{rel}|{size}\n".encode())

    return hasher.hexdigest()


def get_cache_path(
    cache_dir: str | Path,
    dataset_root: str | Path,
    model_name: str,
    pretrained: str,
    image_paths: list[str] | None = None,
    class_names: list[str] | None = None,
) -> str:
    """Return the .npz path for this (dataset, model) combination.

    The actual file name is derived from the SHA-256 fingerprint of the
    dataset + model. ``image_paths`` and ``class_names`` are used to compute
    that fingerprint; if either is ``None``, a coarse fingerprint based on the
    dataset root alone is used (mostly useful for "is this cache present?"
    pre-checks before we've listed the dataset).
    """
    cache_dir_p = Path(cache_dir).expanduser().resolve()
    if image_paths is not None and class_names is not None:
        digest = _dataset_fingerprint(
            dataset_root, image_paths, class_names, model_name, pretrained
        )
    else:
        coarse = hashlib.sha256()
        coarse.update(str(Path(dataset_root).expanduser().resolve()).encode())
        coarse.update(model_name.encode())
        coarse.update(pretrained.encode())
        digest = "coarse-" + coarse.hexdigest()
    return str(cache_dir_p / f"embeddings-{digest}.npz")


def save_embeddings(
    cache_path: str | Path,
    embeddings: np.ndarray,
    image_paths: list[str],
    labels: np.ndarray,
    class_names: list[str],
    metadata: dict,
) -> None:
    """Save embeddings + metadata atomically to ``cache_path``.

    Writes to a sibling ``.tmp`` file first then renames so a crash mid-write
    cannot leave a half-written cache file behind.
    """
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    tmp_path = cache_path.with_suffix(cache_path.suffix + ".tmp")
    # numpy can't natively store dict metadata, so JSON-encode it via object array.
    import json

    # Open with a file handle so np.savez writes exactly to tmp_path
    # (otherwise it would append a second .npz suffix).
    with open(tmp_path, "wb") as fh:
        np.savez(
            fh,
            embeddings=np.asarray(embeddings, dtype=np.float32),
            image_paths=np.asarray(image_paths, dtype=object),
            labels=np.asarray(labels, dtype=np.int64),
            class_names=np.asarray(class_names, dtype=object),
            metadata_json=np.asarray(json.dumps(metadata), dtype=object),
            fingerprint=np.asarray(metadata.get("fingerprint", ""), dtype=object),
            format_version=np.asarray(_CACHE_FORMAT_VERSION, dtype=np.int64),
        )
    os.replace(tmp_path, cache_path)
    logger.info("Saved embeddings cache to %s", cache_path)


def load_embeddings(
    cache_path: str | Path,
    expected_fingerprint: str | None = None,
) -> dict | None:
    """Load a cached embeddings file.

    Args:
        cache_path: Path to the ``.npz`` file.
        expected_fingerprint: If provided, compares against the stored
            fingerprint and returns ``None`` on mismatch (i.e., the dataset
            changed since the cache was written).

    Returns:
        Dict with keys ``embeddings``, ``image_paths``, ``labels``,
        ``class_names``, ``metadata``, ``fingerprint``, or ``None`` if the
        file does not exist, is unreadable, has the wrong format version,
        or fails the fingerprint check.
    """
    cache_path = Path(cache_path)
    if not cache_path.is_file():
        return None
    try:
        data = np.load(cache_path, allow_pickle=True)
    except (OSError, ValueError) as exc:
        logger.warning("Failed to load cache %s: %s", cache_path, exc)
        return None

    try:
        format_version = int(data["format_version"])
    except (KeyError, ValueError):
        logger.warning("Cache %s missing format_version; ignoring.", cache_path)
        return None
    if format_version != _CACHE_FORMAT_VERSION:
        logger.info(
            "Cache %s has format v%d, current is v%d; ignoring.",
            cache_path,
            format_version,
            _CACHE_FORMAT_VERSION,
        )
        return None

    fingerprint = str(data["fingerprint"])
    if expected_fingerprint is not None and fingerprint != expected_fingerprint:
        logger.info(
            "Cache %s fingerprint mismatch (dataset or model changed); ignoring.",
            cache_path,
        )
        return None

    import json

    metadata = json.loads(str(data["metadata_json"]))
    return {
        "embeddings": np.asarray(data["embeddings"]),
        "image_paths": [str(p) for p in data["image_paths"]],
        "labels": np.asarray(data["labels"], dtype=np.int64),
        "class_names": [str(c) for c in data["class_names"]],
        "metadata": metadata,
        "fingerprint": fingerprint,
    }
