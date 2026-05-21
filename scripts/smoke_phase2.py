"""Manual Phase 2 smoke test.

Builds a tiny synthetic ImageFolder, runs load_imagefolder + CLIPEmbedder +
cache roundtrip, and prints timing/shape so we can confirm everything
plugs together end to end. Not a unit test (would download ~350MB of CLIP
weights in CI).

Run with:
    conda run -n mmd-critic python scripts/smoke_phase2.py
"""

from __future__ import annotations

import logging
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

# Make project importable when invoked from anywhere.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mmd_critic.cache import (  # noqa: E402
    _dataset_fingerprint,
    get_cache_path,
    load_embeddings,
    save_embeddings,
)
from mmd_critic.data import load_imagefolder  # noqa: E402
from mmd_critic.embeddings import CLIPEmbedder  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
log = logging.getLogger("smoke")


def build_dataset(root: Path, n_classes: int = 3, n_per_class: int = 5) -> None:
    rng = np.random.default_rng(0)
    for c in range(n_classes):
        (root / f"class_{c}").mkdir()
        for i in range(n_per_class):
            arr = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
            Image.fromarray(arr).save(root / f"class_{c}" / f"img_{i:02d}.png")


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="mmd-smoke-"))
    try:
        data_root = tmp / "data"
        data_root.mkdir()
        cache_dir = tmp / "cache"
        build_dataset(data_root, n_classes=3, n_per_class=5)

        log.info("Loading ImageFolder from %s", data_root)
        paths, labels, class_names = load_imagefolder(data_root)
        log.info(
            "Found %d images across %d classes: %s",
            len(paths), len(class_names), class_names,
        )
        assert len(paths) == 15
        assert labels.shape == (15,)

        log.info("Instantiating CLIPEmbedder (may download weights on first run)...")
        t0 = time.perf_counter()
        embedder = CLIPEmbedder(model_name="ViT-B-32", pretrained="openai", batch_size=8)
        t_load = time.perf_counter() - t0
        log.info("Model loaded in %.2fs, embed_dim=%d, device=%s",
                 t_load, embedder.embed_dim, embedder.device)

        # First encode pass (no cache yet).
        t0 = time.perf_counter()
        emb1 = embedder.encode_images(paths)
        t_first = time.perf_counter() - t0
        log.info("First encode pass: %.2fs, shape=%s", t_first, emb1.shape)
        assert emb1.shape == (15, embedder.embed_dim)
        assert not np.isnan(emb1).any(), "synthetic images should never fail to decode"
        # CLIP image features are L2-normalized.
        norms = np.linalg.norm(emb1, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-4), f"non-unit norms: {norms}"

        # Cache it.
        fp = _dataset_fingerprint(data_root, paths, class_names, "ViT-B-32", "openai")
        cache_path = get_cache_path(
            cache_dir, data_root, "ViT-B-32", "openai", paths, class_names
        )
        save_embeddings(
            cache_path, emb1, paths, labels, class_names,
            metadata={"fingerprint": fp, "model": "ViT-B-32", "pretrained": "openai"},
        )
        log.info("Cache file written to %s (%.1f KB)",
                 cache_path, Path(cache_path).stat().st_size / 1024)

        # Second pass: load from cache, must be fast and bit-identical.
        t0 = time.perf_counter()
        loaded = load_embeddings(cache_path, expected_fingerprint=fp)
        t_cache = time.perf_counter() - t0
        assert loaded is not None
        log.info("Cache load: %.4fs, shape=%s", t_cache, loaded["embeddings"].shape)
        np.testing.assert_array_equal(loaded["embeddings"], emb1)
        assert loaded["image_paths"] == paths
        assert loaded["class_names"] == class_names

        # Bust the cache by modifying an image; load_embeddings should miss.
        Image.fromarray(
            np.zeros((128, 128, 3), dtype=np.uint8)
        ).save(paths[0])
        fp_new = _dataset_fingerprint(
            data_root, paths, class_names, "ViT-B-32", "openai"
        )
        assert fp_new != fp, "fingerprint should change when file size changes"
        miss = load_embeddings(cache_path, expected_fingerprint=fp_new)
        assert miss is None, "stale cache should not be returned"
        log.info("Cache correctly invalidated after image modification.")

        log.info(
            "PHASE 2 SMOKE TEST PASSED. model_load=%.2fs encode=%.2fs cache_hit=%.4fs",
            t_load, t_first, t_cache,
        )
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
