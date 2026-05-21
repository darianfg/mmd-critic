"""Manual Phase 3 smoke test: full MMDCriticPipeline on a synthetic ImageFolder.

Run with: conda run -n mmd-critic python scripts/smoke_phase3.py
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mmd_critic.pipeline import MMDCriticPipeline  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
log = logging.getLogger("smoke3")


def build_dataset(root: Path) -> None:
    rng = np.random.default_rng(0)
    # Three classes with different "themes" so CLIP embeddings actually cluster.
    # We synthesize colored noise per class — CLIP can pick up on global color
    # statistics enough to separate three obvious cohorts.
    color_themes = {
        "reddish": np.array([200, 50, 50]),
        "greenish": np.array([50, 200, 50]),
        "bluish": np.array([50, 50, 200]),
    }
    for name, base in color_themes.items():
        (root / name).mkdir()
        for i in range(10):
            noise = rng.integers(-40, 40, size=(64, 64, 3), dtype=np.int16)
            arr = np.clip(base + noise, 0, 255).astype(np.uint8)
            Image.fromarray(arr).save(root / name / f"img_{i:02d}.png")


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="mmd-smoke3-"))
    try:
        data_root = tmp / "data"
        data_root.mkdir()
        cache_dir = tmp / "cache"
        build_dataset(data_root)

        pipe = MMDCriticPipeline(
            model_name="ViT-B-32",
            pretrained="openai",
            regularizer="logdet",
            cache_dir=str(cache_dir),
            batch_size=8,
        )

        t0 = time.perf_counter()
        pipe.fit(data_root)
        log.info("fit() took %.2fs (includes CLIP encode)", time.perf_counter() - t0)

        # Second fit must hit the cache.
        pipe2 = MMDCriticPipeline(
            model_name="ViT-B-32",
            pretrained="openai",
            regularizer="logdet",
            cache_dir=str(cache_dir),
            batch_size=8,
        )
        t0 = time.perf_counter()
        pipe2.fit(data_root)
        t_cache = time.perf_counter() - t0
        log.info("second fit() took %.2fs (cache hit)", t_cache)

        results = pipe.select(n_prototypes=3, n_criticisms=2)
        log.info("Selected classes: %s", list(results.keys()))
        for cls, r in results.items():
            log.info(
                "  %s: %d protos, %d crits, mmd²=%.4f, γ=%.4f",
                cls, len(r["prototypes"]), len(r["criticisms"]),
                r["mmd_squared"], r["gamma"],
            )

        # Determinism check
        results2 = pipe2.select(n_prototypes=3, n_criticisms=2)
        for cls in results:
            assert results[cls]["prototypes"] == results2[cls]["prototypes"], (
                f"non-deterministic prototypes for class {cls}"
            )
            assert results[cls]["criticisms"] == results2[cls]["criticisms"]

        log.info("PHASE 3 SMOKE TEST PASSED.")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
