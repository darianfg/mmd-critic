"""Manual Phase 4 smoke: render real class grids + summary PNGs from CLIP results.

Outputs land in /tmp/mmd-smoke4-out so a human can eyeball them.

Run with: conda run -n mmd-critic python scripts/smoke_phase4.py
"""

from __future__ import annotations

import logging
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mmd_critic.pipeline import MMDCriticPipeline  # noqa: E402
from mmd_critic.visualize import (  # noqa: E402
    create_class_grid,
    create_summary_grid,
    sanitize_filename,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
log = logging.getLogger("smoke4")

OUT_DIR = Path("/tmp/mmd-smoke4-out")


def build_dataset(root: Path) -> None:
    rng = np.random.default_rng(0)
    themes = {
        "reddish": np.array([200, 50, 50]),
        "greenish": np.array([50, 200, 50]),
        "bluish": np.array([50, 50, 200]),
        "café au lait": np.array([100, 150, 70]),  # exercise sanitize_filename
    }
    for name, base in themes.items():
        # On disk we keep the original name; ImageFolder uses dir name as class.
        (root / name).mkdir()
        for i in range(8):
            noise = rng.integers(-40, 40, size=(64, 64, 3), dtype=np.int16)
            arr = np.clip(base + noise, 0, 255).astype(np.uint8)
            Image.fromarray(arr).save(root / name / f"img_{i:02d}.png")


def main() -> int:
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True)

    tmp = Path(tempfile.mkdtemp(prefix="mmd-smoke4-"))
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
        pipe.fit(data_root)
        results = pipe.select(n_prototypes=3, n_criticisms=2)

        # One PNG per class.
        for cls, r in results.items():
            safe = sanitize_filename(cls)
            out = OUT_DIR / f"class_{safe}.png"
            create_class_grid(
                cls,
                prototype_paths=r["prototypes"],
                criticism_paths=r["criticisms"],
                output_path=out,
                thumb_size=128,
            )

        # Summary (single page expected for 4 classes).
        summary_paths = create_summary_grid(
            results, OUT_DIR / "summary.png", thumb_size=80, max_per_row=4
        )
        log.info("Summary written to: %s", summary_paths)

        # Force pagination: blow the dict up to many fake classes.
        many = {}
        any_proto = next(iter(results.values()))["prototypes"]
        any_crit = next(iter(results.values()))["criticisms"]
        for i in range(27):
            many[f"synthetic_{i:02d}"] = {
                "prototypes": any_proto,
                "criticisms": any_crit,
                "mmd_squared": 0.001 * (i + 1),
                "n_class_images": 50 + i,
            }
        paged = create_summary_grid(
            many,
            OUT_DIR / "summary_paged.png",
            thumb_size=64,
            max_per_row=3,
            max_classes_per_page=10,
        )
        log.info("Pagination produced %d files: %s",
                 len(paged), [Path(p).name for p in paged])

        # Sanity: every output is a valid PNG.
        for png in OUT_DIR.glob("*.png"):
            with Image.open(png) as im:
                im.verify()
        log.info("PHASE 4 SMOKE PASSED. Outputs in %s", OUT_DIR)
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
