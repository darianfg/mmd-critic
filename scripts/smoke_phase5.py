"""Manual Phase 5 smoke: full CLI run end-to-end with real CLIP.

Drives ``mmd_critic.cli.main`` against a small synthetic ImageFolder and
inspects the resulting artifact tree. Outputs in /tmp/mmd-smoke5-out so a
human can eyeball them.

Run with: conda run -n mmd-critic python scripts/smoke_phase5.py
"""

from __future__ import annotations

import json
import logging
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mmd_critic import cli  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
log = logging.getLogger("smoke5")

OUT_DIR = Path("/tmp/mmd-smoke5-out")
DATA_DIR = Path("/tmp/mmd-smoke5-data")
CACHE_DIR = Path("/tmp/mmd-smoke5-cache")


def build_dataset(root: Path) -> None:
    rng = np.random.default_rng(0)
    themes = {
        "reddish": np.array([200, 50, 50]),
        "greenish": np.array([50, 200, 50]),
        "bluish": np.array([50, 50, 200]),
        "café au lait": np.array([100, 150, 70]),
    }
    for name, base in themes.items():
        (root / name).mkdir(parents=True)
        for i in range(8):
            noise = rng.integers(-40, 40, size=(64, 64, 3), dtype=np.int16)
            arr = np.clip(base + noise, 0, 255).astype(np.uint8)
            Image.fromarray(arr).save(root / name / f"img_{i:02d}.png")


def main() -> int:
    for d in (OUT_DIR, DATA_DIR):
        if d.exists():
            shutil.rmtree(d)
    DATA_DIR.mkdir(parents=True)
    CACHE_DIR.mkdir(exist_ok=True)
    build_dataset(DATA_DIR)

    # First run (cache miss).
    rc = cli.main([
        "--dataset", str(DATA_DIR),
        "--output-dir", str(OUT_DIR),
        "--cache-dir", str(CACHE_DIR),
        "--n-prototypes", "3",
        "--n-criticisms", "2",
        "--batch-size", "8",
    ])
    if rc != 0:
        log.error("first CLI run failed with exit code %d", rc)
        return rc

    # Validate artifact tree.
    expected = ["results.json", "run_metadata.json", "summary.png", "selected_images"]
    for name in expected:
        if not (OUT_DIR / name).exists():
            log.error("missing artifact: %s", name)
            return 1
    grids = list(OUT_DIR.glob("class_*.png"))
    if len(grids) != 4:
        log.error("expected 4 class grids, found %d: %s", len(grids), grids)
        return 1

    # Validate results.json.
    results = json.loads((OUT_DIR / "results.json").read_text())
    assert results["schema_version"] == "1.0"
    assert results["n_classes"] == 4
    assert results["n_images_used"] == 32
    for cls, payload in results["classes"].items():
        assert payload["n_prototypes_selected"] == 3
        assert payload["n_criticisms_selected"] == 2
        for entry in payload["prototypes"] + payload["criticisms"]:
            assert Path(entry["original_path"]).exists()
            assert "rank" in entry
    log.info("results.json structure OK (%d classes)", results["n_classes"])

    # Validate run_metadata.json.
    meta = json.loads((OUT_DIR / "run_metadata.json").read_text())
    assert meta["cache"]["embeddings_cache_hit"] is False
    assert meta["cache"]["embed_dim"] == 512
    assert meta["environment"]["torch"] is not None
    log.info("run_metadata.json structure OK (cache miss, embed_dim=%d, wall=%.1fs)",
             meta["cache"]["embed_dim"], meta["wall_time_seconds"])

    # Validate selected_images layout.
    n_copied = 0
    for class_dir in (OUT_DIR / "selected_images").iterdir():
        for kind in ("prototypes", "criticisms"):
            entries = sorted((class_dir / kind).iterdir())
            assert all(e.name[:2].isdigit() and e.name[2] == "_" for e in entries), (
                f"rank prefix missing in {class_dir / kind}"
            )
            n_copied += len(entries)
    assert n_copied == 4 * (3 + 2)
    log.info("selected_images/ layout OK (%d files copied)", n_copied)

    # Second run (cache hit).
    rc = cli.main([
        "--dataset", str(DATA_DIR),
        "--output-dir", str(OUT_DIR.with_name(OUT_DIR.name + "-2")),
        "--cache-dir", str(CACHE_DIR),
        "--n-prototypes", "3",
        "--n-criticisms", "2",
        "--no-copy-images",
        "--no-visualize",
        "--quiet",
    ])
    if rc != 0:
        log.error("second CLI run failed with exit code %d", rc)
        return rc
    meta2 = json.loads(
        (OUT_DIR.with_name(OUT_DIR.name + "-2") / "run_metadata.json").read_text()
    )
    assert meta2["cache"]["embeddings_cache_hit"] is True
    log.info("second run cache hit confirmed (wall=%.2fs)", meta2["wall_time_seconds"])

    log.info("PHASE 5 SMOKE PASSED. Outputs in %s", OUT_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
