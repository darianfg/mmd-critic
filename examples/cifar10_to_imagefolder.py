"""Convert torchvision's CIFAR-10 to an ImageFolder layout for mmd-critic.

torchvision downloads CIFAR-10 as a single tarball / pickle pair. We unpack
each image to ``<out>/train/<class>/<i>.png`` so it can be consumed by any
ImageFolder-aware tool, including ``mmd-critic``.

Usage:
    python examples/cifar10_to_imagefolder.py --out ./cifar10_imagefolder

This writes ~50k PNGs (~150 MB). Subsequent runs short-circuit if the target
already exists. Add ``--split test`` to materialize the 10k-image test split.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", required=True, type=Path,
        help="Output root. Will create <out>/<split>/<class>/<i>.png.",
    )
    parser.add_argument(
        "--split", choices=("train", "test"), default="train",
        help="Which CIFAR-10 split to materialize (default: train).",
    )
    parser.add_argument(
        "--download-dir", type=Path, default=Path("./cifar10_raw"),
        help="Where torchvision caches the raw download (default: ./cifar10_raw).",
    )
    args = parser.parse_args()

    # Import lazily so a user without torchvision sees a helpful error only
    # when they actually try to run this helper.
    try:
        from torchvision.datasets import CIFAR10
    except ImportError as exc:
        raise SystemExit(
            "torchvision is required for this helper. Install it with:\n"
            "  pip install torchvision"
        ) from exc

    split_dir = args.out / args.split
    if split_dir.exists() and any(split_dir.iterdir()):
        print(f"{split_dir} already populated; nothing to do.")
        return 0

    dataset = CIFAR10(
        root=str(args.download_dir),
        train=(args.split == "train"),
        download=True,
    )

    counters: dict[str, int] = {name: 0 for name in dataset.classes}
    for img, label in dataset:
        cls = dataset.classes[label]
        out_dir = split_dir / cls
        out_dir.mkdir(parents=True, exist_ok=True)
        idx = counters[cls]
        counters[cls] += 1
        if not isinstance(img, Image.Image):
            img = Image.fromarray(img)
        img.save(out_dir / f"{idx:05d}.png")

    total = sum(counters.values())
    print(f"Wrote {total} images across {len(counters)} classes -> {split_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
