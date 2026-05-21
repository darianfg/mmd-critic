# Examples

## CIFAR-10

This walkthrough produces 8 prototypes and 4 criticisms per CIFAR-10 class
(80 + 40 images, plus a one-page summary), starting from a fresh checkout.

### 1. Materialize CIFAR-10 as an ImageFolder

torchvision is the easiest way to fetch CIFAR-10. The helper script writes
each image to `cifar10_imagefolder/train/<class>/<idx>.png`:

```bash
pip install torchvision
python examples/cifar10_to_imagefolder.py --out ./cifar10_imagefolder
```

This downloads ~170 MB and writes 50 000 PNGs (~150 MB on disk). The script
is idempotent: a populated target directory is left alone.

### 2. Run MMD-critic

```bash
mmd-critic \
    --dataset ./cifar10_imagefolder/train \
    --output-dir ./cifar10_results \
    --n-prototypes 8 \
    --n-criticisms 4
```

On a 2024 laptop CPU the first run takes ~6–8 minutes (CLIP encoding
dominates). Subsequent runs reuse the cached embeddings and complete in
seconds, so you can iterate on `--n-prototypes` / `--n-criticisms` /
`--per-class-gamma` cheaply.

### 3. Expected output

```
cifar10_results/
├── results.json
├── run_metadata.json
├── summary.png
├── class_airplane.png
├── class_automobile.png
├── class_bird.png
├── class_cat.png
├── class_deer.png
├── class_dog.png
├── class_frog.png
├── class_horse.png
├── class_ship.png
├── class_truck.png
└── selected_images/
    ├── airplane/
    │   ├── prototypes/01_…png  …  08_…png
    │   └── criticisms/01_…png  …  04_…png
    ├── automobile/
    │   ├── …
    └── …
```

`results.json` lists every selected image with its rank, original path, and
global index. `run_metadata.json` captures the CLIP model, cache state, and
environment so the run is reproducible.

### 4. What to look at

- **`summary.png`** is the elevator-pitch artifact: one strip per class with
  its prototypes on the left and criticisms on the right.
- **`class_<name>.png`** zooms into a single class. Prototypes should look
  like archetypal members; criticisms should look unusual (heavy occlusion,
  unusual pose, edge-case backgrounds, sometimes plain mislabels).
- **`selected_images/<class>/`** is the raw payload — useful if you want to
  drop the picked images into a slide deck, a paper figure, or a downstream
  labeling tool.

## Other datasets

Any directory shaped like

```
my_dataset/
    class_a/
        img1.jpg
        img2.jpg
    class_b/
        img3.jpg
```

works out of the box. Supported extensions: `.jpg`, `.jpeg`, `.png`, `.bmp`,
`.webp`. Subdirectories with no images are skipped with a warning.
