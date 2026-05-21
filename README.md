# mmd-critic-modern

A modern, generic implementation of **MMD-critic** (Kim, Khanna, Koyejo,
NeurIPS 2016) on top of **CLIP** image embeddings, working out of the box on
any `ImageFolder` dataset.

## What it does

Given an image classification dataset organized as one subdirectory per class,
`mmd-critic-modern` selects, per class:

- **Prototypes** — a small set of images that *summarize* the class (best
  representatives of the underlying distribution).
- **Criticisms** — a small set of images that the prototype set fails to
  explain (atypical, edge-case, or mislabeled instances).

It is useful for dataset auditing, qualitative model analysis, slide-deck
worthy examples, and as a building block for example-based explainability
workflows. Selection runs purely on pre-computed embeddings, so it scales to
tens of thousands of images per class on a single CPU.

## Installation

```bash
git clone https://github.com/darianfg/mmd-critic-modern.git
cd mmd-critic-modern
pip install -e .
```

A working PyTorch install is required. Because `open_clip_torch` pulls in
`timm`, which imports `torchvision`, both `torch` and `torchvision` must come
from the **same** wheel index — otherwise you'll see
``RuntimeError: operator torchvision::nms does not exist`` at runtime.

CPU-only:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e .
```

CUDA: pick the matching wheels (both `torch` and `torchvision`) from
[pytorch.org](https://pytorch.org/get-started/locally/) before
`pip install -e .`.

## Quick start (CLI)

```bash
mmd-critic \
    --dataset ./path/to/imagefolder \
    --output-dir ./mmd_results \
    --n-prototypes 5 \
    --n-criticisms 3
```

First run encodes the dataset with CLIP and caches the embeddings to
`.mmd_cache/`. Subsequent runs reuse the cache (instant) unless the dataset
or model changes.

## Output structure

```
mmd_results/
├── results.json          # selection results (schema v1.0)
├── run_metadata.json     # CLI args, environment, cache state, timing
├── summary.png           # multi-class overview (auto-paginated if needed)
├── class_<name>.png      # one grid per class (title + protos + criticisms)
└── selected_images/      # optional, rank-prefixed copies of picked images
    └── <class>/
        ├── prototypes/01_<original>.jpg
        └── criticisms/01_<original>.jpg
```

Disable image copies with `--no-copy-images`, disable PNG rendering with
`--no-visualize`.

## Python API

```python
from mmd_critic import MMDCriticPipeline

pipe = MMDCriticPipeline(
    model_name="ViT-B-32",
    pretrained="openai",
    regularizer="logdet",   # or "none"
).fit("/path/to/imagefolder")

results = pipe.select(n_prototypes=5, n_criticisms=3)

for class_name, payload in results.items():
    print(class_name, payload["prototypes"], payload["criticisms"])
```

If you already have your own embeddings (DINO, BYOL, custom backbone), skip
CLIP entirely:

```python
pipe = MMDCriticPipeline().fit_from_arrays(
    embeddings,    # (n, d) float32
    image_paths,   # list[str] of length n
    labels,        # (n,) int64
    class_names,   # list[str]
)
```

## How it works

MMD-critic frames prototype selection as greedy maximization of a submodular
objective that minimizes the maximum mean discrepancy (MMD²) between the
selected subset and the full class distribution under an RBF kernel. The
greedy step admits a closed-form update, so each prototype costs `O(n²)`.

Criticisms are picked from the remaining points by maximizing the
witness-function magnitude `|μ_P(x) − μ_Q(x)|`, optionally regularized by a
log-determinant term (`regularizer="logdet"`) that discourages selecting
near-duplicate criticisms. The log-det update is done incrementally via a
Schur-complement formula in `O(|C|²)` per criticism.

See the original paper for the full derivation:
[Kim, Khanna, Koyejo (2016)](https://proceedings.neurips.cc/paper/2016/hash/5680522b8e2bb01943234bce7bf84534-Abstract.html).

## Configuration

| Flag | Default | Notes |
|---|---|---|
| `--dataset` | required | Root of an ImageFolder. |
| `--output-dir` | required | Where artifacts are written. |
| `--n-prototypes` | `5` | Clipped if a class has fewer images. |
| `--n-criticisms` | `3` | Reduced to fit remaining capacity. |
| `--model` | `ViT-B-32` | Any `open_clip` model identifier. |
| `--pretrained` | `openai` | Any matching pretrained tag. |
| `--regularizer` | `logdet` | `logdet` or `none`. |
| `--gamma` | auto | Fixed RBF γ (mutually exclusive with `--per-class-gamma`). |
| `--per-class-gamma` | off | Each class gets its own median-heuristic γ. |
| `--cache-dir` | `.mmd_cache` | Embedding cache directory. |
| `--device` | `auto` | `auto` / `cuda` / `mps` / `cpu`. |
| `--batch-size` | auto | 32 on MPS, 64 elsewhere. |
| `--seed` | `42` | Seeds NumPy and torch. |
| `--no-copy-images` | off | Skip `selected_images/`. |
| `--no-visualize` | off | Skip PNG rendering. |
| `-v / --verbose` | off | DEBUG logging + tracebacks on unexpected errors. |
| `-q / --quiet` | off | WARNING and above only. |

See `examples/` for a worked CIFAR-10 walkthrough.

## Citation

If you use this code in academic work, please cite both the original paper
and this implementation. The repository ships a `CITATION.cff` so GitHub's
"Cite this repository" button works.

```bibtex
@inproceedings{kim2016mmd,
  title={Examples are not Enough, Learn to Criticize! Criticism for Interpretability},
  author={Kim, Been and Khanna, Rajiv and Koyejo, Oluwasanmi},
  booktitle={Advances in Neural Information Processing Systems},
  year={2016}
}
```

## License

MIT — see `LICENSE`.

## Acknowledgments

This project owes its algorithmic content to Been Kim's original MMD-critic
work and to the readability of Maximilian Idahl's
[reference implementation](https://github.com/maxidl/MMD-critic). The
modernization (CLIP embeddings, ImageFolder I/O, cache, CLI, visualizations)
is original.
