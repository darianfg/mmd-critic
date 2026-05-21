# Changelog

All notable changes to this project will be documented in this file. Format
loosely follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the
project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-05-21

Initial release.

### Features
- Per-class greedy prototype selection (Kim et al., NeurIPS 2016).
- Criticism selection with optional log-determinant regularizer (incremental
  Schur complement update, O(|C|²) per step).
- CLIP image embeddings via `open_clip_torch` (any ViT variant, default
  `ViT-B-32` / `openai`).
- ImageFolder dataset loader with lazy file enumeration.
- On-disk embedding cache (`.npz`) keyed by SHA-256 over relative paths, file
  sizes, class names, model name, and pretrained tag. Atomic writes via
  `.tmp` + `os.replace`.
- NaN-row preservation for corrupt images: failed decodes produce NaN
  embeddings that downstream code filters out, keeping array indexing aligned.
- `MMDCriticPipeline.fit_from_arrays` so users can plug in their own
  embeddings (DINO, BYOL, custom backbones).
- Auto-bandwidth γ via median heuristic; per-class or shared mode.
- Visualization (`create_class_grid`, `create_summary_grid`) with paginated
  multi-class summaries and aspect-ratio-preserving thumbnails.
- Command-line interface (`mmd-critic`) producing a reproducible artifact
  tree: `results.json` (schema v1.0), `run_metadata.json` (env, cache state,
  git rev, wall time), per-class PNGs, paginated summary, and optional
  `selected_images/` directory with rank-prefixed copies of picked images.
- 52 tests covering core algorithm, kernels, data loader, cache, pipeline,
  visualization, and CLI (end-to-end + error paths).
