"""Command-line interface for mmd-critic-modern.

Entry point: ``mmd-critic`` (registered in pyproject.toml) or
``python -m mmd_critic``. Drives the full pipeline end-to-end and writes a
reproducible artifact directory:

::

    <output-dir>/
        results.json          # selection results, schema v1.0
        run_metadata.json     # CLI args, environment, timing, cache state
        summary.png[_NNN]     # multi-class overview (paginated if needed)
        class_<safe>.png      # one per class
        selected_images/      # optional copies of the picked images (rank-prefixed)
            <class>/prototypes/01_<original>.jpg
            <class>/criticisms/01_<original>.jpg

The CLI is intentionally non-interactive: validation errors exit with code 2
(no traceback), Ctrl+C exits with 130, unexpected errors exit with 1 and
suggest ``--verbose`` for the traceback.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import shlex
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from mmd_critic import __version__
from mmd_critic.pipeline import MMDCriticPipeline
from mmd_critic.visualize import (
    create_class_grid,
    create_summary_grid,
    sanitize_filename,
)

logger = logging.getLogger("mmd_critic.cli")

_RESULTS_SCHEMA = "1.0"
_METADATA_SCHEMA = "1.0"


# --------------------------------------------------------------------- errors


class _CLIError(Exception):
    """User-facing CLI error: printed without traceback, controls exit code."""

    def __init__(self, message: str, exit_code: int = 2) -> None:
        super().__init__(message)
        self.exit_code = exit_code


# --------------------------------------------------------------- log counter


class _LevelCounter(logging.Handler):
    """A logging handler that counts records by level for end-of-run reporting."""

    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.warnings = 0
        self.errors = 0

    def emit(self, record: logging.LogRecord) -> None:
        if record.levelno >= logging.ERROR:
            self.errors += 1
        elif record.levelno >= logging.WARNING:
            self.warnings += 1


# --------------------------------------------------------------- argparser


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="mmd-critic",
        description=(
            "Select prototypes and criticisms from an ImageFolder dataset using "
            "MMD-critic on CLIP image embeddings."
        ),
    )
    p.add_argument(
        "--dataset",
        required=True,
        help="Path to an ImageFolder dataset (root with one subdirectory per class).",
    )
    p.add_argument(
        "--output-dir",
        required=True,
        help="Directory where results.json / *.png / selected_images/ are written.",
    )
    p.add_argument(
        "--n-prototypes",
        type=int,
        default=5,
        help="Prototypes per class (default: 5). Clipped if a class is smaller.",
    )
    p.add_argument(
        "--n-criticisms",
        type=int,
        default=3,
        help="Criticisms per class (default: 3). May be reduced after clipping.",
    )
    p.add_argument(
        "--model",
        default="ViT-B-32",
        help="open_clip model name (default: ViT-B-32).",
    )
    p.add_argument(
        "--pretrained",
        default="openai",
        help="open_clip pretrained tag (default: openai).",
    )
    p.add_argument(
        "--regularizer",
        choices=("logdet", "none"),
        default="logdet",
        help="Criticism selection regularizer (default: logdet).",
    )

    gamma_group = p.add_mutually_exclusive_group()
    gamma_group.add_argument(
        "--gamma",
        type=float,
        default=None,
        help="Fixed RBF gamma for every class (default: auto).",
    )
    gamma_group.add_argument(
        "--per-class-gamma",
        action="store_true",
        help="Compute the median-heuristic gamma independently per class.",
    )

    p.add_argument(
        "--cache-dir",
        default=".mmd_cache",
        help="Directory for the embedding cache (default: .mmd_cache).",
    )
    p.add_argument(
        "--device",
        default="auto",
        help=(
            "Torch device for CLIP. 'auto' picks cuda > mps > cpu. "
            "Pass e.g. 'cuda', 'cpu', or 'mps' to force one (default: auto)."
        ),
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="CLIP batch size (default: 32 on MPS, 64 elsewhere).",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed for NumPy and torch RNGs (default: 42).",
    )
    p.add_argument(
        "--no-copy-images",
        action="store_true",
        help="Skip copying selected image files into selected_images/.",
    )
    p.add_argument(
        "--no-visualize",
        action="store_true",
        help="Skip rendering summary.png / class_*.png.",
    )

    verbosity = p.add_mutually_exclusive_group()
    verbosity.add_argument(
        "-v", "--verbose", action="store_true",
        help="Verbose logging (DEBUG).",
    )
    verbosity.add_argument(
        "-q", "--quiet", action="store_true",
        help="Quiet logging (WARNING and above only).",
    )
    return p


# --------------------------------------------------------------- helpers


def _setup_logging(verbose: bool, quiet: bool) -> None:
    if verbose:
        level = logging.DEBUG
    elif quiet:
        level = logging.WARNING
    else:
        level = logging.INFO
    logging.basicConfig(
        level=level,
        format="[%(asctime)s] %(levelname)-5s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )


def _seed_everything(seed: int) -> None:
    import numpy as np

    np.random.seed(seed)
    try:
        import torch  # noqa: WPS433
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _validate_args(args: argparse.Namespace) -> None:
    dataset = Path(args.dataset).expanduser()
    if not dataset.exists():
        raise _CLIError(f"--dataset path does not exist: {dataset}")
    if not dataset.is_dir():
        raise _CLIError(f"--dataset is not a directory: {dataset}")
    if args.n_prototypes < 1:
        raise _CLIError(f"--n-prototypes must be >= 1, got {args.n_prototypes}")
    if args.n_criticisms < 0:
        raise _CLIError(f"--n-criticisms must be >= 0, got {args.n_criticisms}")
    if args.batch_size is not None and args.batch_size < 1:
        raise _CLIError(f"--batch-size must be >= 1, got {args.batch_size}")


def _resolve_device_arg(device: str) -> str | None:
    """Map ``'auto'`` -> ``None`` so the pipeline / embedder auto-detect."""
    return None if device == "auto" else device


def _git_info(cwd: str | Path) -> dict:
    """Return git rev/dirty if cwd is in a git repo, else {}."""
    try:
        rev = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(cwd), capture_output=True, text=True, check=True, timeout=2,
        ).stdout.strip()
        dirty_out = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(cwd), capture_output=True, text=True, check=True, timeout=2,
        ).stdout
        return {"git_rev": rev, "git_dirty": bool(dirty_out.strip())}
    except (subprocess.SubprocessError, FileNotFoundError, OSError):
        return {}


def _env_info() -> dict:
    env: dict = {
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    for name, import_name in (
        ("torch", "torch"),
        ("open_clip_torch", "open_clip"),
        ("numpy", "numpy"),
        ("Pillow", "PIL"),
        ("scikit_learn", "sklearn"),
    ):
        # Catch RuntimeError too: a broken install (e.g. torch / torchvision
        # ABI mismatch) raises RuntimeError on import, and we don't want the
        # metadata-collection step to take down the whole run.
        try:
            mod = __import__(import_name)
            env[name] = getattr(mod, "__version__", "unknown")
        except (ImportError, RuntimeError) as exc:
            env[name] = f"import_failed: {exc.__class__.__name__}"
    try:
        import torch  # noqa: WPS433
        env["cuda_available"] = bool(torch.cuda.is_available())
        if env["cuda_available"]:
            env["cuda_device_name"] = torch.cuda.get_device_name(0)
    except (ImportError, RuntimeError):
        env["cuda_available"] = False
    return env


# -------------------------------------------------------------- json builders


def _build_results_json(
    pipe: MMDCriticPipeline,
    results: dict,
    args: argparse.Namespace,
) -> dict:
    out_classes: dict = {}
    for class_name, r in results.items():
        out_classes[class_name] = {
            "sanitized_name": sanitize_filename(class_name),
            "n_images": int(r["n_class_images"]),
            "n_prototypes_requested": int(args.n_prototypes),
            "n_prototypes_selected": len(r["prototypes"]),
            "n_criticisms_requested": int(args.n_criticisms),
            "n_criticisms_selected": len(r["criticisms"]),
            "gamma_used": float(r["gamma"]),
            "mmd_squared_residual": float(r["mmd_squared"]),
            "prototypes": [
                {"rank": i + 1, "original_path": path, "global_index": int(gi)}
                for i, (path, gi) in enumerate(
                    zip(r["prototypes"], r["prototype_indices_global"])
                )
            ],
            "criticisms": [
                {"rank": i + 1, "original_path": path, "global_index": int(gi)}
                for i, (path, gi) in enumerate(
                    zip(r["criticisms"], r["criticism_indices_global"])
                )
            ],
        }

    n_used = int(pipe.embeddings.shape[0]) if pipe.embeddings is not None else 0
    n_loaded = pipe.n_loaded_before_filter or n_used
    return {
        "schema_version": _RESULTS_SCHEMA,
        "dataset_root": pipe.dataset_root,
        "n_classes": len(pipe.class_names) if pipe.class_names else 0,
        "n_images_total": n_loaded,
        "n_images_used": n_used,
        "n_images_dropped_nan": pipe.n_dropped_nan or 0,
        "classes": out_classes,
    }


def _build_run_metadata(
    pipe: MMDCriticPipeline,
    args: argparse.Namespace,
    wall_seconds: float,
    counter: _LevelCounter,
    argv: list[str],
) -> dict:
    config = {
        "dataset_root": str(Path(args.dataset).expanduser().resolve()),
        "output_dir": str(Path(args.output_dir).expanduser().resolve()),
        "n_prototypes": int(args.n_prototypes),
        "n_criticisms": int(args.n_criticisms),
        "model": args.model,
        "pretrained": args.pretrained,
        "regularizer": args.regularizer,
        "gamma": args.gamma,
        "per_class_gamma": bool(args.per_class_gamma),
        "cache_dir": str(Path(args.cache_dir).expanduser().resolve()),
        "batch_size": args.batch_size,
        "device_requested": args.device,
        "device_used": pipe.device_used,
        "seed": int(args.seed),
        "no_copy_images": bool(args.no_copy_images),
        "no_visualize": bool(args.no_visualize),
    }
    meta = {
        "schema_version": _METADATA_SCHEMA,
        "package_version": __version__,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "wall_time_seconds": round(wall_seconds, 3),
        "command_line": shlex.join([sys.argv[0], *argv] if argv else sys.argv),
        "config": config,
        "environment": _env_info(),
        "cache": {
            "embeddings_cache_hit": pipe.cache_hit,
            "embeddings_cache_path": pipe.cache_path,
            "embed_dim": pipe.embed_dim,
        },
        "warnings_count": counter.warnings,
        "errors_count": counter.errors,
    }
    meta.update(_git_info(os.getcwd()))
    return meta


# --------------------------------------------------------------- writers


def _copy_selected_images(output_dir: Path, results: dict) -> int:
    """Copy each selected image to ``selected_images/<safe>/{prototypes,criticisms}/<NN>_<name>``.

    Returns the number of files copied.
    """
    base = output_dir / "selected_images"
    base.mkdir(parents=True, exist_ok=True)
    n_copied = 0
    for class_name, r in results.items():
        safe = sanitize_filename(class_name)
        for kind in ("prototypes", "criticisms"):
            sub = base / safe / kind
            sub.mkdir(parents=True, exist_ok=True)
            for rank, src in enumerate(r[kind], start=1):
                src_path = Path(src)
                dst = sub / f"{rank:02d}_{src_path.name}"
                try:
                    shutil.copy2(src_path, dst)
                    n_copied += 1
                except OSError as exc:
                    logger.warning("Failed to copy %s -> %s: %s", src_path, dst, exc)
    return n_copied


def _render_visualizations(output_dir: Path, results: dict) -> tuple[list[str], int]:
    """Render summary + per-class grids. Returns (summary_paths, n_class_grids)."""
    summary_paths = create_summary_grid(results, output_dir / "summary.png")
    n_grids = 0
    for class_name, r in results.items():
        safe = sanitize_filename(class_name)
        create_class_grid(
            class_name,
            r["prototypes"],
            r["criticisms"],
            output_dir / f"class_{safe}.png",
        )
        n_grids += 1
    return summary_paths, n_grids


def _print_summary(
    args: argparse.Namespace,
    pipe: MMDCriticPipeline,
    results: dict,
    wall: float,
    output_dir: Path,
    counter: _LevelCounter,
    n_class_grids: int,
    n_images_copied: int,
) -> None:
    n_p_total = sum(len(r["prototypes"]) for r in results.values())
    n_c_total = sum(len(r["criticisms"]) for r in results.values())
    cache_str = "hit (embeddings reused)" if pipe.cache_hit else "miss (embeddings recomputed)"
    print()
    print(f"MMD-critic completed in {wall:.1f}s")
    print()
    print(f"  Dataset:    {pipe.dataset_root}")
    print(
        f"              {len(pipe.class_names) if pipe.class_names else 0} classes, "
        f"{pipe.n_loaded_before_filter or 0} images "
        f"({pipe.n_dropped_nan or 0} dropped due to NaN)"
    )
    print(f"  Cache:      {cache_str}")
    print(f"  Selected:   {n_p_total} prototypes + {n_c_total} criticisms "
          f"across {len(results)} classes")
    print()
    print(f"  Results written to: {output_dir}/")
    print("    - results.json")
    print("    - run_metadata.json")
    if not args.no_visualize:
        print("    - summary.png")
        print(f"    - {n_class_grids} class visualizations")
    if not args.no_copy_images:
        print(f"    - selected_images/ ({n_images_copied} images copied)")
    if counter.warnings or counter.errors:
        print()
        print(f"  Warnings: {counter.warnings}   Errors: {counter.errors}   "
              f"(see log above)")
    print()


# ----------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _setup_logging(args.verbose, args.quiet)
    _seed_everything(args.seed)

    counter = _LevelCounter()
    logging.getLogger().addHandler(counter)

    try:
        _validate_args(args)

        output_dir = Path(args.output_dir).expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)

        t0 = time.perf_counter()
        pipe = MMDCriticPipeline(
            model_name=args.model,
            pretrained=args.pretrained,
            gamma=args.gamma,
            regularizer=args.regularizer,
            cache_dir=args.cache_dir,
            device=_resolve_device_arg(args.device),
            batch_size=args.batch_size,
            per_class_gamma=args.per_class_gamma,
        )
        pipe.fit(args.dataset)
        results = pipe.select(args.n_prototypes, args.n_criticisms)
        wall = time.perf_counter() - t0

        if not results:
            raise _CLIError(
                "No class produced any selection (all classes empty after NaN filter "
                "or below the prototype threshold). Check the dataset.",
                exit_code=2,
            )

        (output_dir / "results.json").write_text(
            json.dumps(_build_results_json(pipe, results, args), indent=2)
        )

        # run_metadata is written last so wall_time and counters reflect the
        # full run, but the file is small so a partial write isn't a concern.
        metadata = _build_run_metadata(pipe, args, wall, counter, argv or sys.argv[1:])
        (output_dir / "run_metadata.json").write_text(
            json.dumps(metadata, indent=2)
        )

        n_class_grids = 0
        if not args.no_visualize:
            _, n_class_grids = _render_visualizations(output_dir, results)

        n_copied = 0
        if not args.no_copy_images:
            n_copied = _copy_selected_images(output_dir, results)

        _print_summary(
            args, pipe, results, wall, output_dir, counter,
            n_class_grids=n_class_grids,
            n_images_copied=n_copied,
        )
        return 0

    except KeyboardInterrupt:
        print("\nInterrupted by user.", file=sys.stderr)
        return 130
    except _CLIError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return exc.exit_code
    except Exception as exc:  # noqa: BLE001
        if args.verbose:
            raise
        print(f"Unexpected error: {exc}", file=sys.stderr)
        print("Run with --verbose to see the full traceback.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
