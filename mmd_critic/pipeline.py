"""End-to-end MMD-critic pipeline.

Glues data loading, CLIP embedding (with cache), and per-class prototype +
criticism selection. Per-class processing is sequential so the largest object
in memory is the kernel matrix for a single class — important for datasets
where some classes have thousands of images (HAM10000's ``nv`` class, etc.).

Three places the pipeline policy is deliberately opinionated:

* **Small classes.** If a class has fewer images than ``n_prototypes +
  n_criticisms``, the request is silently clipped (``n_prototypes`` is honored
  first, ``n_criticisms`` gets whatever is left) and the adjustment is logged
  at INFO. Classes with zero usable images are skipped with a warning.

* **Gamma selection.** Three modes, in priority order:
    1. ``gamma=<float>`` at init: fixed bandwidth for every class.
    2. ``per_class_gamma=True``: each class gets its own median-heuristic γ.
    3. default: one ``auto_gamma`` over the full dataset, reused per class —
       this keeps MMD² values comparable across classes (useful for
       publication-style tables).

* **Corrupt images.** Rows with NaN embeddings (from
  :class:`mmd_critic.embeddings.CLIPEmbedder` failures) are dropped before
  selection runs. ``image_paths`` and ``labels`` are filtered to stay aligned.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from mmd_critic.cache import (
    _dataset_fingerprint,
    get_cache_path,
    load_embeddings,
    save_embeddings,
)
from mmd_critic.core import mmd_squared, select_criticisms, select_prototypes
from mmd_critic.data import load_imagefolder
from mmd_critic.kernels import auto_gamma, rbf_kernel

logger = logging.getLogger(__name__)


class MMDCriticPipeline:
    """High-level orchestrator for the MMD-critic algorithm on an ImageFolder."""

    def __init__(
        self,
        model_name: str = "ViT-B-32",
        pretrained: str = "openai",
        gamma: float | None = None,
        regularizer: str = "logdet",
        cache_dir: str | Path = ".mmd_cache",
        device: str | None = None,
        batch_size: int | None = None,
        per_class_gamma: bool = False,
    ) -> None:
        if regularizer not in ("logdet", "none"):
            raise ValueError(
                f"regularizer must be 'logdet' or 'none', got {regularizer!r}"
            )
        if gamma is not None and per_class_gamma:
            raise ValueError(
                "Set either gamma=<float> or per_class_gamma=True, not both."
            )

        self.model_name = model_name
        self.pretrained = pretrained
        self.gamma_user = gamma
        self.regularizer = regularizer
        self.cache_dir = str(cache_dir)
        self.device = device
        self.batch_size = batch_size
        self.per_class_gamma = per_class_gamma

        # Populated by fit/fit_from_arrays.
        self.embeddings: np.ndarray | None = None
        self.image_paths: list[str] | None = None
        self.labels: np.ndarray | None = None
        self.class_names: list[str] | None = None
        self.dataset_root: str | None = None
        self._fingerprint: str | None = None
        self._global_gamma: float | None = None

        # Run telemetry surfaced for the CLI / external consumers.
        self.cache_hit: bool | None = None
        self.cache_path: str | None = None
        self.n_loaded_before_filter: int | None = None
        self.n_dropped_nan: int | None = None
        self.device_used: str | None = None
        self.embed_dim: int | None = None

    # ------------------------------------------------------------------ fit

    def fit(self, dataset_root: str | Path) -> "MMDCriticPipeline":
        """Load the dataset and produce embeddings (using the cache if valid).

        Args:
            dataset_root: Path to an ImageFolder.

        Returns:
            ``self`` for chaining.
        """
        dataset_root = str(Path(dataset_root).expanduser().resolve())
        image_paths, labels, class_names = load_imagefolder(dataset_root)
        fingerprint = _dataset_fingerprint(
            dataset_root, image_paths, class_names, self.model_name, self.pretrained
        )
        cache_path = get_cache_path(
            self.cache_dir,
            dataset_root,
            self.model_name,
            self.pretrained,
            image_paths,
            class_names,
        )

        self.cache_path = cache_path
        cached = load_embeddings(cache_path, expected_fingerprint=fingerprint)
        if cached is not None:
            logger.info(
                "Cache hit: loaded %d embeddings from %s",
                cached["embeddings"].shape[0],
                cache_path,
            )
            embeddings = cached["embeddings"]
            image_paths = cached["image_paths"]
            labels = cached["labels"]
            class_names = cached["class_names"]
            self.cache_hit = True
            self.embed_dim = int(embeddings.shape[1])
        else:
            logger.info("Cache miss; running CLIP encoder.")
            # Lazy import: keeps tests using fit_from_arrays free of torch.
            from mmd_critic.embeddings import CLIPEmbedder

            embedder = CLIPEmbedder(
                model_name=self.model_name,
                pretrained=self.pretrained,
                device=self.device,
                batch_size=self.batch_size,
            )
            self.device_used = embedder.device
            self.embed_dim = embedder.embed_dim
            embeddings = embedder.encode_images(image_paths)
            save_embeddings(
                cache_path,
                embeddings,
                image_paths,
                labels,
                class_names,
                metadata={
                    "fingerprint": fingerprint,
                    "model": self.model_name,
                    "pretrained": self.pretrained,
                    "embed_dim": int(embeddings.shape[1]),
                },
            )
            self.cache_hit = False

        self._populate_filtered(
            embeddings, image_paths, labels, class_names,
            dataset_root=dataset_root, fingerprint=fingerprint,
        )
        return self

    def fit_from_arrays(
        self,
        embeddings: np.ndarray,
        image_paths: list[str],
        labels: np.ndarray,
        class_names: list[str],
    ) -> "MMDCriticPipeline":
        """Bypass the loader and embedder; use precomputed arrays directly.

        Useful for tests, for users with their own embeddings (DINO, BYOL,
        custom backbones), and for re-running ``select`` with different
        hyperparameters without re-doing data IO.
        """
        embeddings = np.asarray(embeddings)
        labels = np.asarray(labels, dtype=np.int64)
        if not (
            embeddings.shape[0] == len(image_paths) == labels.shape[0]
        ):
            raise ValueError(
                "embeddings, image_paths, labels must all have the same length; "
                f"got {embeddings.shape[0]}, {len(image_paths)}, {labels.shape[0]}"
            )
        self._populate_filtered(
            embeddings, list(image_paths), labels, list(class_names),
            dataset_root=None, fingerprint=None,
        )
        return self

    def _populate_filtered(
        self,
        embeddings: np.ndarray,
        image_paths: list[str],
        labels: np.ndarray,
        class_names: list[str],
        *,
        dataset_root: str | None,
        fingerprint: str | None,
    ) -> None:
        if np.issubdtype(embeddings.dtype, np.floating):
            valid = ~np.isnan(embeddings).any(axis=1)
        else:
            valid = np.ones(embeddings.shape[0], dtype=bool)
        n_invalid = int((~valid).sum())
        if n_invalid > 0:
            logger.warning(
                "Dropping %d/%d rows with NaN embeddings before selection.",
                n_invalid, embeddings.shape[0],
            )
        self.n_loaded_before_filter = int(embeddings.shape[0])
        self.n_dropped_nan = n_invalid
        self.embeddings = embeddings[valid].astype(np.float32, copy=False)
        self.image_paths = [p for p, v in zip(image_paths, valid) if v]
        self.labels = labels[valid]
        self.class_names = list(class_names)
        self.dataset_root = dataset_root
        self._fingerprint = fingerprint
        self._global_gamma = None  # invalidate cached gamma on refit
        if self.embed_dim is None and embeddings.ndim == 2:
            self.embed_dim = int(embeddings.shape[1])

    # --------------------------------------------------------------- select

    def select(self, n_prototypes: int, n_criticisms: int) -> dict:
        """Run per-class greedy MMD-critic selection.

        Args:
            n_prototypes: Desired prototypes per class (may be clipped down on
                small classes; see module docstring).
            n_criticisms: Desired criticisms per class.

        Returns:
            ``{class_name: {prototypes, criticisms, prototype_indices_global,
            criticism_indices_global, mmd_squared, gamma, n_class_images}}``.
            ``prototype_indices_global`` and ``criticism_indices_global`` index
            into :attr:`image_paths` / :attr:`embeddings` (post-NaN-filter).
        """
        if self.embeddings is None:
            raise RuntimeError("Call fit() or fit_from_arrays() before select().")
        if n_prototypes < 1:
            raise ValueError(f"n_prototypes must be >= 1, got {n_prototypes}")
        if n_criticisms < 0:
            raise ValueError(f"n_criticisms must be >= 0, got {n_criticisms}")

        base_gamma = self._resolve_base_gamma()

        results: dict[str, dict] = {}
        for class_idx, class_name in enumerate(self.class_names):
            class_indices_global = np.where(self.labels == class_idx)[0]
            n_class = class_indices_global.size

            if n_class == 0:
                logger.warning(
                    "Class %r has no surviving images; skipping.", class_name
                )
                continue

            n_p_eff = min(n_prototypes, n_class)
            n_c_eff = min(n_criticisms, max(0, n_class - n_p_eff))
            if n_p_eff < n_prototypes or n_c_eff < n_criticisms:
                logger.info(
                    "Class %r has only %d images; reducing to %d prototypes + "
                    "%d criticisms (requested %d + %d).",
                    class_name, n_class, n_p_eff, n_c_eff,
                    n_prototypes, n_criticisms,
                )
            if n_p_eff < 1:
                logger.warning(
                    "Class %r has %d images, none selectable; skipping.",
                    class_name, n_class,
                )
                continue

            X_class = self.embeddings[class_indices_global]
            if base_gamma is None:  # per-class mode
                if n_class < 2:
                    logger.warning(
                        "Class %r has %d image(s); can't fit per-class gamma, "
                        "using gamma=1.0 as fallback.",
                        class_name, n_class,
                    )
                    gamma_eff = 1.0
                else:
                    gamma_eff = auto_gamma(X_class)
            else:
                gamma_eff = base_gamma

            K = rbf_kernel(X_class, gamma=gamma_eff)
            proto_local = select_prototypes(K, n_p_eff)
            if n_c_eff > 0:
                crit_local = select_criticisms(
                    K, proto_local, n_c_eff, regularizer=self.regularizer
                )
            else:
                crit_local = np.array([], dtype=np.int64)

            proto_global = class_indices_global[proto_local]
            crit_global = (
                class_indices_global[crit_local]
                if crit_local.size
                else np.array([], dtype=np.int64)
            )
            class_mmd = mmd_squared(K, proto_local)

            results[class_name] = {
                "prototypes": [self.image_paths[int(i)] for i in proto_global],
                "criticisms": [self.image_paths[int(i)] for i in crit_global],
                "prototype_indices_global": [int(i) for i in proto_global],
                "criticism_indices_global": [int(i) for i in crit_global],
                "mmd_squared": float(class_mmd),
                "gamma": float(gamma_eff),
                "n_class_images": int(n_class),
            }
            # Release the kernel matrix before processing the next class so
            # peak memory stays bounded by the largest single-class K.
            del K

        return results

    def _resolve_base_gamma(self) -> float | None:
        """Return the gamma to share across classes, or ``None`` for per-class.

        Caches the global heuristic result on the instance so multiple
        ``select()`` calls don't recompute it.
        """
        if self.gamma_user is not None:
            self._global_gamma = float(self.gamma_user)
            return float(self.gamma_user)
        if self.per_class_gamma:
            return None
        if self._global_gamma is None:
            self._global_gamma = auto_gamma(self.embeddings)
            logger.info(
                "Computed global auto_gamma = %.6g over %d embeddings.",
                self._global_gamma, self.embeddings.shape[0],
            )
        return self._global_gamma
