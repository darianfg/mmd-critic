"""CLIP-based image embedder.

Wraps ``open_clip`` to produce L2-normalized image embeddings. Designed to
fail soft on corrupt images: any file that fails to decode is recorded, a
warning is logged with its path, and its embedding row is filled with NaN
so that downstream code can filter by ``np.isnan(embeddings).any(axis=1)``.
This keeps the row indexing aligned with the input ``image_paths`` /
``labels`` arrays.
"""

from __future__ import annotations

import logging
from typing import Iterable

import numpy as np

logger = logging.getLogger(__name__)


def _resolve_device(requested: str | None) -> str:
    """Pick a torch device: explicit > CUDA > MPS > CPU."""
    import torch

    if requested is not None:
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if (
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    ):
        return "mps"
    return "cpu"


def _default_batch_size(device: str) -> int:
    # open_clip on MPS has a known issue with larger batch sizes that can
    # abort silently, so we cap at 32 there. CPU and CUDA tolerate 64 fine.
    return 32 if device == "mps" else 64


class CLIPEmbedder:
    """Load a CLIP model from ``open_clip`` and produce image embeddings."""

    def __init__(
        self,
        model_name: str = "ViT-B-32",
        pretrained: str = "openai",
        device: str | None = None,
        batch_size: int | None = None,
    ) -> None:
        import open_clip
        import torch
        from PIL import Image

        self.model_name = model_name
        self.pretrained = pretrained
        self.device = _resolve_device(device)
        self.batch_size = (
            batch_size if batch_size is not None else _default_batch_size(self.device)
        )

        logger.info(
            "Loading CLIP model_name=%s pretrained=%s on device=%s (batch_size=%d)",
            model_name,
            pretrained,
            self.device,
            self.batch_size,
        )
        # The OpenAI CLIP release uses QuickGELU; open_clip's default GELU
        # silently degrades feature quality otherwise (and emits a warning).
        extra_kwargs = {}
        if pretrained == "openai":
            extra_kwargs["force_quick_gelu"] = True
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, device=self.device, **extra_kwargs
        )
        self.model.eval()

        # Probe embedding dimensionality with a single dummy forward pass.
        dummy = self.preprocess(Image.new("RGB", (224, 224))).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            self.embed_dim = int(self.model.encode_image(dummy).shape[-1])
        logger.info("CLIP image embedding dimensionality: %d", self.embed_dim)

    def encode_images(
        self, image_paths: Iterable[str], show_progress: bool = True
    ) -> np.ndarray:
        """Encode a list of image paths into L2-normalized embeddings.

        Images that fail to decode contribute a row of ``NaN`` so that the
        output stays aligned with ``image_paths``. A summary is logged at the
        end with the number of failures.

        Args:
            image_paths: Iterable of file paths to encode.
            show_progress: If True, display a ``tqdm`` progress bar.

        Returns:
            ``float32`` array of shape ``(len(image_paths), embed_dim)``.
        """
        import torch
        from PIL import Image, UnidentifiedImageError
        from tqdm import tqdm

        paths = list(image_paths)
        n = len(paths)
        embeddings = np.full((n, self.embed_dim), np.nan, dtype=np.float32)
        failed: list[str] = []

        if n == 0:
            return embeddings

        batches = range(0, n, self.batch_size)
        iterator = tqdm(batches, desc="CLIP encoding", unit="batch") if show_progress else batches

        with torch.inference_mode():
            for start in iterator:
                end = min(start + self.batch_size, n)
                tensors: list[torch.Tensor] = []
                indices: list[int] = []
                for i in range(start, end):
                    try:
                        img = Image.open(paths[i]).convert("RGB")
                        tensors.append(self.preprocess(img))
                        indices.append(i)
                    except (UnidentifiedImageError, OSError, ValueError) as exc:
                        logger.warning("Failed to load image %s: %s", paths[i], exc)
                        failed.append(paths[i])

                if not tensors:
                    continue

                batch = torch.stack(tensors).to(self.device)
                feats = self.model.encode_image(batch)
                feats = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                feats_np = feats.detach().cpu().numpy().astype(np.float32)

                for k, idx in enumerate(indices):
                    embeddings[idx] = feats_np[k]

        if failed:
            logger.warning(
                "CLIP encoder: %d/%d images failed to decode and were left as NaN. "
                "Filter with `~np.isnan(embeddings).any(axis=1)` before use.",
                len(failed),
                n,
            )
        return embeddings
