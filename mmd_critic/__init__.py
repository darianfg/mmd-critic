"""mmd-critic-modern: MMD-critic with CLIP embeddings for ImageFolder datasets."""

from mmd_critic.core import (
    mmd_squared,
    select_criticisms,
    select_prototypes,
    witness_function,
)
from mmd_critic.kernels import auto_gamma, rbf_kernel
from mmd_critic.pipeline import MMDCriticPipeline
from mmd_critic.visualize import (
    create_class_grid,
    create_summary_grid,
    sanitize_filename,
)

__all__ = [
    "MMDCriticPipeline",
    "auto_gamma",
    "create_class_grid",
    "create_summary_grid",
    "mmd_squared",
    "rbf_kernel",
    "sanitize_filename",
    "select_criticisms",
    "select_prototypes",
    "witness_function",
]

__version__ = "0.1.0"
