"""Utility modules for IDOF-Net.

Provides evaluation metrics, eigenfunction computation, optimal transport
utilities, visualization tools, and I/O helpers for medical imaging data.
"""

from idofnet.utils.metrics import (
    dice_score,
    hausdorff_distance_95,
    average_symmetric_surface_distance,
    compute_auc,
)
from idofnet.utils.eigenfunctions import LaplaceBeltramiEigen
from idofnet.utils.ot_utils import sinkhorn_distance, wasserstein_distance_approx
from idofnet.utils.io_utils import (
    load_nifti,
    save_nifti,
    load_checkpoint,
    save_checkpoint,
    load_config,
)

__all__ = [
    "dice_score",
    "hausdorff_distance_95",
    "average_symmetric_surface_distance",
    "compute_auc",
    "LaplaceBeltramiEigen",
    "sinkhorn_distance",
    "wasserstein_distance_approx",
    "load_nifti",
    "save_nifti",
    "load_checkpoint",
    "save_checkpoint",
    "load_config",
]
