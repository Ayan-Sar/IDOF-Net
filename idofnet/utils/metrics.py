"""Evaluation Metrics for Medical Image Segmentation.

Implements standard segmentation evaluation metrics used in medical imaging:
  - Dice Similarity Coefficient (DSC)
  - Hausdorff Distance 95th percentile (HD95)
  - Average Symmetric Surface Distance (ASSD)
  - AUC-ROC for severity scoring
  - Bootstrap confidence interval estimation

All metrics operate on binary masks and support batched computation.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from torch import Tensor


def dice_score(
    prediction: Tensor,
    target: Tensor,
    threshold: float = 0.5,
    smooth: float = 1e-6,
) -> Tensor:
    """Compute the Dice Similarity Coefficient.

    Parameters
    ----------
    prediction : Tensor, shape (B, 1, *spatial)
        Predicted probability map.
    target : Tensor, shape (B, 1, *spatial)
        Ground-truth binary mask.
    threshold : float
        Threshold for binarising predictions.
    smooth : float
        Smoothing constant to avoid division by zero.

    Returns
    -------
    Tensor
        Per-sample Dice scores, shape (B,).
    """
    pred_bin = (prediction > threshold).float()
    target_f = target.float()

    # Flatten spatial dims
    pred_flat = pred_bin.reshape(pred_bin.shape[0], -1)
    tgt_flat = target_f.reshape(target_f.shape[0], -1)

    intersection = (pred_flat * tgt_flat).sum(dim=-1)
    union = pred_flat.sum(dim=-1) + tgt_flat.sum(dim=-1)

    dice = (2.0 * intersection + smooth) / (union + smooth)
    return dice


def _extract_surface_points(mask_np: np.ndarray) -> np.ndarray:
    """Extract surface voxels from a binary 3D mask using morphological erosion.

    Parameters
    ----------
    mask_np : np.ndarray, shape (*spatial)
        Binary mask.

    Returns
    -------
    np.ndarray, shape (M, ndim)
        Coordinates of surface voxels.
    """
    from scipy import ndimage

    # Erode by 1 voxel
    eroded = ndimage.binary_erosion(mask_np, iterations=1)
    surface = mask_np.astype(bool) & ~eroded
    return np.argwhere(surface).astype(np.float64)


def hausdorff_distance_95(
    prediction: Tensor,
    target: Tensor,
    threshold: float = 0.5,
    voxel_spacing: Optional[tuple[float, ...]] = None,
) -> Tensor:
    """Compute the 95th percentile Hausdorff Distance.

    Parameters
    ----------
    prediction : Tensor, shape (B, 1, *spatial)
        Predicted probability map.
    target : Tensor, shape (B, 1, *spatial)
        Ground-truth binary mask.
    threshold : float
        Binarisation threshold.
    voxel_spacing : tuple of float or None
        Physical voxel dimensions for distance computation.

    Returns
    -------
    Tensor
        Per-sample HD95 values, shape (B,).
    """
    from scipy.spatial.distance import directed_hausdorff

    pred_bin = (prediction > threshold).cpu().numpy()
    target_np = target.cpu().numpy()
    B = pred_bin.shape[0]
    results = []

    for b in range(B):
        p = pred_bin[b, 0]
        t = target_np[b, 0]

        if p.sum() == 0 or t.sum() == 0:
            results.append(float("inf") if (p.sum() != t.sum()) else 0.0)
            continue

        surf_p = _extract_surface_points(p)
        surf_t = _extract_surface_points(t)

        if surf_p.shape[0] == 0 or surf_t.shape[0] == 0:
            results.append(0.0)
            continue

        # Apply voxel spacing if provided
        if voxel_spacing is not None:
            spacing = np.array(voxel_spacing, dtype=np.float64)
            surf_p = surf_p * spacing
            surf_t = surf_t * spacing

        # Compute all pairwise distances (surface → surface)
        from scipy.spatial import cKDTree

        tree_t = cKDTree(surf_t)
        tree_p = cKDTree(surf_p)

        dist_p_to_t, _ = tree_t.query(surf_p)
        dist_t_to_p, _ = tree_p.query(surf_t)

        all_dists = np.concatenate([dist_p_to_t, dist_t_to_p])
        hd95 = np.percentile(all_dists, 95)
        results.append(float(hd95))

    return torch.tensor(results)


def average_symmetric_surface_distance(
    prediction: Tensor,
    target: Tensor,
    threshold: float = 0.5,
    voxel_spacing: Optional[tuple[float, ...]] = None,
) -> Tensor:
    """Compute the Average Symmetric Surface Distance (ASSD).

    Parameters
    ----------
    prediction : Tensor, shape (B, 1, *spatial)
    target : Tensor, shape (B, 1, *spatial)
    threshold : float
    voxel_spacing : tuple of float or None

    Returns
    -------
    Tensor
        Per-sample ASSD values, shape (B,).
    """
    from scipy.spatial import cKDTree

    pred_bin = (prediction > threshold).cpu().numpy()
    target_np = target.cpu().numpy()
    B = pred_bin.shape[0]
    results = []

    for b in range(B):
        p = pred_bin[b, 0]
        t = target_np[b, 0]

        if p.sum() == 0 or t.sum() == 0:
            results.append(float("inf") if (p.sum() != t.sum()) else 0.0)
            continue

        surf_p = _extract_surface_points(p)
        surf_t = _extract_surface_points(t)

        if surf_p.shape[0] == 0 or surf_t.shape[0] == 0:
            results.append(0.0)
            continue

        if voxel_spacing is not None:
            spacing = np.array(voxel_spacing, dtype=np.float64)
            surf_p = surf_p * spacing
            surf_t = surf_t * spacing

        tree_t = cKDTree(surf_t)
        tree_p = cKDTree(surf_p)

        dist_p_to_t, _ = tree_t.query(surf_p)
        dist_t_to_p, _ = tree_p.query(surf_t)

        assd = (dist_p_to_t.mean() + dist_t_to_p.mean()) / 2.0
        results.append(float(assd))

    return torch.tensor(results)


def compute_auc(
    scores: Tensor,
    labels: Tensor,
) -> float:
    """Compute Area Under the ROC Curve for severity scoring.

    Parameters
    ----------
    scores : Tensor, shape (N,)
        Predicted severity scores.
    labels : Tensor, shape (N,)
        Ground-truth binary labels (0/1 for benign/malignant)
        or continuous severity values.

    Returns
    -------
    float
        AUC-ROC value.
    """
    from sklearn.metrics import roc_auc_score

    scores_np = scores.cpu().numpy()
    labels_np = labels.cpu().numpy()

    if len(np.unique(labels_np)) < 2:
        return float("nan")

    return float(roc_auc_score(labels_np, scores_np))


def bootstrap_confidence_interval(
    metric_fn,
    prediction: Tensor,
    target: Tensor,
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute bootstrap confidence interval for a metric.

    Parameters
    ----------
    metric_fn : callable
        Metric function taking (prediction, target) → Tensor of per-sample values.
    prediction : Tensor, shape (B, ...)
    target : Tensor, shape (B, ...)
    n_bootstrap : int
        Number of bootstrap resamples.
    confidence : float
        Confidence level (e.g. 0.95 for 95% CI).
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    tuple of float
        (mean, lower_bound, upper_bound).
    """
    rng = np.random.RandomState(seed)
    B = prediction.shape[0]
    scores = metric_fn(prediction, target).cpu().numpy()

    bootstrap_means = []
    for _ in range(n_bootstrap):
        indices = rng.choice(B, size=B, replace=True)
        bootstrap_means.append(scores[indices].mean())

    bootstrap_means = np.array(bootstrap_means)
    alpha = (1.0 - confidence) / 2.0
    lower = float(np.percentile(bootstrap_means, 100 * alpha))
    upper = float(np.percentile(bootstrap_means, 100 * (1 - alpha)))
    mean = float(np.mean(bootstrap_means))

    return mean, lower, upper
