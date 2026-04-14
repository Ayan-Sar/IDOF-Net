"""Visualization Utilities for IDOF-Net.

Publication-quality visualization for:
  - Multi-planar slice overlays (axial, sagittal, coronal)
  - Operator flow trajectory animation
  - Eigenvalue spectrum plots
  - Severity score heatmaps
  - Spectral coefficient evolution
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Union

import numpy as np
import torch
from torch import Tensor


def plot_slice_overlay(
    volume: np.ndarray,
    mask_pred: np.ndarray,
    mask_gt: Optional[np.ndarray] = None,
    slice_idx: Optional[int] = None,
    axis: int = 0,
    alpha: float = 0.4,
    save_path: Optional[Union[str, Path]] = None,
    title: Optional[str] = None,
    figsize: tuple[int, int] = (12, 4),
) -> None:
    """Plot volume slice with segmentation mask overlay.

    Parameters
    ----------
    volume : np.ndarray, shape (*spatial)
        Image volume.
    mask_pred : np.ndarray, shape (*spatial)
        Predicted segmentation mask.
    mask_gt : np.ndarray or None
        Ground-truth mask for comparison.
    slice_idx : int or None
        Slice index to display (defaults to middle).
    axis : int
        Axis for slicing (0=axial, 1=coronal, 2=sagittal).
    alpha : float
        Overlay transparency.
    save_path : str/Path or None
        If provided, save figure to this path.
    title : str or None
        Plot title.
    figsize : tuple
        Figure size.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    if slice_idx is None:
        slice_idx = volume.shape[axis] // 2

    slicer = [slice(None)] * volume.ndim
    slicer[axis] = slice_idx

    vol_slice = volume[tuple(slicer)]
    pred_slice = mask_pred[tuple(slicer)]

    ncols = 3 if mask_gt is not None else 2
    fig, axes = plt.subplots(1, ncols, figsize=figsize)

    # Image
    axes[0].imshow(vol_slice, cmap="gray")
    axes[0].set_title("Input")
    axes[0].axis("off")

    # Prediction overlay
    axes[1].imshow(vol_slice, cmap="gray")
    axes[1].imshow(
        np.ma.masked_where(pred_slice < 0.5, pred_slice),
        cmap="Reds",
        alpha=alpha,
    )
    axes[1].set_title("Prediction")
    axes[1].axis("off")

    # Ground truth overlay (if available)
    if mask_gt is not None:
        gt_slice = mask_gt[tuple(slicer)]
        axes[2].imshow(vol_slice, cmap="gray")
        axes[2].imshow(
            np.ma.masked_where(gt_slice < 0.5, gt_slice),
            cmap="Greens",
            alpha=alpha,
        )
        axes[2].set_title("Ground Truth")
        axes[2].axis("off")

    if title:
        fig.suptitle(title, fontsize=14)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(str(save_path)) or ".", exist_ok=True)
        plt.savefig(str(save_path), dpi=150, bbox_inches="tight")
    plt.close()


def plot_eigenvalue_spectrum(
    eigenvalues: np.ndarray,
    save_path: Optional[Union[str, Path]] = None,
    title: str = "Operator Eigenvalue Spectrum",
    figsize: tuple[int, int] = (10, 5),
) -> None:
    """Plot the eigenvalue spectrum of the learned operator.

    Parameters
    ----------
    eigenvalues : np.ndarray, shape (K,) or (num_layers, K)
        Eigenvalue magnitudes.
    save_path : str/Path or None
    title : str
    figsize : tuple
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 1, figsize=figsize)

    if eigenvalues.ndim == 1:
        ax.bar(range(len(eigenvalues)), np.abs(eigenvalues), color="#2196F3", alpha=0.8)
    else:
        for i, layer_ev in enumerate(eigenvalues):
            ax.plot(
                np.abs(layer_ev),
                label=f"Layer {i+1}",
                alpha=0.8,
                linewidth=1.5,
            )
        ax.legend()

    ax.set_xlabel("Mode Index k")
    ax.set_ylabel("|λ_k|")
    ax.set_title(title)
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(str(save_path)) or ".", exist_ok=True)
        plt.savefig(str(save_path), dpi=150, bbox_inches="tight")
    plt.close()


def plot_operator_flow_trajectory(
    trajectory: np.ndarray,
    mode_indices: Optional[list[int]] = None,
    save_path: Optional[Union[str, Path]] = None,
    title: str = "Operator Flow Trajectory",
    figsize: tuple[int, int] = (10, 6),
) -> None:
    """Plot the evolution of spectral coefficients over pseudo-time.

    Parameters
    ----------
    trajectory : np.ndarray, shape (T, K, d_v) or (T, K)
        Spectral coefficient evolution over time.
    mode_indices : list of int or None
        Which modes to plot (defaults to first 10).
    save_path : str/Path or None
    title : str
    figsize : tuple
    """
    import matplotlib.pyplot as plt

    if trajectory.ndim == 3:
        # Average over feature dimension
        trajectory = np.mean(np.abs(trajectory), axis=-1)  # (T, K)

    T, K = trajectory.shape

    if mode_indices is None:
        mode_indices = list(range(min(10, K)))

    fig, ax = plt.subplots(1, 1, figsize=figsize)
    time = np.linspace(0, 1, T)

    for k in mode_indices:
        ax.plot(time, trajectory[:, k], label=f"Mode {k}", linewidth=1.5)

    ax.set_xlabel("Pseudo-time t")
    ax.set_ylabel("Spectral Coefficient Magnitude")
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(str(save_path)) or ".", exist_ok=True)
        plt.savefig(str(save_path), dpi=150, bbox_inches="tight")
    plt.close()


def plot_severity_heatmap(
    per_mode_contributions: np.ndarray,
    sample_labels: Optional[list[str]] = None,
    save_path: Optional[Union[str, Path]] = None,
    title: str = "Per-Mode Severity Contributions",
    figsize: tuple[int, int] = (12, 6),
) -> None:
    """Plot a heatmap of per-mode severity contributions across samples.

    Parameters
    ----------
    per_mode_contributions : np.ndarray, shape (B, K)
    sample_labels : list of str or None
    save_path : str/Path or None
    title : str
    figsize : tuple
    """
    import matplotlib.pyplot as plt
    import seaborn as sns

    fig, ax = plt.subplots(1, 1, figsize=figsize)

    sns.heatmap(
        per_mode_contributions,
        ax=ax,
        cmap="viridis",
        xticklabels=10,
        yticklabels=sample_labels if sample_labels else True,
    )
    ax.set_xlabel("Spectral Mode k")
    ax.set_ylabel("Sample")
    ax.set_title(title)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(str(save_path)) or ".", exist_ok=True)
        plt.savefig(str(save_path), dpi=150, bbox_inches="tight")
    plt.close()


def plot_adaptation_curve(
    energy_trajectory: list[float],
    save_path: Optional[Union[str, Path]] = None,
    title: str = "Measure Transport Adaptation",
    figsize: tuple[int, int] = (8, 5),
) -> None:
    """Plot the energy decay during measure transport adaptation.

    Parameters
    ----------
    energy_trajectory : list of float
        Energy values at each adaptation step.
    save_path : str/Path or None
    title : str
    figsize : tuple
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 1, figsize=figsize)

    ax.plot(
        range(1, len(energy_trajectory) + 1),
        energy_trajectory,
        "o-",
        color="#E91E63",
        linewidth=2,
        markersize=4,
    )
    ax.set_xlabel("Adaptation Step")
    ax.set_ylabel("Energy E_S(θ)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(str(save_path)) or ".", exist_ok=True)
        plt.savefig(str(save_path), dpi=150, bbox_inches="tight")
    plt.close()
