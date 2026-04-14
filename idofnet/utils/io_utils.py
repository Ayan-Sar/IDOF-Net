"""I/O Utilities for IDOF-Net.

Provides helper functions for:
  - NIfTI file loading and saving (via nibabel)
  - DICOM series loading (via pydicom)
  - Model checkpoint management
  - YAML configuration loading with defaults merging
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor


# ============================================================
# NIfTI I/O
# ============================================================

def load_nifti(
    filepath: Union[str, Path],
    dtype: np.dtype = np.float32,
    return_affine: bool = False,
) -> Union[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    """Load a NIfTI file and return the image data.

    Parameters
    ----------
    filepath : str or Path
        Path to the .nii or .nii.gz file.
    dtype : np.dtype
        Data type for the returned array.
    return_affine : bool
        If True, also return the affine transformation matrix.

    Returns
    -------
    data : np.ndarray
        Image data array.
    affine : np.ndarray (optional)
        4×4 affine matrix if ``return_affine=True``.
    """
    import nibabel as nib

    img = nib.load(str(filepath))
    data = img.get_fdata().astype(dtype)
    if return_affine:
        return data, img.affine
    return data


def save_nifti(
    data: np.ndarray,
    filepath: Union[str, Path],
    affine: Optional[np.ndarray] = None,
) -> None:
    """Save an array as a NIfTI file.

    Parameters
    ----------
    data : np.ndarray
        Image data to save.
    filepath : str or Path
        Output file path.
    affine : np.ndarray or None
        Affine matrix; defaults to identity.
    """
    import nibabel as nib

    if affine is None:
        affine = np.eye(4)
    img = nib.Nifti1Image(data, affine)
    os.makedirs(os.path.dirname(str(filepath)) or ".", exist_ok=True)
    nib.save(img, str(filepath))


# ============================================================
# DICOM I/O
# ============================================================

def load_dicom_series(
    directory: Union[str, Path],
    dtype: np.dtype = np.float32,
) -> np.ndarray:
    """Load a DICOM series from a directory.

    Parameters
    ----------
    directory : str or Path
        Directory containing DICOM files.
    dtype : np.dtype
        Output data type.

    Returns
    -------
    np.ndarray
        Volume array of shape (D, H, W).
    """
    import pydicom

    directory = Path(directory)
    dicom_files = sorted(directory.glob("*.dcm"))
    if not dicom_files:
        dicom_files = sorted(
            [f for f in directory.iterdir() if f.is_file()]
        )

    slices = []
    for f in dicom_files:
        try:
            ds = pydicom.dcmread(str(f))
            slices.append(ds)
        except Exception:
            continue

    # Sort by slice position
    slices.sort(key=lambda s: float(getattr(s, "ImagePositionPatient", [0, 0, 0])[2]))

    volume = np.stack(
        [s.pixel_array.astype(dtype) for s in slices], axis=0
    )
    return volume


# ============================================================
# Checkpoint Management
# ============================================================

def save_checkpoint(
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    epoch: int,
    filepath: Union[str, Path],
    metrics: Optional[dict[str, float]] = None,
    config: Optional[dict] = None,
    **kwargs: Any,
) -> None:
    """Save a training checkpoint.

    Parameters
    ----------
    model : nn.Module
        Model to save.
    optimizer : Optimizer or None
        Optimizer state to save.
    epoch : int
        Current epoch number.
    filepath : str or Path
        Output file path.
    metrics : dict or None
        Evaluation metrics to store.
    config : dict or None
        Configuration dictionary to store.
    **kwargs
        Additional items to include in the checkpoint.
    """
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "metrics": metrics or {},
        "config": config or {},
    }
    if optimizer is not None:
        checkpoint["optimizer_state_dict"] = optimizer.state_dict()
    checkpoint.update(kwargs)

    os.makedirs(os.path.dirname(str(filepath)) or ".", exist_ok=True)
    torch.save(checkpoint, str(filepath))


def load_checkpoint(
    filepath: Union[str, Path],
    model: Optional[nn.Module] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: Union[str, torch.device] = "cpu",
) -> dict[str, Any]:
    """Load a training checkpoint.

    Parameters
    ----------
    filepath : str or Path
        Path to the checkpoint file.
    model : nn.Module or None
        Model to load state into (if provided).
    optimizer : Optimizer or None
        Optimizer to load state into (if provided).
    device : str or torch.device
        Device to load tensors to.

    Returns
    -------
    dict
        Checkpoint dictionary with all stored data.
    """
    checkpoint = torch.load(str(filepath), map_location=device, weights_only=False)

    if model is not None and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    return checkpoint


# ============================================================
# Configuration
# ============================================================

def load_config(
    config_path: Union[str, Path],
    default_path: Optional[Union[str, Path]] = None,
) -> dict[str, Any]:
    """Load a YAML configuration file with optional defaults merging.

    Parameters
    ----------
    config_path : str or Path
        Path to the configuration YAML file.
    default_path : str or Path or None
        Path to a default configuration file. Values in ``config_path``
        override those in ``default_path``.

    Returns
    -------
    dict
        Merged configuration dictionary.
    """
    import yaml

    def _deep_merge(base: dict, override: dict) -> dict:
        """Recursively merge override into base."""
        merged = base.copy()
        for key, value in override.items():
            if (
                key in merged
                and isinstance(merged[key], dict)
                and isinstance(value, dict)
            ):
                merged[key] = _deep_merge(merged[key], value)
            else:
                merged[key] = value
        return merged

    # Load default config
    if default_path is not None:
        with open(str(default_path), "r") as f:
            defaults = yaml.safe_load(f) or {}
    else:
        defaults = {}

    # Load user config
    with open(str(config_path), "r") as f:
        config = yaml.safe_load(f) or {}

    return _deep_merge(defaults, config)
