"""Severity Scoring via Operator Spectrum.

Provides a theoretically grounded lesion severity metric derived from the
spectral properties of the learned integral kernel K_θ rather than simple
volume counting.

Mathematical formulation
------------------------
    Severity = Σ_{k=1}^K  |λ_k(θ)| · ⟨v̂_k, 1_{ROI}⟩

where:
  - λ_k are eigenvalues of the integral kernel K_θ
  - v̂_k are spectral coefficients of the hidden state
  - 1_{ROI} is the indicator function of the region of interest

This metric correlates with lesion density and heterogeneity, providing
richer clinical information than volumetric measurements alone.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor


class OperatorSpectrumSeverityScorer(nn.Module):
    """Severity scoring using the spectral decomposition of the operator.

    Analyses the eigenvalue spectrum of the learned kernel operator to
    produce a severity score that captures both lesion extent and internal
    heterogeneity.

    Parameters
    ----------
    num_eigenfunctions : int
        Number of spectral modes K.
    d_v : int
        Feature dimension.
    learnable_weights : bool
        If True, learn per-mode importance weights for severity aggregation.
    temperature : float
        Temperature for softmax weighting of modes.
    """

    def __init__(
        self,
        num_eigenfunctions: int = 256,
        d_v: int = 64,
        learnable_weights: bool = True,
        temperature: float = 1.0,
    ) -> None:
        super().__init__()
        self.K = num_eigenfunctions
        self.d_v = d_v

        # Optional learnable importance weights per mode
        if learnable_weights:
            self.mode_weights = nn.Parameter(
                torch.ones(num_eigenfunctions) / num_eigenfunctions
            )
        else:
            self.register_buffer(
                "mode_weights",
                torch.ones(num_eigenfunctions) / num_eigenfunctions,
            )

        # Temperature for mode weighting
        self.temperature = nn.Parameter(torch.tensor(temperature))

        # Small MLP for refined severity estimation
        self.severity_head = nn.Sequential(
            nn.Linear(num_eigenfunctions, num_eigenfunctions // 2),
            nn.GELU(),
            nn.Linear(num_eigenfunctions // 2, 1),
            nn.Sigmoid(),
        )

    def compute_eigenvalue_magnitudes(
        self, spectral_weights: Tensor
    ) -> Tensor:
        """Extract eigenvalue magnitudes from spectral weight matrices.

        Parameters
        ----------
        spectral_weights : Tensor, shape (num_layers, K, K)
            Learnable spectral weight matrices from the operator flow.

        Returns
        -------
        Tensor
            Eigenvalue magnitudes, shape (K,).
        """
        # Aggregate across layers: product of spectral weights
        # For a single layer, use SVD to extract singular values
        combined = spectral_weights[0]
        for i in range(1, spectral_weights.shape[0]):
            combined = combined @ spectral_weights[i]

        # Singular values serve as eigenvalue magnitudes
        _, singular_values, _ = torch.svd(combined)
        return singular_values

    def compute_roi_overlap(
        self,
        spectral_coefficients: Tensor,
        roi_mask: Tensor,
        eigenfunctions: Tensor,
    ) -> Tensor:
        """Compute ⟨v̂_k, 1_{ROI}⟩ — overlap of each mode with the ROI.

        Parameters
        ----------
        spectral_coefficients : Tensor, shape (B, K, d_v)
            Spectral coefficients of the hidden state.
        roi_mask : Tensor, shape (B, 1, *spatial) or (B, N)
            Binary mask indicating region of interest.
        eigenfunctions : Tensor, shape (N, K)
            Laplace-Beltrami eigenfunctions.

        Returns
        -------
        Tensor
            ROI overlap per mode, shape (B, K).
        """
        B = spectral_coefficients.shape[0]

        # Flatten ROI mask if needed
        if roi_mask.ndim > 2:
            roi_flat = roi_mask.reshape(B, -1).float()  # (B, N)
        else:
            roi_flat = roi_mask.float()

        # Project ROI indicator onto eigenbasis: ⟨1_ROI, e_k⟩
        roi_spectral = torch.einsum(
            "bn,nk->bk", roi_flat, eigenfunctions
        )  # (B, K)

        # Weight by spectral coefficient magnitudes (average over d_v)
        coeff_magnitude = spectral_coefficients.abs().mean(dim=-1)  # (B, K)

        return coeff_magnitude * roi_spectral.abs()

    def forward(
        self,
        spectral_weights: Tensor,
        spectral_coefficients: Tensor,
        roi_mask: Tensor,
        eigenfunctions: Tensor,
        return_per_mode: bool = False,
    ) -> dict[str, Tensor]:
        """Compute severity score from the operator spectrum.

        Parameters
        ----------
        spectral_weights : Tensor, shape (num_layers, K, K)
            Learnable spectral weights from operator flow layers.
        spectral_coefficients : Tensor, shape (B, K, d_v)
            Final spectral coefficients after ODE integration.
        roi_mask : Tensor, shape (B, 1, *spatial)
            Predicted or ground-truth segmentation mask as ROI.
        eigenfunctions : Tensor, shape (N, K)
            Laplace-Beltrami eigenfunctions.
        return_per_mode : bool
            If True, include per-mode contributions.

        Returns
        -------
        dict
            - 'severity': Overall severity score, shape (B,).
            - 'per_mode': Per-mode contributions (B, K), if requested.
            - 'eigenvalue_magnitudes': Eigenvalue magnitudes (K,).
        """
        # Step 1: Extract eigenvalue magnitudes |λ_k|
        eigen_mags = self.compute_eigenvalue_magnitudes(
            spectral_weights
        )  # (K,)

        # Step 2: Compute ROI overlap ⟨v̂_k, 1_ROI⟩
        roi_overlap = self.compute_roi_overlap(
            spectral_coefficients, roi_mask, eigenfunctions
        )  # (B, K)

        # Step 3: Per-mode contributions: |λ_k| · ⟨v̂_k, 1_ROI⟩
        per_mode = eigen_mags.unsqueeze(0) * roi_overlap  # (B, K)

        # Step 4: Weighted aggregation with learned mode weights
        weights = torch.softmax(
            self.mode_weights / self.temperature, dim=0
        )  # (K,)
        weighted = per_mode * weights.unsqueeze(0)  # (B, K)

        # Step 5: Severity score via MLP
        severity = self.severity_head(weighted).squeeze(-1)  # (B,)

        output: dict[str, Tensor] = {
            "severity": severity,
            "eigenvalue_magnitudes": eigen_mags,
        }

        if return_per_mode:
            output["per_mode"] = per_mode

        return output
