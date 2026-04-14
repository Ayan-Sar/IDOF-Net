"""Spectral Regularization — Sobolev norm penalty for smooth boundaries.

Implements the regularization term from Equation (5) of the paper:
    L_Spec = ‖∇_x G_θ‖²_{L²}

This is the squared L² norm of the spatial gradient of the output function,
derived from the Sobolev norm.  It enforces smooth segmentation boundaries
and can be computed efficiently in either the spatial or spectral domain.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor


class SpectralRegularization(nn.Module):
    """Sobolev-norm spectral regularization for smooth boundaries.

    Computes ‖∇_x G_θ‖²_{L²} as the sum of squared finite-difference
    gradients of the output map along each spatial dimension.

    Parameters
    ----------
    mode : str
        Computation mode:
        - 'spatial': finite-difference gradient magnitude in spatial domain
        - 'spectral': use eigenvalues to weight spectral coefficients
    """

    def __init__(self, mode: str = "spatial") -> None:
        super().__init__()
        self.mode = mode

    def _spatial_gradient_penalty(self, prediction: Tensor) -> Tensor:
        """Compute gradient penalty via finite differences.

        Parameters
        ----------
        prediction : Tensor, shape (B, C, *spatial)

        Returns
        -------
        Tensor
            Scalar regularization value.
        """
        ndim = prediction.ndim - 2
        grad_sq = torch.tensor(0.0, device=prediction.device)

        for d in range(ndim):
            slices_fwd = [slice(None)] * prediction.ndim
            slices_bwd = [slice(None)] * prediction.ndim
            slices_fwd[d + 2] = slice(1, None)
            slices_bwd[d + 2] = slice(None, -1)

            diff = prediction[slices_fwd] - prediction[slices_bwd]
            grad_sq = grad_sq + diff.pow(2).mean()

        return grad_sq

    def _spectral_gradient_penalty(
        self,
        spectral_coefficients: Tensor,
        eigenvalues: Tensor,
    ) -> Tensor:
        """Compute regularization in spectral domain.

        Uses Parseval's theorem: ‖∇v‖² = Σ_k |λ_k| · |v̂_k|²

        Parameters
        ----------
        spectral_coefficients : Tensor, shape (B, K, d_v)
        eigenvalues : Tensor, shape (K,)

        Returns
        -------
        Tensor
        """
        coeff_sq = spectral_coefficients.pow(2).sum(dim=-1)  # (B, K)
        weighted = coeff_sq * eigenvalues.abs().unsqueeze(0)  # (B, K)
        return weighted.mean()

    def forward(
        self,
        prediction: Optional[Tensor] = None,
        spectral_coefficients: Optional[Tensor] = None,
        eigenvalues: Optional[Tensor] = None,
    ) -> Tensor:
        """Compute the spectral / spatial regularization penalty.

        Parameters
        ----------
        prediction : Tensor or None
            Output segmentation map (for spatial mode).
        spectral_coefficients : Tensor or None
            Spectral coefficients (for spectral mode).
        eigenvalues : Tensor or None
            Eigenvalues (for spectral mode).

        Returns
        -------
        Tensor
            Regularization value (scalar).
        """
        if self.mode == "spectral" and spectral_coefficients is not None:
            assert eigenvalues is not None, (
                "Eigenvalues required for spectral regularization."
            )
            return self._spectral_gradient_penalty(
                spectral_coefficients, eigenvalues
            )
        else:
            assert prediction is not None, (
                "Prediction required for spatial regularization."
            )
            return self._spatial_gradient_penalty(prediction)
