"""Composite Loss — L_total = L_Dice + α · L_Spectral.

Combines the Dice loss for segmentation accuracy with the Sobolev-norm
spectral regularization for smooth boundaries, as specified in Section 5.2
of the paper.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor

from idofnet.losses.dice_loss import DiceLoss
from idofnet.losses.spectral_regularization import SpectralRegularization


class CompositeLoss(nn.Module):
    """Composite training loss for IDOF-Net.

    L_total = L_Dice + α · ‖∇_x G_θ‖²_{L²}

    Parameters
    ----------
    alpha : float
        Weight for the spectral regularization term.
    dice_smooth : float
        Smoothing constant for the Dice loss.
    spectral_mode : str
        Mode for spectral regularization ('spatial' or 'spectral').
    sigmoid : bool
        If True, apply sigmoid in the Dice loss.
    """

    def __init__(
        self,
        alpha: float = 0.1,
        dice_smooth: float = 1.0,
        spectral_mode: str = "spatial",
        sigmoid: bool = True,
    ) -> None:
        super().__init__()
        self.alpha = alpha

        self.dice_loss = DiceLoss(
            smooth=dice_smooth, sigmoid=sigmoid
        )
        self.spectral_reg = SpectralRegularization(mode=spectral_mode)

    def forward(
        self,
        prediction: Tensor,
        target: Tensor,
        spectral_coefficients: Optional[Tensor] = None,
        eigenvalues: Optional[Tensor] = None,
    ) -> dict[str, Tensor]:
        """Compute the composite loss.

        Parameters
        ----------
        prediction : Tensor, shape (B, C, *spatial)
            Predicted logits.
        target : Tensor, shape (B, C, *spatial)
            Ground-truth masks.
        spectral_coefficients : Tensor or None
            For spectral-mode regularization.
        eigenvalues : Tensor or None
            For spectral-mode regularization.

        Returns
        -------
        dict
            - 'total': Total composite loss.
            - 'dice': Dice loss component.
            - 'spectral_reg': Spectral regularization component.
        """
        l_dice = self.dice_loss(prediction, target)

        l_spec = self.spectral_reg(
            prediction=torch.sigmoid(prediction) if self.dice_loss.sigmoid else prediction,
            spectral_coefficients=spectral_coefficients,
            eigenvalues=eigenvalues,
        )

        l_total = l_dice + self.alpha * l_spec

        return {
            "total": l_total,
            "dice": l_dice,
            "spectral_reg": l_spec,
        }
