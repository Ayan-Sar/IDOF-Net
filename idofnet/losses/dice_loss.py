"""Dice Loss for Volumetric Segmentation.

Implements the soft Dice loss with smoothing for stable training
on binary and multi-class volumetric segmentation tasks.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor


class DiceLoss(nn.Module):
    """Soft Dice loss for volumetric segmentation.

    Computes:
        L_Dice = 1 − (2 · |P ∩ G| + ε) / (|P| + |G| + ε)

    Parameters
    ----------
    smooth : float
        Smoothing constant to prevent division by zero and stabilise
        gradients when overlap is small.
    sigmoid : bool
        If True, apply sigmoid activation to inputs before computing loss.
    reduction : str
        Reduction mode: 'mean', 'sum', or 'none'.
    """

    def __init__(
        self,
        smooth: float = 1.0,
        sigmoid: bool = True,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.smooth = smooth
        self.sigmoid = sigmoid
        self.reduction = reduction

    def forward(self, prediction: Tensor, target: Tensor) -> Tensor:
        """Compute the Dice loss.

        Parameters
        ----------
        prediction : Tensor, shape (B, C, *spatial)
            Predicted logits or probabilities.
        target : Tensor, shape (B, C, *spatial)
            Ground-truth binary masks.

        Returns
        -------
        Tensor
            Dice loss value.
        """
        if self.sigmoid:
            prediction = torch.sigmoid(prediction)

        # Flatten spatial dimensions
        pred_flat = prediction.reshape(prediction.shape[0], prediction.shape[1], -1)
        tgt_flat = target.float().reshape(target.shape[0], target.shape[1], -1)

        # Compute intersection and cardinalities
        intersection = (pred_flat * tgt_flat).sum(dim=-1)
        pred_sum = pred_flat.sum(dim=-1)
        tgt_sum = tgt_flat.sum(dim=-1)

        # Dice coefficient per (batch, channel)
        dice = (2.0 * intersection + self.smooth) / (
            pred_sum + tgt_sum + self.smooth
        )

        # Loss = 1 - Dice
        loss = 1.0 - dice

        # Average over channels
        loss = loss.mean(dim=1)

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss
