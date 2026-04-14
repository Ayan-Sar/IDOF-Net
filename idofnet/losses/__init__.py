"""Loss functions for IDOF-Net.

Provides the composite loss L_total = L_Dice + α · L_Spectral used for
training, combining volumetric segmentation accuracy with Sobolev-norm
spectral regularization for boundary smoothness.
"""

from idofnet.losses.dice_loss import DiceLoss
from idofnet.losses.spectral_regularization import SpectralRegularization
from idofnet.losses.composite_loss import CompositeLoss

__all__ = [
    "DiceLoss",
    "SpectralRegularization",
    "CompositeLoss",
]
