"""Message Passing Network — lesion contrast feature encoding.

Implements the message passing component φ_θ of the kernel integral operator.
This network encodes the difference between local and remote features,
enabling the detection of lesions relative to healthy tissue contrast.

Mathematical formulation
------------------------
    φ_θ(v(x') - v(x))

where φ_θ is a learnable MLP acting on feature differences.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor


class MessagePassingNetwork(nn.Module):
    """MLP-based message passing on feature differences.

    Given features v at positions x and x', computes messages:
        m(x, x') = φ_θ(v(x') - v(x))

    This captures the contrast between local and remote tissue,
    which is the fundamental signal for lesion detection.

    Parameters
    ----------
    d_v : int
        Feature dimension.
    hidden_dim : int
        Hidden layer dimension in the MLP.
    num_layers : int
        Number of hidden layers (minimum 1).
    dropout : float
        Dropout rate between layers.
    activation : str
        Activation function name ('gelu', 'relu', 'silu').
    residual : bool
        If True, add a residual connection from input to output.
    """

    def __init__(
        self,
        d_v: int = 64,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.1,
        activation: str = "gelu",
        residual: bool = True,
    ) -> None:
        super().__init__()
        self.d_v = d_v
        self.residual = residual

        # Activation selection
        act_map = {
            "gelu": nn.GELU,
            "relu": nn.ReLU,
            "silu": nn.SiLU,
        }
        act_cls = act_map.get(activation, nn.GELU)

        # Build MLP layers
        layers: list[nn.Module] = []
        in_dim = d_v
        for i in range(num_layers):
            out_dim = hidden_dim if i < num_layers - 1 else d_v
            layers.extend(
                [
                    nn.Linear(in_dim, out_dim),
                    nn.LayerNorm(out_dim),
                    act_cls(),
                    nn.Dropout(dropout),
                ]
            )
            in_dim = out_dim

        # Final projection (no activation/dropout after last layer)
        self.mlp = nn.Sequential(*layers[:-2])  # remove last act+dropout
        self.output_proj = nn.Linear(in_dim, d_v)
        self.output_norm = nn.LayerNorm(d_v)

    def forward(
        self,
        features: Tensor,
        neighbour_features: Optional[Tensor] = None,
    ) -> Tensor:
        """Compute messages from feature differences.

        Parameters
        ----------
        features : Tensor, shape (B, N, d_v)
            Features at each spatial position.
        neighbour_features : Tensor or None, shape (B, N, K, d_v)
            Features of K neighbours for each position.  If ``None``,
            computes all-pairs messages (expensive, shape (B, N, N, d_v)).

        Returns
        -------
        Tensor
            Messages.
            - If neighbour_features given: shape (B, N, K, d_v)
            - Otherwise: shape (B, N, N, d_v)
        """
        B, N, D = features.shape

        if neighbour_features is not None:
            # neighbour_features: (B, N, K, D)
            K = neighbour_features.shape[2]
            local = features.unsqueeze(2).expand(-1, -1, K, -1)
            diff = neighbour_features - local  # (B, N, K, D)
        else:
            # All-pairs: diff[i,j] = features[j] - features[i]
            local = features.unsqueeze(2).expand(-1, -1, N, -1)
            remote = features.unsqueeze(1).expand(-1, N, -1, -1)
            diff = remote - local  # (B, N, N, D)

        # Apply MLP to feature differences
        out = self.mlp(diff)
        out = self.output_proj(out)
        out = self.output_norm(out)

        # Residual connection
        if self.residual:
            out = out + diff

        return out
