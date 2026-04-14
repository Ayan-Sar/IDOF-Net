"""Geometric Lifting Layer — RBF-based encoder for continuous function spaces.

This module implements Layer 1 of the IDOF-Net architecture.  It lifts a
discrete voxel grid into a continuous representation in L²(D; ℝ^{d_v}) via
Gaussian Radial Basis Function (RBF) interpolation followed by a pointwise
linear projection.

Mathematical formulation
------------------------
Given an input image a(x) sampled at grid points {x_i}_{i=1}^N, the lifted
function is:

    v_0(x) = P( Σ_{i=1}^N  a(x_i) · φ(‖x - x_i‖) )

where φ is a Gaussian RBF kernel and P: ℝ^{d_a} → ℝ^{d_v} is a learnable
pointwise linear projection.

Key property
------------
Resolution invariance: the summation over source grid points is independent
of the query resolution, allowing native multi-resolution inference.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class GaussianRBFKernel(nn.Module):
    """Gaussian Radial Basis Function kernel with learnable bandwidth.

    Computes φ(r) = exp(-r² / (2σ²)) where σ is a learnable parameter.

    Parameters
    ----------
    bandwidth : float
        Initial bandwidth σ for the Gaussian RBF.
    learnable : bool
        If True, σ is treated as a learnable parameter.
    """

    def __init__(self, bandwidth: float = 0.1, learnable: bool = True) -> None:
        super().__init__()
        log_bandwidth = math.log(bandwidth)
        if learnable:
            self.log_bandwidth = nn.Parameter(torch.tensor(log_bandwidth))
        else:
            self.register_buffer("log_bandwidth", torch.tensor(log_bandwidth))

    @property
    def bandwidth(self) -> Tensor:
        """Current bandwidth σ."""
        return self.log_bandwidth.exp()

    def forward(self, sq_distances: Tensor) -> Tensor:
        """Evaluate the RBF kernel on squared distances.

        Parameters
        ----------
        sq_distances : Tensor
            Pairwise squared Euclidean distances, shape ``(...)``.

        Returns
        -------
        Tensor
            Kernel values φ(r), same shape as input.
        """
        return torch.exp(-sq_distances / (2.0 * self.bandwidth ** 2))


class GeometricLiftingLayer(nn.Module):
    """Lift discrete voxel data into a continuous function space via RBFs.

    This layer implements the encoder from Equation (1) of the paper:
        v_0(x) = P( Σ_i a(x_i) φ(‖x - x_i‖) )

    Parameters
    ----------
    d_a : int
        Number of input channels (e.g. 4 for multi-modal MRI).
    d_v : int
        Dimension of the lifted function space.
    rbf_bandwidth : float
        Initial bandwidth for the Gaussian RBF kernel.
    learnable_bandwidth : bool
        Whether the RBF bandwidth is trainable.
    num_rbf_centers : int or None
        If provided, subsample source grid to this many RBF centres for
        efficiency.  ``None`` uses all grid points as centres.
    """

    def __init__(
        self,
        d_a: int = 4,
        d_v: int = 64,
        rbf_bandwidth: float = 0.1,
        learnable_bandwidth: bool = True,
        num_rbf_centers: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.d_a = d_a
        self.d_v = d_v
        self.num_rbf_centers = num_rbf_centers

        # Gaussian RBF kernel
        self.rbf = GaussianRBFKernel(
            bandwidth=rbf_bandwidth, learnable=learnable_bandwidth
        )

        # Pointwise projection P: ℝ^{d_a} → ℝ^{d_v}
        self.projection = nn.Linear(d_a, d_v)

        # Layer normalisation for stability after lifting
        self.norm = nn.LayerNorm(d_v)

    def _build_grid(self, spatial_shape: tuple[int, ...], device: torch.device) -> Tensor:
        """Build normalised coordinate grid in [0, 1]^d.

        Parameters
        ----------
        spatial_shape : tuple of int
            Spatial dimensions (D, H, W) or (H, W).
        device : torch.device
            Target device.

        Returns
        -------
        Tensor
            Coordinate grid of shape (N, d) where N = prod(spatial_shape).
        """
        ndim = len(spatial_shape)
        axes = [
            torch.linspace(0, 1, s, device=device) for s in spatial_shape
        ]
        grids = torch.meshgrid(*axes, indexing="ij")
        coords = torch.stack(grids, dim=-1)  # (*spatial_shape, d)
        return coords.reshape(-1, ndim)

    def _subsample_centers(
        self, coords: Tensor, values: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Optionally subsample RBF centres for efficiency.

        Parameters
        ----------
        coords : Tensor, shape (N, d)
        values : Tensor, shape (N, d_a)

        Returns
        -------
        tuple of Tensor
            Subsampled (coords_sub, values_sub).
        """
        if self.num_rbf_centers is None or coords.shape[0] <= self.num_rbf_centers:
            return coords, values
        indices = torch.randperm(coords.shape[0], device=coords.device)[
            : self.num_rbf_centers
        ]
        return coords[indices], values[indices]

    def forward(
        self,
        x: Tensor,
        query_coords: Optional[Tensor] = None,
    ) -> tuple[Tensor, Tensor]:
        """Lift a discrete volume to a continuous function representation.

        Parameters
        ----------
        x : Tensor
            Input volume of shape ``(B, C, *spatial)`` where C = d_a and
            spatial is (D, H, W) for 3-D or (H, W) for 2-D.
        query_coords : Tensor or None
            Optional query coordinates of shape ``(M, d)`` in [0, 1]^d.
            If ``None``, queries are placed at the same grid as the input.

        Returns
        -------
        v0 : Tensor
            Lifted function values at query points, shape ``(B, M, d_v)``.
        query_coords : Tensor
            The query coordinate grid used, shape ``(M, d)``.
        """
        batch_size = x.shape[0]
        spatial_shape = x.shape[2:]
        device = x.device

        # Build source coordinate grid
        source_coords = self._build_grid(spatial_shape, device)  # (N, d)
        n_source = source_coords.shape[0]

        # Flatten spatial dims of input: (B, C, *spatial) → (B, N, C)
        source_values = x.reshape(batch_size, self.d_a, n_source).permute(0, 2, 1)

        # Subsample centres if needed
        center_coords, center_values = self._subsample_centers(
            source_coords, source_values[0]
        )
        # For batched operation we gather per-batch values at centre indices
        if self.num_rbf_centers is not None and n_source > self.num_rbf_centers:
            indices = (center_coords[:, 0] * 0).long()  # recompute indices
            indices = torch.cdist(
                center_coords.unsqueeze(0), source_coords.unsqueeze(0)
            ).squeeze(0).argmin(dim=1)
            center_values = source_values[:, indices, :]  # (B, M_c, d_a)
        else:
            center_values = source_values  # (B, N, d_a)

        # Default queries = source grid
        if query_coords is None:
            query_coords = source_coords  # (M, d)

        n_query = query_coords.shape[0]
        n_centers = center_coords.shape[0]

        # Compute pairwise squared distances: (M, N_c)
        sq_dist = torch.cdist(
            query_coords.unsqueeze(0), center_coords.unsqueeze(0), p=2
        ).squeeze(0).pow(2)

        # RBF weights: (M, N_c)
        rbf_weights = self.rbf(sq_dist)

        # Normalise weights so they sum to 1 per query point (partition of unity)
        rbf_weights = rbf_weights / (rbf_weights.sum(dim=-1, keepdim=True) + 1e-8)

        # Interpolate: v_raw(x) = Σ_i a(x_i) φ(‖x − x_i‖)
        # rbf_weights: (M, N_c), center_values: (B, N_c, d_a)
        # result: (B, M, d_a)
        v_raw = torch.einsum("mn,bnc->bmc", rbf_weights, center_values)

        # Pointwise projection P and normalisation
        v0 = self.projection(v_raw)  # (B, M, d_v)
        v0 = self.norm(v0)

        return v0, query_coords
