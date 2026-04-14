"""Geodesic Attention — anatomy-aware attention via geodesic distance.

This module implements the geodesic attention component ψ_θ of the kernel
integral operator.  Instead of standard Euclidean distance, attention weights
depend on a geodesic distance map derived from the input image's gradient
magnitude ‖∇a‖.

This ensures that the operator flow respects anatomical boundaries: points
separated by a tissue boundary are far apart in geodesic distance even if
they are spatially close, preventing erroneous information propagation across
organ boundaries.

Mathematical formulation
------------------------
    ψ_θ(x, x') = softmax_k( −d_geo(x, x') / τ )

where d_geo is the geodesic distance on the image-gradient-weighted Riemannian
manifold and τ is a learnable temperature.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class GeodesicDistanceMap(nn.Module):
    """Compute approximate geodesic distances from image gradient magnitude.

    Uses a differentiable approximation via heat-kernel-based diffusion on
    the voxel graph, weighted by the image gradient magnitude.  This avoids
    the non-differentiable Dijkstra / fast-marching methods and enables
    end-to-end training.

    Parameters
    ----------
    num_diffusion_steps : int
        Number of diffusion iterations for distance approximation.
    gradient_scale : float
        Scaling factor for gradient magnitude weighting.
    """

    def __init__(
        self, num_diffusion_steps: int = 5, gradient_scale: float = 1.0
    ) -> None:
        super().__init__()
        self.num_diffusion_steps = num_diffusion_steps
        self.gradient_scale = nn.Parameter(torch.tensor(gradient_scale))

    def _compute_gradient_magnitude(self, image: Tensor) -> Tensor:
        """Compute ‖∇a‖ via finite differences.

        Parameters
        ----------
        image : Tensor, shape (B, C, *spatial)

        Returns
        -------
        Tensor
            Gradient magnitude, shape (B, 1, *spatial).
        """
        ndim = image.ndim - 2
        grad_sq = torch.zeros_like(image[:, :1])

        for d in range(ndim):
            # Forward finite-difference along dimension d
            slices_fwd = [slice(None)] * image.ndim
            slices_bwd = [slice(None)] * image.ndim
            slices_fwd[d + 2] = slice(1, None)
            slices_bwd[d + 2] = slice(None, -1)

            diff = image[slices_fwd] - image[slices_bwd]
            # Pad to match original size
            pad_widths = [0] * (2 * ndim)
            pad_widths[2 * (ndim - 1 - d) + 1] = 1  # pad end of dim d
            diff_padded = F.pad(diff, pad_widths)
            grad_sq = grad_sq + diff_padded[:, :1].pow(2)

        return grad_sq.sqrt()

    def forward(
        self,
        image: Tensor,
        coords: Tensor,
        num_neighbours: int = 16,
    ) -> Tensor:
        """Compute approximate geodesic distance matrix.

        Parameters
        ----------
        image : Tensor, shape (B, C, *spatial)
            Input image for gradient computation.
        coords : Tensor, shape (N, d)
            Spatial coordinates at which to evaluate distances.
        num_neighbours : int
            Number of nearest neighbours in the local graph.

        Returns
        -------
        Tensor
            Approximate geodesic distance matrix, shape (B, N, N).
        """
        batch_size = image.shape[0]
        n_points = coords.shape[0]
        device = image.device

        # Compute gradient magnitude at coordinate positions
        grad_mag = self._compute_gradient_magnitude(image)  # (B, 1, *spatial)

        # Sample gradient magnitude at coordinates via grid_sample
        # Normalise coords from [0,1] to [-1,1] for grid_sample
        grid_coords = 2.0 * coords - 1.0  # (N, d)

        ndim = coords.shape[-1]
        if ndim == 3:
            grid = grid_coords.reshape(1, 1, 1, n_points, 3).expand(batch_size, -1, -1, -1, -1)
            grad_at_points = F.grid_sample(
                grad_mag, grid, mode="bilinear", align_corners=True
            ).reshape(batch_size, n_points)
        elif ndim == 2:
            grid = grid_coords.reshape(1, 1, n_points, 2).expand(batch_size, -1, -1, -1)
            grad_at_points = F.grid_sample(
                grad_mag, grid, mode="bilinear", align_corners=True
            ).reshape(batch_size, n_points)
        else:
            # Fallback: use Euclidean distance
            return torch.cdist(coords.unsqueeze(0), coords.unsqueeze(0)).expand(
                batch_size, -1, -1
            )

        # Euclidean distance matrix
        eucl_dist = torch.cdist(
            coords.unsqueeze(0), coords.unsqueeze(0)
        ).expand(batch_size, -1, -1)  # (B, N, N)

        # Weight edges by gradient magnitude (higher gradient → higher cost)
        # w_ij = eucl_dist * (1 + scale * (g_i + g_j) / 2)
        g_i = grad_at_points.unsqueeze(2)  # (B, N, 1)
        g_j = grad_at_points.unsqueeze(1)  # (B, 1, N)
        edge_cost = eucl_dist * (1.0 + self.gradient_scale.abs() * (g_i + g_j) / 2.0)

        # Diffusion-based geodesic approximation
        # Iteratively update distance via soft-min over neighbours
        geo_dist = edge_cost.clone()
        for _ in range(self.num_diffusion_steps):
            # For each pair (i, j), check if going through k is shorter
            # geo_dist[i,j] = min_k (geo_dist[i,k] + edge_cost[k,j])
            # Soft-min approximation for differentiability
            expanded_i = geo_dist.unsqueeze(3)  # (B, N, N, 1)
            expanded_j = edge_cost.unsqueeze(1)  # (B, 1, N, N)
            path_costs = expanded_i + expanded_j  # (B, N, N, N)
            geo_dist = path_costs.min(dim=2).values

        return geo_dist


class GeodesicAttention(nn.Module):
    """Geodesic-distance-weighted attention mechanism.

    Computes attention scores ψ_θ(x, x') based on the geodesic distance
    between spatial locations rather than Euclidean distance, ensuring the
    operator respects anatomical boundaries.

    Parameters
    ----------
    d_v : int
        Feature dimension for key/query projections.
    num_heads : int
        Number of attention heads.
    num_diffusion_steps : int
        Number of diffusion steps for geodesic distance estimation.
    temperature : float
        Initial temperature for attention softmax.
    learnable_temperature : bool
        Whether temperature is trainable.
    """

    def __init__(
        self,
        d_v: int = 64,
        num_heads: int = 4,
        num_diffusion_steps: int = 5,
        temperature: float = 1.0,
        learnable_temperature: bool = True,
    ) -> None:
        super().__init__()
        self.d_v = d_v
        self.num_heads = num_heads
        assert d_v % num_heads == 0, "d_v must be divisible by num_heads"
        self.head_dim = d_v // num_heads

        # Geodesic distance computation
        self.geo_dist = GeodesicDistanceMap(
            num_diffusion_steps=num_diffusion_steps
        )

        # Key and query projections for feature-based attention
        self.proj_q = nn.Linear(d_v, d_v)
        self.proj_k = nn.Linear(d_v, d_v)

        # Learnable temperature
        if learnable_temperature:
            self.log_temperature = nn.Parameter(
                torch.tensor(math.log(temperature))
            )
        else:
            self.register_buffer(
                "log_temperature", torch.tensor(math.log(temperature))
            )

        # Learnable geodesic weight
        self.geo_weight = nn.Parameter(torch.tensor(1.0))

    @property
    def temperature(self) -> Tensor:
        return self.log_temperature.exp()

    def forward(
        self,
        features: Tensor,
        coords: Tensor,
        image: Tensor,
    ) -> Tensor:
        """Compute geodesic attention weights.

        Parameters
        ----------
        features : Tensor, shape (B, N, d_v)
            Current feature functions at N spatial positions.
        coords : Tensor, shape (N, d)
            Spatial coordinates of the N positions.
        image : Tensor, shape (B, C, *spatial)
            Original image for geodesic distance computation.

        Returns
        -------
        Tensor
            Attention weights, shape (B, num_heads, N, N).
        """
        B, N, _ = features.shape

        # Feature-based attention (standard QK^T)
        Q = self.proj_q(features).reshape(B, N, self.num_heads, self.head_dim)
        K = self.proj_k(features).reshape(B, N, self.num_heads, self.head_dim)
        Q = Q.permute(0, 2, 1, 3)  # (B, H, N, d_head)
        K = K.permute(0, 2, 1, 3)

        feature_attn = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(
            self.head_dim
        )  # (B, H, N, N)

        # Geodesic distance-based penalty
        geo_dist = self.geo_dist(image, coords)  # (B, N, N)
        geo_penalty = -self.geo_weight.abs() * geo_dist.unsqueeze(1)  # (B, 1, N, N)

        # Combine: feature attention modulated by geodesic proximity
        combined = (feature_attn + geo_penalty) / self.temperature
        attention = F.softmax(combined, dim=-1)

        return attention
