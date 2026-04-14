"""Spectral Galerkin Discretization — Laplace-Beltrami eigenbasis projection.

This module provides the spectral representation infrastructure for the
Operator Flow Block.  Functions defined on the spatial domain D are projected
onto the first K eigenfunctions of the Laplace-Beltrami operator, enabling
O(K log K) kernel integration in the spectral domain.

Mathematical formulation
------------------------
Expansion:
    v(t, x) ≈ Σ_{k=1}^K  v̂_k(t) · e_k(x)

Projection:
    v̂_k = ⟨v, e_k⟩_{L²}

Kernel integral in spectral domain:
    dv̂/dt = K_θ · v̂

where K_θ is a learnable spectral weight matrix.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor

from idofnet.utils.eigenfunctions import LaplaceBeltramiEigen


class SpectralProjection(nn.Module):
    """Project between spatial and spectral (eigenfunction) representations.

    Computes the forward projection v → {v̂_k} and the inverse reconstruction
    {v̂_k} → v using the Laplace-Beltrami eigenbasis on the domain D.

    Parameters
    ----------
    num_eigenfunctions : int
        Number of eigenfunctions K to retain in the spectral basis.
    spatial_shape : tuple of int
        Spatial dimensions of the domain (D, H, W) or (H, W).
    d_v : int
        Feature dimension at each spatial point.
    cache_basis : bool
        If True, compute and cache the eigenbasis at construction time.
    """

    def __init__(
        self,
        num_eigenfunctions: int = 256,
        spatial_shape: tuple[int, ...] = (128, 128, 128),
        d_v: int = 64,
        cache_basis: bool = True,
    ) -> None:
        super().__init__()
        self.K = num_eigenfunctions
        self.spatial_shape = spatial_shape
        self.d_v = d_v

        # Eigenfunction computer
        self.eigen_solver = LaplaceBeltramiEigen(
            num_eigenfunctions=num_eigenfunctions,
            spatial_shape=spatial_shape,
        )

        # Pre-compute and cache the eigenbasis
        if cache_basis:
            eigenfuncs, eigenvals = self.eigen_solver.compute()
            # eigenfuncs: (N, K), eigenvals: (K,) — where N = prod(spatial_shape)
            self.register_buffer("eigenfunctions", eigenfuncs)
            self.register_buffer("eigenvalues", eigenvals)
        else:
            self.eigenfunctions: Optional[Tensor] = None
            self.eigenvalues: Optional[Tensor] = None

    def _ensure_basis(self, device: torch.device) -> tuple[Tensor, Tensor]:
        """Ensure eigenbasis is computed and on the correct device."""
        if self.eigenfunctions is None:
            eigenfuncs, eigenvals = self.eigen_solver.compute()
            self.eigenfunctions = eigenfuncs.to(device)
            self.eigenvalues = eigenvals.to(device)
        return self.eigenfunctions, self.eigenvalues

    def forward_project(self, v: Tensor) -> Tensor:
        """Project spatial function onto spectral coefficients.

        Parameters
        ----------
        v : Tensor, shape (B, N, d_v)
            Function values at N spatial points.

        Returns
        -------
        Tensor
            Spectral coefficients, shape (B, K, d_v).
        """
        eigenfuncs, _ = self._ensure_basis(v.device)
        # eigenfuncs: (N, K) — orthonormal basis
        # v: (B, N, d_v)
        # v̂_k = Σ_n v(x_n) · e_k(x_n)   (discrete inner product)
        v_hat = torch.einsum("bnc,nk->bkc", v, eigenfuncs)
        return v_hat

    def inverse_project(self, v_hat: Tensor) -> Tensor:
        """Reconstruct spatial function from spectral coefficients.

        Parameters
        ----------
        v_hat : Tensor, shape (B, K, d_v)
            Spectral coefficients.

        Returns
        -------
        Tensor
            Reconstructed function values, shape (B, N, d_v).
        """
        eigenfuncs, _ = self._ensure_basis(v_hat.device)
        # v(x_n) = Σ_k v̂_k · e_k(x_n)
        v = torch.einsum("bkc,nk->bnc", v_hat, eigenfuncs)
        return v


class SpectralKernelOperator(nn.Module):
    """Learnable kernel integral operator in the spectral domain.

    Performs the spectral-domain kernel integral:
        dv̂/dt = K_θ · v̂

    where K_θ is a learnable complex-valued weight matrix acting on the
    spectral coefficients.

    Parameters
    ----------
    num_eigenfunctions : int
        Number of spectral modes K.
    d_v : int
        Feature dimension.
    num_operator_layers : int
        Number of stacked spectral operator layers.
    """

    def __init__(
        self,
        num_eigenfunctions: int = 256,
        d_v: int = 64,
        num_operator_layers: int = 4,
    ) -> None:
        super().__init__()
        self.K = num_eigenfunctions
        self.d_v = d_v

        # Stack of spectral weight matrices with nonlinearities
        self.layers = nn.ModuleList()
        for _ in range(num_operator_layers):
            self.layers.append(
                SpectralOperatorLayer(num_eigenfunctions, d_v)
            )

    def forward(self, v_hat: Tensor) -> Tensor:
        """Apply the spectral kernel operator.

        Parameters
        ----------
        v_hat : Tensor, shape (B, K, d_v)
            Input spectral coefficients.

        Returns
        -------
        Tensor
            Output spectral coefficients dv̂/dt, shape (B, K, d_v).
        """
        out = v_hat
        for layer in self.layers:
            out = layer(out)
        return out


class SpectralOperatorLayer(nn.Module):
    """Single spectral operator layer with mode mixing and pointwise nonlinearity.

    Parameters
    ----------
    num_modes : int
        Number of spectral modes K.
    d_v : int
        Feature dimension.
    """

    def __init__(self, num_modes: int, d_v: int) -> None:
        super().__init__()
        self.num_modes = num_modes
        self.d_v = d_v

        # Learnable spectral weights: mix modes for each feature channel
        # R: (K, K) — mode-mixing matrix
        self.spectral_weights = nn.Parameter(
            torch.randn(num_modes, num_modes) / (num_modes ** 0.5)
        )

        # Pointwise feature transform (applied per mode)
        self.pointwise = nn.Sequential(
            nn.Linear(d_v, d_v * 2),
            nn.GELU(),
            nn.Linear(d_v * 2, d_v),
        )

        self.norm = nn.LayerNorm(d_v)

    def forward(self, v_hat: Tensor) -> Tensor:
        """Forward pass through one spectral operator layer.

        Parameters
        ----------
        v_hat : Tensor, shape (B, K, d_v)

        Returns
        -------
        Tensor, shape (B, K, d_v)
        """
        # Mode mixing: multiply by spectral weight matrix
        # (B, K, d_v) → (B, K, d_v)
        mixed = torch.einsum("bkc,kj->bjc", v_hat, self.spectral_weights)

        # Pointwise nonlinearity
        out = self.pointwise(mixed)

        # Residual + normalisation
        out = self.norm(out + v_hat)

        return out
