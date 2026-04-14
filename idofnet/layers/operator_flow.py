"""Operator Flow Block — ODE-driven evolution in function space.

This module implements the core Layer 2 of the IDOF-Net architecture.  It
models the segmentation process as a continuous dynamical system in an
infinite-dimensional function space, governed by an ODE whose right-hand side
is defined by a Graph-Based Kernel Attention mechanism.

Mathematical formulation
------------------------
Evolution equation:
    ∂v(t, x) / ∂t = K_θ(v(t, ·))(x),   v(0, x) = v_0(x)

Kernel integral operator:
    K_θ(v)(x) = ∫_D ψ_θ(x, x') ⊙ φ_θ(v(x') − v(x)) dx'

The ODE is integrated using the `torchdiffeq` library for exact continuous-time
dynamics and memory-efficient adjoint backpropagation.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor

try:
    from torchdiffeq import odeint, odeint_adjoint
except ImportError:
    odeint = None
    odeint_adjoint = None

from idofnet.layers.geodesic_attention import GeodesicAttention
from idofnet.layers.message_passing import MessagePassingNetwork
from idofnet.layers.galerkin_spectral import SpectralKernelOperator


class KernelIntegralOperator(nn.Module):
    """Graph-based kernel integral operator combining geodesic attention
    and message passing.

    Computes:
        K_θ(v)(x) = ∫_D ψ_θ(x, x') ⊙ φ_θ(v(x') − v(x)) dx'

    In practice, the integral is approximated via a sum over spatial positions
    with geodesic attention weights.

    Parameters
    ----------
    d_v : int
        Feature dimension.
    num_heads : int
        Number of attention heads for geodesic attention.
    message_hidden_dim : int
        Hidden dimension for the message passing MLP.
    message_num_layers : int
        Number of layers in the message passing MLP.
    num_diffusion_steps : int
        Diffusion steps for geodesic distance estimation.
    dropout : float
        Dropout rate.
    """

    def __init__(
        self,
        d_v: int = 64,
        num_heads: int = 4,
        message_hidden_dim: int = 128,
        message_num_layers: int = 2,
        num_diffusion_steps: int = 5,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_v = d_v

        # Geodesic attention ψ_θ
        self.attn = GeodesicAttention(
            d_v=d_v,
            num_heads=num_heads,
            num_diffusion_steps=num_diffusion_steps,
        )

        # Message passing φ_θ
        self.message = MessagePassingNetwork(
            d_v=d_v,
            hidden_dim=message_hidden_dim,
            num_layers=message_num_layers,
            dropout=dropout,
        )

        # Value projection for multi-head attention aggregation
        self.proj_v = nn.Linear(d_v, d_v)
        self.output_proj = nn.Linear(d_v, d_v)
        self.norm = nn.LayerNorm(d_v)

    def forward(
        self,
        features: Tensor,
        coords: Tensor,
        image: Tensor,
    ) -> Tensor:
        """Evaluate the kernel integral operator.

        Parameters
        ----------
        features : Tensor, shape (B, N, d_v)
            Current hidden function values at N positions.
        coords : Tensor, shape (N, d)
            Spatial coordinates.
        image : Tensor, shape (B, C, *spatial)
            Original image for geodesic distance computation.

        Returns
        -------
        Tensor
            K_θ(v)(x), shape (B, N, d_v).
        """
        B, N, D = features.shape
        num_heads = self.attn.num_heads
        head_dim = D // num_heads

        # Geodesic attention weights: (B, H, N, N)
        attn_weights = self.attn(features, coords, image)

        # Message passing on feature differences: (B, N, N, d_v)
        messages = self.message(features)

        # Combine: attention-weighted aggregation of messages
        # Reshape messages for multi-head: (B, H, N, N, d_head)
        messages_mh = messages.reshape(B, N, N, num_heads, head_dim)
        messages_mh = messages_mh.permute(0, 3, 1, 2, 4)  # (B, H, N, N, d_head)

        # Weighted sum: (B, H, N, d_head)
        aggregated = torch.einsum("bhij,bhijd->bhid", attn_weights, messages_mh)

        # Recombine heads
        aggregated = aggregated.permute(0, 2, 1, 3).reshape(B, N, D)

        # Output projection and normalisation
        out = self.output_proj(aggregated)
        out = self.norm(out + features)  # Residual

        return out


class _OperatorODEFunc(nn.Module):
    """ODE right-hand-side for the operator flow.

    Wraps either the spatial KernelIntegralOperator or the spectral
    SpectralKernelOperator to provide the dynamics function for torchdiffeq.

    Parameters
    ----------
    operator : nn.Module
        Either KernelIntegralOperator or SpectralKernelOperator.
    mode : str
        'spatial' or 'spectral'.
    coords : Tensor or None
        Spatial coordinates (required for spatial mode).
    image : Tensor or None
        Input image (required for spatial mode).
    """

    def __init__(
        self,
        operator: nn.Module,
        mode: str = "spectral",
        coords: Optional[Tensor] = None,
        image: Optional[Tensor] = None,
    ) -> None:
        super().__init__()
        self.operator = operator
        self.mode = mode
        self.coords = coords
        self.image = image
        self.nfe = 0  # Number of function evaluations

    def forward(self, t: Tensor, v: Tensor) -> Tensor:
        """Evaluate dv/dt = K_θ(v).

        Parameters
        ----------
        t : Tensor
            Current pseudo-time (scalar).
        v : Tensor
            Current state, shape depends on mode:
            - spatial: (B, N, d_v)
            - spectral: (B, K, d_v)

        Returns
        -------
        Tensor
            Time derivative dv/dt, same shape as v.
        """
        self.nfe += 1
        if self.mode == "spatial":
            return self.operator(v, self.coords, self.image)
        else:
            return self.operator(v)


class OperatorFlowBlock(nn.Module):
    """ODE-based operator flow evolution block.

    Integrates the evolution equation:
        ∂v/∂t = K_θ(v),   v(0) = v_0

    from t=0 to t=T using Neural ODE integration with optional adjoint
    backpropagation for memory efficiency.

    Parameters
    ----------
    d_v : int
        Feature dimension.
    num_eigenfunctions : int
        Number of spectral modes (for spectral mode).
    num_spectral_layers : int
        Number of spectral operator layers.
    ode_method : str
        ODE solver method ('dopri5', 'euler', 'rk4', 'midpoint').
    pseudo_time_T : float
        Integration endpoint.
    rtol : float
        Relative tolerance for adaptive solvers.
    atol : float
        Absolute tolerance for adaptive solvers.
    use_adjoint : bool
        If True, use adjoint method for memory-efficient backpropagation.
    mode : str
        Operating mode: 'spectral' (default) or 'spatial'.
    num_heads : int
        Number of attention heads (spatial mode only).
    """

    def __init__(
        self,
        d_v: int = 64,
        num_eigenfunctions: int = 256,
        num_spectral_layers: int = 4,
        ode_method: str = "dopri5",
        pseudo_time_T: float = 1.0,
        rtol: float = 1e-5,
        atol: float = 1e-5,
        use_adjoint: bool = True,
        mode: str = "spectral",
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        self.mode = mode
        self.ode_method = ode_method
        self.pseudo_time_T = pseudo_time_T
        self.rtol = rtol
        self.atol = atol
        self.use_adjoint = use_adjoint

        if mode == "spectral":
            self.operator = SpectralKernelOperator(
                num_eigenfunctions=num_eigenfunctions,
                d_v=d_v,
                num_operator_layers=num_spectral_layers,
            )
        elif mode == "spatial":
            self.operator = KernelIntegralOperator(
                d_v=d_v,
                num_heads=num_heads,
            )
        else:
            raise ValueError(f"Unknown mode: {mode}. Use 'spectral' or 'spatial'.")

    def forward(
        self,
        v0: Tensor,
        coords: Optional[Tensor] = None,
        image: Optional[Tensor] = None,
        return_trajectory: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Integrate the operator flow ODE from t=0 to t=T.

        Parameters
        ----------
        v0 : Tensor
            Initial state (B, K, d_v) for spectral or (B, N, d_v) for spatial.
        coords : Tensor or None
            Spatial coordinates (spatial mode only).
        image : Tensor or None
            Input image (spatial mode only).
        return_trajectory : bool
            If True, return the full trajectory at intermediate time steps.

        Returns
        -------
        v_T : Tensor
            Final state at t=T, same shape as v0.
        trajectory : Tensor (only if return_trajectory=True)
            Full trajectory, shape (num_steps, B, ..., d_v).
        """
        if odeint is None:
            raise ImportError(
                "torchdiffeq is required for OperatorFlowBlock. "
                "Install it with: pip install torchdiffeq"
            )

        # Build ODE function
        ode_func = _OperatorODEFunc(
            operator=self.operator,
            mode=self.mode,
            coords=coords,
            image=image,
        )

        # Time points
        if return_trajectory:
            t_span = torch.linspace(
                0, self.pseudo_time_T, steps=20, device=v0.device
            )
        else:
            t_span = torch.tensor(
                [0.0, self.pseudo_time_T], device=v0.device
            )

        # Select integrator
        integrator = odeint_adjoint if self.use_adjoint else odeint

        # Integrate
        trajectory = integrator(
            ode_func,
            v0,
            t_span,
            method=self.ode_method,
            rtol=self.rtol,
            atol=self.atol,
        )  # (num_steps, B, K/N, d_v)

        v_T = trajectory[-1]  # Final state

        if return_trajectory:
            return v_T, trajectory
        return v_T
