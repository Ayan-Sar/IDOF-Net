"""IDOF-Net — Infinite-Dimensional Operator Flow Network.

Full model combining all three architectural layers:
  1. Geometric Lifting Layer (RBF encoder)
  2. Operator Flow Block (ODE evolution in spectral domain)
  3. Output head (pointwise projection to segmentation logits)

The Measure Transport Conditioner (Layer 3) is handled separately as it
operates on the model parameters rather than the forward pass.

Architecture pipeline
---------------------
Input a(x) on grid {x_i}
    → GeometricLiftingLayer → v_0(x) in ℝ^{d_v}
    → SpectralProjection.forward_project → v̂_0 in ℝ^{K × d_v}
    → OperatorFlowBlock (ODE t: 0→T) → v̂_T
    → SpectralProjection.inverse_project → v_T(x)
    → OutputHead (pointwise linear) → segmentation logits
    → Sigmoid → probability map

Key properties
--------------
- Resolution invariant: the operator is learned on spectral coefficients
- Continuous-depth dynamics via Neural ODE
- Exposes spectral eigenvalues for severity scoring
"""

from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from idofnet.layers.geometric_lifting import GeometricLiftingLayer
from idofnet.layers.galerkin_spectral import SpectralProjection
from idofnet.layers.operator_flow import OperatorFlowBlock


class IDOFNet(nn.Module):
    """Infinite-Dimensional Operator Flow Network for medical image segmentation.

    Parameters
    ----------
    d_a : int
        Number of input channels (e.g. 4 for T1/T1c/T2/FLAIR).
    d_v : int
        Dimension of the lifted function space.
    d_u : int
        Number of output channels (e.g. 1 for binary segmentation).
    num_eigenfunctions : int
        Number of Laplace-Beltrami eigenfunctions K for spectral basis.
    spatial_shape : tuple of int
        Spatial dimensions of the domain (D, H, W).
    rbf_bandwidth : float
        Initial bandwidth for the Gaussian RBF kernel.
    num_rbf_centers : int or None
        Number of RBF centres for subsampling (None = all points).
    num_spectral_layers : int
        Number of spectral operator layers in the flow block.
    ode_method : str
        ODE solver method ('dopri5', 'euler', 'rk4').
    pseudo_time_T : float
        ODE integration endpoint.
    ode_rtol : float
        Relative tolerance for adaptive ODE solvers.
    ode_atol : float
        Absolute tolerance for adaptive ODE solvers.
    use_adjoint : bool
        Use adjoint method for memory-efficient backprop.
    dropout : float
        Dropout rate in output head.
    """

    def __init__(
        self,
        d_a: int = 4,
        d_v: int = 64,
        d_u: int = 1,
        num_eigenfunctions: int = 256,
        spatial_shape: tuple[int, ...] = (128, 128, 128),
        rbf_bandwidth: float = 0.1,
        num_rbf_centers: Optional[int] = None,
        num_spectral_layers: int = 4,
        ode_method: str = "dopri5",
        pseudo_time_T: float = 1.0,
        ode_rtol: float = 1e-5,
        ode_atol: float = 1e-5,
        use_adjoint: bool = True,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        self.d_a = d_a
        self.d_v = d_v
        self.d_u = d_u
        self.num_eigenfunctions = num_eigenfunctions
        self.spatial_shape = spatial_shape

        # Layer 1: Geometric Lifting
        self.lifting = GeometricLiftingLayer(
            d_a=d_a,
            d_v=d_v,
            rbf_bandwidth=rbf_bandwidth,
            num_rbf_centers=num_rbf_centers,
        )

        # Spectral Projection
        self.spectral = SpectralProjection(
            num_eigenfunctions=num_eigenfunctions,
            spatial_shape=spatial_shape,
            d_v=d_v,
            cache_basis=True,
        )

        # Layer 2: Operator Flow Block (spectral mode)
        self.flow = OperatorFlowBlock(
            d_v=d_v,
            num_eigenfunctions=num_eigenfunctions,
            num_spectral_layers=num_spectral_layers,
            ode_method=ode_method,
            pseudo_time_T=pseudo_time_T,
            rtol=ode_rtol,
            atol=ode_atol,
            use_adjoint=use_adjoint,
            mode="spectral",
        )

        # Output head: spectral → spatial → segmentation logits
        self.output_head = nn.Sequential(
            nn.Linear(d_v, d_v),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_v, d_u),
        )

    def forward(
        self,
        x: Tensor,
        return_trajectory: bool = False,
        return_spectral: bool = False,
    ) -> dict[str, Tensor]:
        """Forward pass through the full IDOF-Net pipeline.

        Parameters
        ----------
        x : Tensor, shape (B, C, *spatial)
            Input medical image volume.
        return_trajectory : bool
            If True, include the ODE trajectory in the output.
        return_spectral : bool
            If True, include spectral coefficients in the output.

        Returns
        -------
        dict
            Dictionary with keys:
            - 'logits': Raw segmentation logits, shape (B, d_u, *spatial)
            - 'segmentation': Sigmoid probabilities, shape (B, d_u, *spatial)
            - 'trajectory': (optional) ODE trajectory
            - 'spectral_coefficients': (optional) Final spectral coefficients
            - 'eigenvalues': Laplace-Beltrami eigenvalues (for severity scoring)
        """
        batch_size = x.shape[0]
        spatial = x.shape[2:]

        # ----- Layer 1: Geometric Lifting -----
        v0, query_coords = self.lifting(x)  # (B, N, d_v), (N, d)

        # ----- Spectral Projection -----
        v_hat_0 = self.spectral.forward_project(v0)  # (B, K, d_v)

        # ----- Layer 2: Operator Flow (ODE integration) -----
        flow_output = self.flow(
            v_hat_0, return_trajectory=return_trajectory
        )
        if return_trajectory:
            v_hat_T, trajectory = flow_output
        else:
            v_hat_T = flow_output
            trajectory = None

        # ----- Inverse Spectral Projection -----
        v_T = self.spectral.inverse_project(v_hat_T)  # (B, N, d_v)

        # ----- Output Head -----
        logits_flat = self.output_head(v_T)  # (B, N, d_u)

        # Reshape to spatial grid
        logits = logits_flat.permute(0, 2, 1).reshape(
            batch_size, self.d_u, *spatial
        )
        segmentation = torch.sigmoid(logits)

        # Build output dictionary
        output: dict[str, Any] = {
            "logits": logits,
            "segmentation": segmentation,
            "eigenvalues": self.spectral.eigenvalues,
        }

        if return_trajectory:
            output["trajectory"] = trajectory
        if return_spectral:
            output["spectral_coefficients"] = v_hat_T

        return output

    def get_operator_parameters(self) -> list[nn.Parameter]:
        """Return parameters of the operator flow block only.

        Used by the Measure Transport Conditioner for adaptation.
        """
        return list(self.flow.parameters())

    def get_non_operator_parameters(self) -> list[nn.Parameter]:
        """Return parameters outside the operator flow block.

        These are frozen during measure transport adaptation.
        """
        operator_params = set(id(p) for p in self.flow.parameters())
        return [p for p in self.parameters() if id(p) not in operator_params]

    @torch.no_grad()
    def extract_spectral_eigenvalues(self) -> Tensor:
        """Extract eigenvalues of the integral kernel K_θ.

        Returns the learnable spectral weights from each spectral operator
        layer, which correspond to the eigenvalues of the kernel.

        Returns
        -------
        Tensor
            Eigenvalues, shape (num_layers, K, K).
        """
        eigenvalues = []
        for layer in self.flow.operator.layers:
            eigenvalues.append(layer.spectral_weights.data.clone())
        return torch.stack(eigenvalues)
