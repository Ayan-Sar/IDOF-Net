"""Core operator layers for IDOF-Net.

This module implements the three foundational layers of the Infinite-Dimensional
Operator Flow architecture:

    GeometricLiftingLayer:  RBF-based encoder lifting discrete grids to L²(D).
    OperatorFlowBlock:      ODE-driven evolution via kernel integral operators.
    SpectralProjection:     Galerkin discretization onto Laplace-Beltrami eigenbasis.
    GeodesicAttention:      Geodesic-distance-weighted attention respecting anatomy.
    MessagePassingNetwork:  Feature-difference encoding for lesion contrast.
"""

from idofnet.layers.geometric_lifting import GeometricLiftingLayer, GaussianRBFKernel
from idofnet.layers.operator_flow import OperatorFlowBlock, KernelIntegralOperator
from idofnet.layers.galerkin_spectral import SpectralProjection, SpectralKernelOperator
from idofnet.layers.geodesic_attention import GeodesicAttention, GeodesicDistanceMap
from idofnet.layers.message_passing import MessagePassingNetwork

__all__ = [
    "GeometricLiftingLayer",
    "GaussianRBFKernel",
    "OperatorFlowBlock",
    "KernelIntegralOperator",
    "SpectralProjection",
    "SpectralKernelOperator",
    "GeodesicAttention",
    "GeodesicDistanceMap",
    "MessagePassingNetwork",
]
