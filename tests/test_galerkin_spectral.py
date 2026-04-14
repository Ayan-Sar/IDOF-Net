"""Tests for Galerkin Spectral module."""

import torch
from idofnet.layers.galerkin_spectral import SpectralProjection, SpectralKernelOperator

def test_spectral_projection():
    spatial_shape = (8, 8)
    N = 8 * 8
    K = 16
    d_v = 4
    
    proj = SpectralProjection(num_eigenfunctions=K, spatial_shape=spatial_shape, d_v=d_v)
    
    # Check eigenfunction shape
    assert proj.eigenfunctions.shape == (N, K)
    assert proj.eigenvalues.shape == (K,)
    
    v_spatial = torch.randn(2, N, d_v)
    
    # Forward project
    v_hat = proj.forward_project(v_spatial)
    assert v_hat.shape == (2, K, d_v)
    
    # Inverse project
    v_rec = proj.inverse_project(v_hat)
    assert v_rec.shape == (2, N, d_v)

def test_spectral_kernel_operator():
    K = 16
    d_v = 4
    op = SpectralKernelOperator(num_eigenfunctions=K, d_v=d_v, num_operator_layers=2)
    
    v_hat = torch.randn(2, K, d_v)
    out = op(v_hat)
    
    assert out.shape == (2, K, d_v)
