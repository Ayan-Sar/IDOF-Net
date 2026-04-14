"""Tests for Operator Flow Block."""

import torch
from idofnet.layers.operator_flow import KernelIntegralOperator, OperatorFlowBlock

def test_kernel_integral_operator():
    d_v = 16
    op = KernelIntegralOperator(d_v=d_v, num_heads=2)
    
    B, N = 2, 64
    features = torch.randn(B, N, d_v)
    coords = torch.rand(N, 2)
    image = torch.randn(B, 1, 8, 8)
    
    out = op(features, coords, image)
    assert out.shape == (B, N, d_v)

def test_operator_flow_block_spectral():
    d_v = 16
    K = 32
    block = OperatorFlowBlock(
        d_v=d_v, num_eigenfunctions=K, num_spectral_layers=2, mode="spectral"
    )
    
    v_hat_0 = torch.randn(2, K, d_v)
    
    # Forward pass
    v_hat_T = block(v_hat_0)
    assert v_hat_T.shape == (2, K, d_v)
    
    # Forward pass with trajectory
    _, traj = block(v_hat_0, return_trajectory=True)
    assert traj.ndim == 4 # (T, B, K, d_v)
