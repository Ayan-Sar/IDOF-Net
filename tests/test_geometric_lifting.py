"""Tests for Geometric Lifting Layer."""

import torch
from idofnet.layers.geometric_lifting import GeometricLiftingLayer, GaussianRBFKernel

def test_gaussian_rbf_kernel():
    kernel = GaussianRBFKernel(bandwidth=1.0)
    # distance 0 should be 1
    assert torch.isclose(kernel(torch.tensor([0.0])), torch.tensor([1.0]))
    # distance 1 should be exp(-0.5)
    assert torch.isclose(kernel(torch.tensor([1.0])), torch.tensor([torch.exp(torch.tensor(-0.5))]))

def test_geometric_lifting_forward():
    layer = GeometricLiftingLayer(d_a=2, d_v=8, rbf_bandwidth=0.1)
    
    batch_size = 2
    spatial = (16, 16)
    x = torch.randn(batch_size, 2, *spatial)
    
    v0, coords = layer(x)
    
    # Expected shapes
    N = 16 * 16
    assert coords.shape == (N, 2)
    assert v0.shape == (batch_size, N, 8)
    
def test_geometric_lifting_subsampling():
    layer = GeometricLiftingLayer(d_a=2, d_v=8, rbf_bandwidth=0.1, num_rbf_centers=10)
    
    x = torch.randn(2, 2, 8, 8)
    v0, coords = layer(x)
    
    N = 8 * 8
    assert v0.shape == (2, N, 8) # Output should still be evaluated at all N query points
