"""Tests for loss functions."""

import torch
from idofnet.losses.dice_loss import DiceLoss
from idofnet.losses.spectral_regularization import SpectralRegularization
from idofnet.losses.composite_loss import CompositeLoss

def test_dice_loss():
    loss_fn = DiceLoss(sigmoid=False)
    
    pred = torch.zeros(2, 1, 8, 8)
    target = torch.zeros(2, 1, 8, 8)
    
    # Perfect match of zeros
    loss = loss_fn(pred, target)
    assert torch.isclose(loss, torch.tensor(0.0))
    
    # Perfect match of ones
    pred = torch.ones(2, 1, 8, 8)
    target = torch.ones(2, 1, 8, 8)
    loss = loss_fn(pred, target)
    assert torch.isclose(loss, torch.tensor(0.0))
    
    # Complete mismatch
    pred = torch.zeros(2, 1, 8, 8)
    loss = loss_fn(pred, target)
    assert loss > 0.0

def test_spectral_regularization_spatial():
    reg = SpectralRegularization(mode="spatial")
    
    # Constant prediction should have 0 gradient
    pred = torch.ones(2, 1, 8, 8, 8)
    loss = reg(prediction=pred)
    assert torch.isclose(loss, torch.tensor(0.0))
    
    # Varying prediction should have >0 gradient
    pred = torch.randn(2, 1, 8, 8, 8)
    loss = reg(prediction=pred)
    assert loss > 0.0

def test_spectral_regularization_spectral():
    reg = SpectralRegularization(mode="spectral")
    
    coeffs = torch.randn(2, 16, 4)
    eigenvalues = torch.randn(16)
    
    loss = reg(spectral_coefficients=coeffs, eigenvalues=eigenvalues)
    assert loss >= 0.0

def test_composite_loss():
    loss_fn = CompositeLoss(alpha=0.1, sigmoid=False)
    
    pred = torch.rand(2, 1, 8, 8)
    target = torch.randint(0, 2, (2, 1, 8, 8)).float()
    
    out = loss_fn(pred, target)
    
    assert "total" in out
    assert "dice" in out
    assert "spectral_reg" in out
    
    assert torch.isclose(out["total"], out["dice"] + 0.1 * out["spectral_reg"])
