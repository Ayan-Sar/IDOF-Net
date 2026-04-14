"""Tests for Severity Scorer."""

import torch
from idofnet.models.severity_scorer import OperatorSpectrumSeverityScorer

def test_severity_scorer():
    K = 16
    d_v = 8
    scorer = OperatorSpectrumSeverityScorer(num_eigenfunctions=K, d_v=d_v)
    
    # Mock inputs
    num_layers = 2
    spectral_weights = torch.randn(num_layers, K, K)
    spectral_coefficients = torch.randn(2, K, d_v)
    roi_mask = torch.randint(0, 2, (2, 1, 8, 8)).float()
    eigenfunctions = torch.randn(8*8, K)
    
    out = scorer(
        spectral_weights=spectral_weights,
        spectral_coefficients=spectral_coefficients,
        roi_mask=roi_mask,
        eigenfunctions=eigenfunctions,
        return_per_mode=True
    )
    
    assert "severity" in out
    assert out["severity"].shape == (2,)
    
    assert "eigenvalue_magnitudes" in out
    assert out["eigenvalue_magnitudes"].shape == (K,)
    
    assert "per_mode" in out
    assert out["per_mode"].shape == (2, K)
