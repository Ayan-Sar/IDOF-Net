"""Tests for Measure Transport Conditioner."""

import torch
from idofnet.models.idofnet import IDOFNet
from idofnet.models.measure_transport import OperatorPrior, MeasureTransportConditioner

def test_operator_prior():
    dim = 10
    prior = OperatorPrior(param_dim=dim, use_diagonal_cov=True)
    
    # Check shape
    assert prior.mean.shape == (dim,)
    assert prior.variance.shape == (dim,)
    
    # Update prior
    params = torch.randn(dim)
    prior.update(params)
    assert prior.initialized.item() is True
    assert prior.num_updates.item() == 1
    
    # Sample
    samples = prior.sample(num_samples=5)
    assert samples.shape == (5, dim)
    
    # Log prob
    log_p = prior.log_prob(samples)
    assert log_p.shape == (5,)

def test_measure_transport_adaptation():
    model = IDOFNet(d_a=1, d_u=1, num_eigenfunctions=8, spatial_shape=(8, 8, 8), num_spectral_layers=1)
    
    transport = MeasureTransportConditioner(model=model, n_adaptation_steps=2)
    
    # Mock support set
    support_images = torch.randn(1, 1, 8, 8, 8)
    support_masks = torch.randint(0, 2, (1, 1, 8, 8, 8)).float()
    
    # Adapt
    adapted_model, traj = transport.adapt(support_images, support_masks, return_trajectory=True)
    
    assert adapted_model is not model # Should be a copy
    assert len(traj) == 2 # 2 adaptation steps
    
    # Verify zero-shot predict runs
    out = transport.zero_shot_predict(support_images, support_masks, support_images)
    assert "segmentation" in out
