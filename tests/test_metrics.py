"""Tests for Evaluation Metrics."""

import torch
import numpy as np
from idofnet.utils.metrics import (
    dice_score,
    hausdorff_distance_95,
    average_symmetric_surface_distance,
    compute_auc
)

def test_dice_score():
    pred = torch.zeros(2, 1, 8, 8)
    target = torch.zeros(2, 1, 8, 8)
    
    # Matching zeros
    score = dice_score(pred, target)
    assert score.shape == (2,)
    assert torch.allclose(score, torch.ones(2))
    
    # Matching ones
    pred = torch.ones(2, 1, 8, 8)
    target = torch.ones(2, 1, 8, 8)
    score = dice_score(pred, target)
    assert torch.allclose(score, torch.ones(2))
    
    # Total mismatch
    pred = torch.zeros(2, 1, 8, 8)
    score = dice_score(pred, target)
    # The default smooth value gives close to 0
    assert torch.all(score < 0.1)

def test_hausdorff_distance():
    pred = torch.zeros(2, 1, 8, 8, 8)
    target = torch.zeros(2, 1, 8, 8, 8)
    
    # Zeros (empty masks) return 0.0 by convention in our metric
    score = hausdorff_distance_95(pred, target)
    assert torch.allclose(score, torch.zeros(2))
    
    # Create simple non-overlapping boxes
    pred[0, 0, 1:3, 1:3, 1:3] = 1.0
    target[0, 0, 5:7, 5:7, 5:7] = 1.0
    
    score = hausdorff_distance_95(pred, target)
    assert score[0] > 0.0
    assert score[1] == 0.0 # empty mask

def test_assd():
    pred = torch.zeros(1, 1, 8, 8, 8)
    target = torch.zeros(1, 1, 8, 8, 8)
    
    pred[0, 0, 2:4, 2:4, 2:4] = 1.0
    target[0, 0, 3:5, 3:5, 3:5] = 1.0
    
    score = average_symmetric_surface_distance(pred, target)
    assert score[0] > 0.0

def test_compute_auc():
    labels = torch.tensor([0, 0, 1, 1])
    scores = torch.tensor([0.1, 0.4, 0.35, 0.8])
    
    auc = compute_auc(scores, labels)
    assert 0.0 <= auc <= 1.0
