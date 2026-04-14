"""Tests for Datasets and Data Utilities."""

import torch
import numpy as np
from idofnet.data.episodic_sampler import EpisodicSampler, EpisodicBatchCollator
from idofnet.data.transforms import MedicalImageTransform, RandomCropPad

class MockDataset(torch.utils.data.Dataset):
    def __init__(self, size=20):
        self.size = size
        
    def __len__(self):
        return self.size
        
    def __getitem__(self, idx):
        return {
            "volume": torch.randn(1, 16, 16, 16),
            "mask": torch.randint(0, 2, (1, 16, 16, 16)).float(),
            "metadata": {"subject_id": str(idx)}
        }

def test_episodic_sampler():
    dataset = MockDataset(size=20)
    sampler = EpisodicSampler(dataset, n_episodes=5, k_shot=3, q_query=2)
    
    assert len(sampler) == 5
    
    for indices in sampler:
        assert len(indices) == 3 + 2
        # Check all indices are valid
        assert all(0 <= idx < 20 for idx in indices)

def test_episodic_batch_collator():
    dataset = MockDataset(size=10)
    # create a mock batch of 4 items
    batch = [dataset[i] for i in range(4)]
    
    collator = EpisodicBatchCollator(k_shot=2)
    collated = collator(batch)
    
    assert "support_volumes" in collated
    assert collated["support_volumes"].shape == (2, 1, 16, 16, 16)
    assert collated["query_volumes"].shape == (2, 1, 16, 16, 16)
    assert len(collated["support_metadata"]) == 2

def test_random_crop_pad():
    transform = RandomCropPad(target_shape=(8, 8, 8))
    
    # Needs np.ndarray
    volume = np.random.randn(1, 16, 16, 16)
    mask = np.random.randint(0, 2, (1, 16, 16, 16)).astype(np.float32)
    
    v_out, m_out = transform(volume, mask)
    
    assert v_out.shape == (1, 8, 8, 8)
    assert m_out.shape == (1, 8, 8, 8)
    
    # Test padding
    transform2 = RandomCropPad(target_shape=(20, 20, 20))
    v_out2, m_out2 = transform2(volume, mask)
    
    assert v_out2.shape == (1, 20, 20, 20)
