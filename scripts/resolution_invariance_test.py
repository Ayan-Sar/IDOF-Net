"""Resolution Invariance Test Script.

Evaluates the IDOF-Net model on data at multiple spatial resolutions,
testing the claim from Section 6.1 that the continuous RBF lifting and
operator flow architecture exhibits zero performance degradation across
different voxel sizes without retraining.

Usage:
    python scripts/resolution_invariance_test.py \
        --config configs/brats_base.yaml \
        --checkpoint checkpoints/brats_base_best.pth
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from idofnet.models.idofnet import IDOFNet
from idofnet.data.brats_dataset import BraTSDataset
from idofnet.data.transforms import ResolutionResampler, MedicalImageTransform
from idofnet.utils.metrics import dice_score, hausdorff_distance_95
from idofnet.utils.io_utils import load_checkpoint, load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Resolution Invariance Test")
    parser.add_argument("--config", type=str, default="configs/brats_base.yaml")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/brats_base_best.pth")
    parser.add_argument("--output_dir", type=str, default="results/resolution_test")
    parser.add_argument("--resolutions", type=str, default="1.0,2.0,3.0",
                        help="Comma-separated list of target voxel spacings in mm")
    parser.add_argument("--max_samples", type=int, default=50,
                        help="Max samples to evaluate per resolution")
    return parser.parse_args()


def evaluate_at_resolution(
    model: IDOFNet,
    dataset: torch.utils.data.Dataset,
    target_spacing: float,
    device: torch.device,
    max_samples: int = 50,
) -> dict[str, float]:
    """Evaluate model at a specific voxel spacing."""
    resampler = MedicalImageTransform([
        ResolutionResampler(
            target_spacing=(target_spacing, target_spacing, target_spacing),
            original_spacing=(1.0, 1.0, 1.0) # Assuming original is 1mm^3
        )
    ])
    
    # Temporarily override transform on the dataset (assuming we can access it)
    original_transform = dataset.transform
    setattr(dataset, "transform", resampler)
    
    loader = DataLoader(
        dataset, batch_size=1, shuffle=False, num_workers=0
    )
    
    all_dice = []
    all_hd95 = []
    
    for i, batch in enumerate(tqdm(loader, desc=f"Eval at {target_spacing}mm")):
        if i >= max_samples:
            break
            
        vols = batch["volume"].to(device)
        masks = batch["mask"].to(device)
        
        # We need to reshape the spatial dimensions for the model dynamically
        b, c, d, h, w = vols.shape
        model.spatial_shape = (d, h, w)
        # Update spectral projection spatial shape
        model.spectral.spatial_shape = (d, h, w)
        model.spectral.eigenfunctions = None # Force recomputation of basis for new shape
        
        with torch.no_grad():
            output = model(vols)
            
        pred = output["segmentation"]
        
        dsc = dice_score(pred, masks).item()
        hd = hausdorff_distance_95(pred, masks, voxel_spacing=(target_spacing, target_spacing, target_spacing)).item()
        
        all_dice.append(dsc)
        if np.isfinite(hd):
            all_hd95.append(hd)
            
    # Restore original transform
    setattr(dataset, "transform", original_transform)
    
    return {
        "dice": float(np.mean(all_dice)),
        "hd95": float(np.mean(all_hd95)) if all_hd95 else 0.0,
    }


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    
    resolutions = [float(r) for r in args.resolutions.split(",")]
    
    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Build model (we will dynamically update spatial_shape during eval)
    m = cfg["model"]
    model = IDOFNet(
        d_a=m["d_a"],
        d_v=m["d_v"],
        d_u=m["d_u"],
        num_eigenfunctions=m["num_eigenfunctions"],
        spatial_shape=tuple(m["spatial_shape"]),
        num_spectral_layers=m["num_spectral_layers"],
        ode_method=m["ode_method"],
    ).to(device)
    
    if Path(args.checkpoint).exists():
        load_checkpoint(args.checkpoint, model, device=device)
        print(f"Loaded checkpoint from {args.checkpoint}")
    else:
        print("Warning: Checkpoint not found, using random weights.")
        
    model.eval()
    
    # Use BraTS as a standard benchmark
    data_cfg = cfg["data"]
    dataset = BraTSDataset(
        root_dir=data_cfg["root_dir"],
        split="test",
        # Set target shape large enough that we can crop/pad after resampling if needed, 
        # or handle arbitrary shapes. IDOF-Net handles arbitrary spatial coords natively via RBF
        target_shape=None, 
        normalise=True
    )
    
    results = {}
    print("\nStarting Resolution Invariance Test...")
    for res in resolutions:
        metrics = evaluate_at_resolution(model, dataset, res, device, args.max_samples)
        results[f"{res}mm"] = metrics
        print(f"-> {res}mm | Dice: {metrics['dice']:.4f} | HD95: {metrics['hd95']:.4f}")
        
    # Save results
    save_path = Path(args.output_dir) / "resolution_invariance_results.json"
    with open(save_path, "w") as f:
        json.dump(results, f, indent=2)
        
    # Plot
    import matplotlib.pyplot as plt
    res_list = [float(k.replace("mm", "")) for k in results.keys()]
    dice_list = [v["dice"] for v in results.values()]
    
    plt.figure(figsize=(8, 5))
    plt.plot(res_list, dice_list, marker='o', linestyle='-', color='#4CAF50', linewidth=2)
    plt.ylim(0.0, 1.0)
    plt.xlabel("Voxel Spacing (mm)")
    plt.ylabel("Dice Score")
    plt.title("Resolution Invariance Performance")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(Path(args.output_dir) / "resolution_invariance_plot.png")
    
    print(f"\nResults and plot saved to {args.output_dir}")

if __name__ == "__main__":
    main()
