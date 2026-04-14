"""Operator Flow Visualization Script.

Extracts and visualizes the ODE trajectory of the operator flow in the
spectral domain, generating plots of the coefficient evolution over
pseudo-time and the corresponding spatial output maps.

Usage:
    python scripts/visualize_operator_flow.py \
        --config configs/brats_base.yaml \
        --checkpoint checkpoints/brats_base_best.pth
"""

from __future__ import annotations

import argparse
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
from idofnet.utils.io_utils import load_checkpoint, load_config
from idofnet.utils.visualization import plot_operator_flow_trajectory


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Operator Flow Visualization")
    parser.add_argument("--config", type=str, default="configs/brats_base.yaml")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/brats_base_best.pth")
    parser.add_argument("--output_dir", type=str, default="results/flow_viz")
    parser.add_argument("--num_samples", type=int, default=5)
    return parser.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    
    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Build model Let's ask it to return trajectory
    m = cfg["model"]
    model = IDOFNet(
        d_a=m["d_a"],
        d_v=m["d_v"],
        d_u=m["d_u"],
        num_eigenfunctions=m["num_eigenfunctions"],
        spatial_shape=tuple(m["spatial_shape"]),
        num_spectral_layers=m["num_spectral_layers"],
        ode_method=m["ode_method"],
        pseudo_time_T=m["pseudo_time_T"],
    ).to(device)
    
    if Path(args.checkpoint).exists():
        load_checkpoint(args.checkpoint, model, device=device)
        print(f"Loaded checkpoint from {args.checkpoint}")
    else:
        print("Warning: Checkpoint not found, using random weights.")
        
    model.eval()
    
    # Dataset
    data_cfg = cfg["data"]
    dataset = BraTSDataset(
        root_dir=data_cfg["root_dir"],
        split="test",
        target_shape=tuple(data_cfg["volume_size"]),
        normalise=True
    )
    
    loader = DataLoader(dataset, batch_size=1, shuffle=False)
    
    print(f"Generating visualizations for {args.num_samples} samples...")
    for i, batch in enumerate(tqdm(loader)):
        if i >= args.num_samples:
            break
            
        vols = batch["volume"].to(device)
        subj_id = batch["metadata"][0].get("subject_id", f"sample_{i}")
        
        # Forward pass with trajectory
        output = model(vols, return_trajectory=True)
        trajectory = output["trajectory"] # (T, B, K, d_v)
        
        # We only have one batch element
        traj_np = trajectory[:, 0, ...].cpu().numpy() # (T, K, d_v)
        
        # Plot full trajectory
        plot_operator_flow_trajectory(
            traj_np,
            mode_indices=list(range(10)),
            save_path=Path(args.output_dir) / f"{subj_id}_flow_trajectory.png",
            title=f"Operator Flow Trajectory - {subj_id}"
        )
        
        # Save spatial projection at different timesteps
        # We can reconstruct the spatial volume at t=0, t=T/2, t=T
        T_steps = traj_np.shape[0]
        step_indices = [0, T_steps // 2, T_steps - 1]
        
        for step_idx in step_indices:
            # v_hat at this timestep: (K, d_v)
            v_hat_t = trajectory[step_idx] # (B, K, d_v)
            
            # Inverse project
            v_t = model.spectral.inverse_project(v_hat_t) # (B, N, d_v)
            
            # Get logits
            logits_t = model.output_head(v_t)
            logits_t = logits_t.permute(0, 2, 1).reshape(1, model.d_u, *model.spatial_shape)
            prob_t = torch.sigmoid(logits_t)
            
            # Save raw probability map slice
            import matplotlib.pyplot as plt
            slice_idx = model.spatial_shape[0] // 2
            prob_slice = prob_t[0, 0, slice_idx].cpu().numpy()
            
            plt.figure(figsize=(5, 5))
            plt.imshow(prob_slice, cmap="magma")
            plt.colorbar()
            plt.title(f"State at step {step_idx}/{T_steps-1}")
            plt.axis("off")
            plt.tight_layout()
            plt.savefig(Path(args.output_dir) / f"{subj_id}_state_step{step_idx}.png")
            plt.close()

    print(f"\nVisualizations saved to {args.output_dir}")

if __name__ == "__main__":
    main()
