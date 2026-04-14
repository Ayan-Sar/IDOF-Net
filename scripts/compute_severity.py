"""Severity Scoring Script.

Runs the operator spectrum severity scoring pipeline on a dataset,
computing severity scores from the eigenvalue decomposition of the
learned kernel and correlating with clinical ground-truth labels.

Usage:
    python scripts/compute_severity.py \
        --config configs/lidc_zeroshot.yaml \
        --checkpoint checkpoints/brats_base_best.pth \
        --output_dir results/severity
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from idofnet.models.idofnet import IDOFNet
from idofnet.models.measure_transport import MeasureTransportConditioner
from idofnet.models.severity_scorer import OperatorSpectrumSeverityScorer
from idofnet.utils.io_utils import load_checkpoint, load_config
from idofnet.utils.metrics import compute_auc
from idofnet.utils.visualization import (
    plot_eigenvalue_spectrum,
    plot_severity_heatmap,
    plot_slice_overlay,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="IDOF-Net Severity Scoring via Operator Spectrum"
    )
    parser.add_argument(
        "--config", type=str, default="configs/lidc_zeroshot.yaml"
    )
    parser.add_argument(
        "--checkpoint", type=str,
        default="checkpoints/brats_base_best.pth"
    )
    parser.add_argument(
        "--output_dir", type=str, default="results/severity"
    )
    parser.add_argument(
        "--k_shot", type=int, default=1,
        help="Support set size for adaptation."
    )
    parser.add_argument(
        "--max_subjects", type=int, default=100,
        help="Maximum subjects to evaluate."
    )
    return parser.parse_args()


@torch.no_grad()
def compute_severity_batch(
    model: IDOFNet,
    scorer: OperatorSpectrumSeverityScorer,
    transport: MeasureTransportConditioner,
    support_images: Tensor,
    support_masks: Tensor,
    query_images: Tensor,
    device: torch.device,
) -> dict[str, Tensor]:
    """Run full severity scoring pipeline for one episode.

    Returns
    -------
    dict with 'severity', 'segmentation', 'eigenvalue_magnitudes',
    'per_mode' contributions.
    """
    # Adapt model to support set
    adapted_model, energy_traj = transport.adapt(
        support_images, support_masks, return_trajectory=True
    )
    adapted_model.eval()

    # Forward pass with spectral output
    with torch.no_grad():
        output = adapted_model(
            query_images,
            return_spectral=True,
        )

    pred_mask = output["segmentation"]
    spectral_coeffs = output.get("spectral_coefficients")
    eigenvalues = output.get("eigenvalues")

    # Extract kernel spectral weights for eigenvalue analysis
    spectral_weights = adapted_model.extract_spectral_eigenvalues().to(device)

    severity_output: dict[str, Tensor] = {
        "segmentation": pred_mask,
        "energy_trajectory": torch.tensor(energy_traj or []),
    }

    if spectral_coeffs is not None:
        # Use predicted mask as ROI
        eigenfuncs = adapted_model.spectral.eigenfunctions

        score_dict = scorer(
            spectral_weights=spectral_weights,
            spectral_coefficients=spectral_coeffs,
            roi_mask=pred_mask,
            eigenfunctions=eigenfuncs,
            return_per_mode=True,
        )
        severity_output.update(score_dict)

    return severity_output


def main() -> None:
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    default_config = Path(__file__).parent.parent / "configs" / "default.yaml"
    cfg = load_config(args.config, default_path=default_config)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Build model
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

    # Load checkpoint
    ckpt_path = cfg.get("evaluation", {}).get(
        "pretrained_checkpoint", args.checkpoint
    )
    if Path(ckpt_path).exists():
        load_checkpoint(ckpt_path, model, device=device)
        print(f"Loaded checkpoint: {ckpt_path}")
    else:
        print(f"Warning: Checkpoint not found at {ckpt_path}. Using random weights.")

    model.eval()

    # Build severity scorer
    scorer = OperatorSpectrumSeverityScorer(
        num_eigenfunctions=m["num_eigenfunctions"],
        d_v=m["d_v"],
        learnable_weights=cfg["severity"]["learnable_weights"],
        temperature=cfg["severity"]["temperature"],
    ).to(device)

    # Build measure transport conditioner
    transport = MeasureTransportConditioner(
        model=model,
        n_adaptation_steps=cfg["transport"]["n_adaptation_steps"],
        adaptation_lr=cfg["transport"]["adaptation_lr"],
        regularization_lambda=cfg["transport"]["regularization_lambda"],
    )

    # Build dataset
    from scripts.evaluate_zeroshot import build_dataset
    from idofnet.data.episodic_sampler import EpisodicSampler, EpisodicBatchCollator
    from torch.utils.data import DataLoader

    dataset = build_dataset(cfg)
    n_eval = min(len(dataset), args.max_subjects)
    print(f"Evaluating {n_eval} episodes...")

    sampler = EpisodicSampler(
        dataset=dataset,
        n_episodes=n_eval,
        k_shot=args.k_shot,
        q_query=1,
    )
    collator = EpisodicBatchCollator(k_shot=args.k_shot)
    loader = DataLoader(dataset, batch_sampler=sampler, collate_fn=collator)

    all_severities: list[float] = []
    all_per_mode: list[np.ndarray] = []
    all_eigenvalues: list[np.ndarray] = []
    sample_ids: list[str] = []

    for batch_idx, batch in enumerate(tqdm(loader, desc="Computing severity")):
        support_vols = batch["support_volumes"].to(device)
        support_masks = batch["support_masks"].to(device)
        query_vols = batch["query_volumes"].to(device)

        try:
            out = compute_severity_batch(
                model, scorer, transport,
                support_vols, support_masks, query_vols, device
            )
        except Exception as e:
            print(f"  Skipping episode {batch_idx}: {e}")
            continue

        if "severity" in out:
            sev = out["severity"].cpu().numpy()
            all_severities.extend(sev.tolist())
        if "per_mode" in out:
            all_per_mode.append(out["per_mode"].cpu().numpy())
        if "eigenvalue_magnitudes" in out:
            all_eigenvalues.append(out["eigenvalue_magnitudes"].cpu().numpy())

        sample_ids.append(
            batch.get("query_metadata", [{}])[0].get("subject_id", f"ep_{batch_idx}")
        )

        # Save sample visualization
        if batch_idx < 5:
            seg_np = out["segmentation"][0, 0].cpu().numpy()
            vol_np = query_vols[0, 0].cpu().numpy()
            sev_score = all_severities[-1] if all_severities else 0.0
            plot_slice_overlay(
                vol_np, seg_np,
                save_path=Path(args.output_dir) / f"severity_sample_{batch_idx:03d}.png",
                title=f"Subject: {sample_ids[-1]} | Severity: {sev_score:.4f}",
            )

    # Save combined results
    results = {
        "severity_scores": all_severities,
        "sample_ids": sample_ids,
        "mean_severity": float(np.mean(all_severities)) if all_severities else None,
        "std_severity": float(np.std(all_severities)) if all_severities else None,
    }
    with open(Path(args.output_dir) / "severity_results.json", "w") as f:
        json.dump(results, f, indent=2)

    # Plot eigenvalue spectrum
    if all_eigenvalues:
        eigen_avg = np.stack(all_eigenvalues).mean(axis=0)
        plot_eigenvalue_spectrum(
            eigenvalues=eigen_avg,
            save_path=Path(args.output_dir) / "eigenvalue_spectrum.png",
            title="Mean Operator Eigenvalue Spectrum",
        )

    # Plot severity heatmap
    if all_per_mode:
        per_mode_arr = np.concatenate(all_per_mode, axis=0)
        plot_severity_heatmap(
            per_mode_contributions=per_mode_arr[:20],
            sample_labels=sample_ids[:20],
            save_path=Path(args.output_dir) / "severity_heatmap.png",
        )

    print(f"\n--- Severity Scoring Results ---")
    print(f"Subjects evaluated: {len(all_severities)}")
    if all_severities:
        print(f"Mean severity: {np.mean(all_severities):.4f} ± {np.std(all_severities):.4f}")
        print(f"Min / Max: {np.min(all_severities):.4f} / {np.max(all_severities):.4f}")
    print(f"Results saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
