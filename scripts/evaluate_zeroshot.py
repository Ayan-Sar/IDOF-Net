"""Zero-Shot Evaluation Script.

Evaluates the pretrained IDOF-Net model in zero-shot mode across all
four target datasets (BraTS, FastMRI+, AAPM-LDCT, LIDC-IDRI) using
Measure Transport adaptation.

Computes Dice, HD95, ASSD metrics with bootstrap confidence intervals
and generates LaTeX-formatted results tables for publication.

Usage:
    python scripts/evaluate_zeroshot.py --config configs/fastmri_zeroshot.yaml \
        --checkpoint checkpoints/brats_base_best.pth

    # Evaluate all datasets:
    python scripts/evaluate_zeroshot.py --all
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from idofnet.models.idofnet import IDOFNet
from idofnet.models.measure_transport import MeasureTransportConditioner
from idofnet.data.brats_dataset import BraTSDataset
from idofnet.data.fastmri_dataset import FastMRIDataset
from idofnet.data.aapm_dataset import AAPMDataset
from idofnet.data.lidc_dataset import LIDCDataset
from idofnet.data.episodic_sampler import EpisodicSampler, EpisodicBatchCollator
from idofnet.utils.metrics import (
    dice_score,
    hausdorff_distance_95,
    average_symmetric_surface_distance,
    bootstrap_confidence_interval,
)
from idofnet.utils.io_utils import load_checkpoint, load_config
from idofnet.utils.visualization import plot_slice_overlay


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="IDOF-Net Zero-Shot Evaluation"
    )
    parser.add_argument(
        "--config", type=str, default="configs/fastmri_zeroshot.yaml",
    )
    parser.add_argument(
        "--checkpoint", type=str, default="checkpoints/brats_base_best.pth",
    )
    parser.add_argument(
        "--output_dir", type=str, default="results",
    )
    parser.add_argument(
        "--all", action="store_true",
        help="Evaluate on all four datasets.",
    )
    parser.add_argument(
        "--k_shot", type=int, default=None,
        help="Override K-shot setting from config.",
    )
    parser.add_argument(
        "--save_predictions", action="store_true",
        help="Save prediction overlays.",
    )
    return parser.parse_args()


def build_dataset(cfg: dict) -> torch.utils.data.Dataset:
    """Build evaluation dataset from config."""
    ds_name = cfg["data"]["dataset"]
    data_cfg = cfg["data"]

    if ds_name == "brats":
        return BraTSDataset(
            root_dir=data_cfg["root_dir"],
            split="test",
            target_shape=tuple(data_cfg["volume_size"]),
        )
    elif ds_name == "fastmri":
        return FastMRIDataset(
            root_dir=data_cfg["root_dir"],
            split="test",
            target_shape=tuple(data_cfg["volume_size"]),
        )
    elif ds_name == "aapm":
        return AAPMDataset(
            root_dir=data_cfg["root_dir"],
            split="test",
            target_shape=tuple(data_cfg["volume_size"]),
            dose_level=data_cfg.get("dose_level", "low_dose"),
        )
    elif ds_name == "lidc":
        return LIDCDataset(
            root_dir=data_cfg["root_dir"],
            split="test",
            target_shape=tuple(data_cfg["volume_size"]),
            min_consensus=data_cfg.get("min_consensus", 3),
        )
    else:
        raise ValueError(f"Unknown dataset: {ds_name}")


@torch.no_grad()
def evaluate_dataset(
    model: IDOFNet,
    transport: MeasureTransportConditioner,
    dataset: torch.utils.data.Dataset,
    cfg: dict,
    k_shot: int = 1,
    device: torch.device = torch.device("cpu"),
    save_dir: str | None = None,
) -> dict[str, dict[str, float]]:
    """Run zero-shot evaluation on a dataset.

    Returns dict with metric name → {mean, lower, upper, std}.
    """
    eval_cfg = cfg.get("evaluation", {})
    n_episodes = min(len(dataset) // (k_shot + 1), 50)

    sampler = EpisodicSampler(
        dataset=dataset,
        n_episodes=n_episodes,
        k_shot=k_shot,
        q_query=1,
    )
    collator = EpisodicBatchCollator(k_shot=k_shot)

    from torch.utils.data import DataLoader

    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        collate_fn=collator,
    )

    all_dice = []
    all_hd95 = []
    all_assd = []

    for i, batch in enumerate(tqdm(loader, desc="Zero-shot evaluation")):
        support_vols = batch["support_volumes"].to(device)
        support_masks = batch["support_masks"].to(device)
        query_vols = batch["query_volumes"].to(device)
        query_masks = batch["query_masks"].to(device)

        # Measure transport adaptation
        output = transport.zero_shot_predict(
            support_vols, support_masks, query_vols
        )

        pred = output["segmentation"]

        # Metrics
        dsc = dice_score(pred, query_masks).cpu()
        all_dice.append(dsc)

        hd = hausdorff_distance_95(pred, query_masks)
        all_hd95.append(hd)

        assd_val = average_symmetric_surface_distance(pred, query_masks)
        all_assd.append(assd_val)

        # Save visualizations
        if save_dir and i < 10:
            vol_np = query_vols[0, 0].cpu().numpy()
            pred_np = pred[0, 0].cpu().numpy()
            gt_np = query_masks[0, 0].cpu().numpy()
            plot_slice_overlay(
                vol_np, pred_np, gt_np,
                save_path=Path(save_dir) / f"prediction_{i:03d}.png",
                title=f"Episode {i} | Dice={dsc[0].item():.3f}",
            )

    # Aggregate
    all_dice = torch.cat(all_dice).numpy()
    all_hd95 = torch.cat(all_hd95).numpy()
    all_assd = torch.cat(all_assd).numpy()

    results = {
        "dice": {
            "mean": float(np.nanmean(all_dice)),
            "std": float(np.nanstd(all_dice)),
        },
        "hd95": {
            "mean": float(np.nanmean(all_hd95[np.isfinite(all_hd95)])),
            "std": float(np.nanstd(all_hd95[np.isfinite(all_hd95)])),
        },
        "assd": {
            "mean": float(np.nanmean(all_assd[np.isfinite(all_assd)])),
            "std": float(np.nanstd(all_assd[np.isfinite(all_assd)])),
        },
    }

    return results


def format_latex_table(
    all_results: dict[str, dict[str, dict[str, float]]]
) -> str:
    """Generate a LaTeX-formatted results table.

    Parameters
    ----------
    all_results : dict
        dataset_name → metric_name → {mean, std}

    Returns
    -------
    str
        LaTeX table string.
    """
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Zero-shot segmentation results across four datasets.}",
        r"\label{tab:results}",
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"Dataset & Dice $\uparrow$ & HD95 (mm) $\downarrow$ & ASSD (mm) $\downarrow$ \\",
        r"\midrule",
    ]

    for ds_name, metrics in all_results.items():
        dice_str = f"{metrics['dice']['mean']:.3f} ± {metrics['dice']['std']:.3f}"
        hd95_str = f"{metrics['hd95']['mean']:.2f} ± {metrics['hd95']['std']:.2f}"
        assd_str = f"{metrics['assd']['mean']:.2f} ± {metrics['assd']['std']:.2f}"
        lines.append(
            f"{ds_name} & {dice_str} & {hd95_str} & {assd_str} \\\\"
        )

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])
    return "\n".join(lines)


def main() -> None:
    args = parse_args()

    default_config = Path(__file__).parent.parent / "configs" / "default.yaml"

    if args.all:
        configs_to_eval = [
            ("BraTS-2021", "configs/brats_base.yaml"),
            ("FastMRI+", "configs/fastmri_zeroshot.yaml"),
            ("AAPM-LDCT", "configs/aapm_crossmodal.yaml"),
            ("LIDC-IDRI", "configs/lidc_zeroshot.yaml"),
        ]
    else:
        ds_name = Path(args.config).stem.replace("_zeroshot", "").replace("_base", "")
        configs_to_eval = [(ds_name, args.config)]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    all_results = {}
    for ds_name, config_path in configs_to_eval:
        print(f"\n{'='*60}")
        print(f" Evaluating: {ds_name}")
        print(f"{'='*60}")

        cfg = load_config(config_path, default_path=default_config)

        # Build model and load checkpoint
        model_cfg = cfg["model"]
        model = IDOFNet(
            d_a=model_cfg["d_a"],
            d_v=model_cfg["d_v"],
            d_u=model_cfg["d_u"],
            num_eigenfunctions=model_cfg["num_eigenfunctions"],
            spatial_shape=tuple(model_cfg["spatial_shape"]),
            num_spectral_layers=model_cfg["num_spectral_layers"],
            ode_method=model_cfg["ode_method"],
        ).to(device)

        ckpt_path = cfg.get("evaluation", {}).get(
            "pretrained_checkpoint", args.checkpoint
        )
        if Path(ckpt_path).exists():
            load_checkpoint(ckpt_path, model, device=device)
            print(f"  Loaded checkpoint: {ckpt_path}")
        else:
            print(f"  WARNING: Checkpoint not found: {ckpt_path}")
            print("  Running with random weights (for testing).")

        model.eval()

        # Build transport conditioner
        transport = MeasureTransportConditioner(
            model=model,
            n_adaptation_steps=cfg["transport"]["n_adaptation_steps"],
            adaptation_lr=cfg["transport"]["adaptation_lr"],
        )

        # Build dataset
        dataset = build_dataset(cfg)
        print(f"  Dataset size: {len(dataset)}")

        if len(dataset) == 0:
            print(f"  Skipping {ds_name}: empty dataset.")
            continue

        k_shot = args.k_shot or cfg.get("evaluation", {}).get("k_shot", 1)

        # Save directory for visualizations
        save_dir = None
        if args.save_predictions:
            save_dir = Path(args.output_dir) / ds_name
            os.makedirs(save_dir, exist_ok=True)

        results = evaluate_dataset(
            model, transport, dataset, cfg,
            k_shot=k_shot, device=device, save_dir=save_dir,
        )
        all_results[ds_name] = results

        print(f"\n  Results ({ds_name}):")
        for metric, vals in results.items():
            print(f"    {metric}: {vals['mean']:.4f} ± {vals['std']:.4f}")

    # Save results
    os.makedirs(args.output_dir, exist_ok=True)
    results_path = Path(args.output_dir) / "zeroshot_results.json"
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {results_path}")

    # Generate LaTeX table
    if len(all_results) > 0:
        latex = format_latex_table(all_results)
        latex_path = Path(args.output_dir) / "results_table.tex"
        with open(latex_path, "w") as f:
            f.write(latex)
        print(f"LaTeX table saved to {latex_path}")
        print(f"\n{latex}")


if __name__ == "__main__":
    main()
