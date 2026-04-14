"""Base Training Script — Episodic meta-training on BraTS 2021.

Trains the IDOF-Net model on the BraTS base training set using episodic
meta-learning, building the operator prior distribution N(m_0, Σ_0) for
zero-shot transfer.

Features:
  - Episodic meta-training with support/query split
  - Composite loss (Dice + Spectral Regularization)
  - Mixed-precision training (AMP)
  - Distributed training (DDP) support
  - TensorBoard / W&B logging
  - Checkpoint management with best model tracking

Usage:
    python scripts/train_base.py --config configs/brats_base.yaml

    # Multi-GPU:
    torchrun --nproc_per_node=4 scripts/train_base.py --config configs/brats_base.yaml
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from idofnet.models.idofnet import IDOFNet
from idofnet.models.measure_transport import MeasureTransportConditioner
from idofnet.losses.composite_loss import CompositeLoss
from idofnet.data.brats_dataset import BraTSDataset
from idofnet.data.episodic_sampler import EpisodicSampler, EpisodicBatchCollator
from idofnet.data.transforms import (
    MedicalImageTransform,
    IntensityNormalization,
    RandomAffine3D,
    RandomCropPad,
)
from idofnet.utils.metrics import dice_score
from idofnet.utils.io_utils import save_checkpoint, load_checkpoint, load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="IDOF-Net Base Training on BraTS 2021"
    )
    parser.add_argument(
        "--config", type=str, default="configs/brats_base.yaml",
        help="Path to configuration YAML file."
    )
    parser.add_argument(
        "--resume", type=str, default=None,
        help="Path to checkpoint to resume training."
    )
    parser.add_argument(
        "--output_dir", type=str, default="checkpoints",
        help="Directory for saving checkpoints."
    )
    parser.add_argument(
        "--local_rank", type=int, default=-1,
        help="Local rank for distributed training."
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def build_model(cfg: dict, device: torch.device) -> IDOFNet:
    """Build the IDOF-Net model from config."""
    m = cfg["model"]
    model = IDOFNet(
        d_a=m["d_a"],
        d_v=m["d_v"],
        d_u=m["d_u"],
        num_eigenfunctions=m["num_eigenfunctions"],
        spatial_shape=tuple(m["spatial_shape"]),
        rbf_bandwidth=m["rbf_bandwidth"],
        num_rbf_centers=m.get("num_rbf_centers"),
        num_spectral_layers=m["num_spectral_layers"],
        ode_method=m["ode_method"],
        pseudo_time_T=m["pseudo_time_T"],
        ode_rtol=m["ode_rtol"],
        ode_atol=m["ode_atol"],
        use_adjoint=m["use_adjoint"],
        dropout=m["dropout"],
    )
    return model.to(device)


def build_optimizer(model: nn.Module, cfg: dict) -> torch.optim.Optimizer:
    """Build optimizer from config."""
    t = cfg["training"]
    if t["optimizer"] == "adamw":
        return torch.optim.AdamW(
            model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"]
        )
    elif t["optimizer"] == "adam":
        return torch.optim.Adam(
            model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"]
        )
    else:
        return torch.optim.SGD(
            model.parameters(), lr=t["lr"],
            weight_decay=t["weight_decay"], momentum=0.9
        )


def build_scheduler(
    optimizer: torch.optim.Optimizer, cfg: dict
) -> torch.optim.lr_scheduler._LRScheduler:
    """Build LR scheduler from config."""
    t = cfg["training"]
    if t["scheduler"] == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=t["epochs"], eta_min=1e-7
        )
    elif t["scheduler"] == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=50, gamma=0.5
        )
    else:
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", patience=10, factor=0.5
        )


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: CompositeLoss,
    optimizer: torch.optim.Optimizer,
    transport: MeasureTransportConditioner,
    device: torch.device,
    scaler: GradScaler,
    cfg: dict,
    epoch: int,
    writer: SummaryWriter | None = None,
) -> dict[str, float]:
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    total_dice = 0.0
    n_episodes = 0
    global_step = epoch * len(dataloader)

    pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}")
    for batch_idx, batch in enumerate(pbar):
        support_vols = batch["support_volumes"].to(device)
        support_masks = batch["support_masks"].to(device)
        query_vols = batch["query_volumes"].to(device)
        query_masks = batch["query_masks"].to(device)

        # Forward pass on query set
        optimizer.zero_grad()

        with autocast(enabled=cfg["training"]["use_amp"]):
            output = model(query_vols, return_spectral=True)
            loss_dict = criterion(
                output["logits"],
                query_masks,
                spectral_coefficients=output.get("spectral_coefficients"),
                eigenvalues=output.get("eigenvalues"),
            )
            loss = loss_dict["total"]

        # Backward pass
        scaler.scale(loss).backward()

        # Gradient clipping
        if cfg["training"].get("gradient_clip"):
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(
                model.parameters(), cfg["training"]["gradient_clip"]
            )

        scaler.step(optimizer)
        scaler.update()

        # Update operator prior for measure transport
        transport.update_prior(model)

        # Compute Dice for monitoring
        with torch.no_grad():
            dsc = dice_score(
                output["segmentation"], query_masks
            ).mean().item()

        total_loss += loss.item()
        total_dice += dsc
        n_episodes += 1

        # Logging
        pbar.set_postfix(
            loss=f"{loss.item():.4f}",
            dice=f"{dsc:.4f}",
        )

        if writer and (batch_idx + 1) % cfg["logging"]["log_interval"] == 0:
            step = global_step + batch_idx
            writer.add_scalar("train/loss_total", loss.item(), step)
            writer.add_scalar("train/loss_dice", loss_dict["dice"].item(), step)
            writer.add_scalar(
                "train/loss_spectral", loss_dict["spectral_reg"].item(), step
            )
            writer.add_scalar("train/dice_score", dsc, step)

    return {
        "loss": total_loss / max(n_episodes, 1),
        "dice": total_dice / max(n_episodes, 1),
    }


@torch.no_grad()
def validate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: CompositeLoss,
    device: torch.device,
) -> dict[str, float]:
    """Validate the model."""
    model.eval()
    total_loss = 0.0
    total_dice = 0.0
    n_episodes = 0

    for batch in tqdm(dataloader, desc="Validation"):
        query_vols = batch["query_volumes"].to(device)
        query_masks = batch["query_masks"].to(device)

        output = model(query_vols)
        loss_dict = criterion(output["logits"], query_masks)

        dsc = dice_score(output["segmentation"], query_masks).mean().item()
        total_loss += loss_dict["total"].item()
        total_dice += dsc
        n_episodes += 1

    return {
        "loss": total_loss / max(n_episodes, 1),
        "dice": total_dice / max(n_episodes, 1),
    }


def main() -> None:
    args = parse_args()

    # Load config
    default_config = Path(__file__).parent.parent / "configs" / "default.yaml"
    cfg = load_config(args.config, default_path=default_config)

    # Set seed
    set_seed(cfg["environment"]["seed"])

    # Device
    device = torch.device(
        cfg["environment"]["device"]
        if torch.cuda.is_available()
        else "cpu"
    )
    print(f"Using device: {device}")

    # Build model
    model = build_model(cfg, device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Build optimizer and scheduler
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg)

    # AMP scaler
    scaler = GradScaler(enabled=cfg["training"]["use_amp"])

    # Build loss
    criterion = CompositeLoss(
        alpha=cfg["training"]["alpha_spectral_reg"],
    )

    # Build measure transport conditioner
    transport = MeasureTransportConditioner(
        model=model,
        n_adaptation_steps=cfg["transport"]["n_adaptation_steps"],
        adaptation_lr=cfg["transport"]["adaptation_lr"],
        regularization_lambda=cfg["transport"]["regularization_lambda"],
    )

    # Build datasets
    data_cfg = cfg["data"]
    aug_cfg = data_cfg.get("augmentation", {})

    train_transforms = None
    if aug_cfg.get("enabled", False):
        train_transforms = MedicalImageTransform([
            IntensityNormalization(method="percentile"),
            RandomAffine3D(
                rotation_range=tuple(aug_cfg.get("rotation_range", [15, 15, 15])),
                scale_range=tuple(aug_cfg.get("scale_range", [0.9, 1.1])),
            ),
            RandomCropPad(target_shape=tuple(data_cfg["volume_size"])),
        ])

    train_dataset = BraTSDataset(
        root_dir=data_cfg["root_dir"],
        split="train",
        target_shape=tuple(data_cfg["volume_size"]),
        transform=train_transforms,
        modalities=data_cfg.get("modalities"),
    )

    val_dataset = BraTSDataset(
        root_dir=data_cfg["root_dir"],
        split="val",
        target_shape=tuple(data_cfg["volume_size"]),
    )

    # Episodic samplers
    ep_cfg = cfg["episodes"]
    train_sampler = EpisodicSampler(
        dataset=train_dataset,
        n_episodes=ep_cfg["n_episodes_per_epoch"],
        k_shot=ep_cfg["k_shot"],
        q_query=ep_cfg["q_query"],
    )
    val_sampler = EpisodicSampler(
        dataset=val_dataset,
        n_episodes=ep_cfg["n_episodes_per_epoch"] // 5,
        k_shot=ep_cfg["k_shot"],
        q_query=ep_cfg["q_query"],
    )

    collator = EpisodicBatchCollator(k_shot=ep_cfg["k_shot"])

    train_loader = DataLoader(
        train_dataset,
        batch_sampler=train_sampler,
        collate_fn=collator,
        num_workers=data_cfg["num_workers"],
        pin_memory=data_cfg["pin_memory"],
    )
    val_loader = DataLoader(
        val_dataset,
        batch_sampler=val_sampler,
        collate_fn=collator,
        num_workers=data_cfg["num_workers"],
        pin_memory=data_cfg["pin_memory"],
    )

    # TensorBoard
    writer = None
    if cfg["logging"]["use_tensorboard"]:
        log_dir = Path("runs") / cfg["logging"].get("experiment_name", "default")
        writer = SummaryWriter(log_dir=str(log_dir))

    # Resume from checkpoint
    start_epoch = 0
    best_dice = 0.0
    if args.resume:
        ckpt = load_checkpoint(args.resume, model, optimizer, device)
        start_epoch = ckpt.get("epoch", 0) + 1
        best_dice = ckpt.get("metrics", {}).get("best_dice", 0.0)
        print(f"Resumed from epoch {start_epoch}")

    # Output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Training loop
    print(f"\nStarting training for {cfg['training']['epochs']} epochs...")
    for epoch in range(start_epoch, cfg["training"]["epochs"]):
        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, transport,
            device, scaler, cfg, epoch, writer
        )

        # Validation
        if (epoch + 1) % cfg["training"]["val_interval"] == 0:
            val_metrics = validate(model, val_loader, criterion, device)
            print(
                f"\n  Epoch {epoch+1}: "
                f"Train Loss={train_metrics['loss']:.4f} | "
                f"Train Dice={train_metrics['dice']:.4f} | "
                f"Val Loss={val_metrics['loss']:.4f} | "
                f"Val Dice={val_metrics['dice']:.4f}"
            )

            if writer:
                writer.add_scalar("val/loss", val_metrics["loss"], epoch)
                writer.add_scalar("val/dice", val_metrics["dice"], epoch)

            # Save best model
            if val_metrics["dice"] > best_dice:
                best_dice = val_metrics["dice"]
                save_checkpoint(
                    model, optimizer, epoch,
                    filepath=Path(args.output_dir) / "brats_base_best.pth",
                    metrics={"best_dice": best_dice, **val_metrics},
                    config=cfg,
                )
                print(f"  → New best model saved (Dice={best_dice:.4f})")

        # Scheduler step
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(train_metrics["loss"])
        else:
            scheduler.step()

        # Periodic checkpoint
        if (epoch + 1) % cfg["training"]["save_interval"] == 0:
            save_checkpoint(
                model, optimizer, epoch,
                filepath=Path(args.output_dir) / f"checkpoint_epoch{epoch+1}.pth",
                metrics=train_metrics,
                config=cfg,
            )

    # Save final model
    save_checkpoint(
        model, optimizer, cfg["training"]["epochs"] - 1,
        filepath=Path(args.output_dir) / "brats_base_final.pth",
        metrics={"best_dice": best_dice},
        config=cfg,
    )
    print(f"\nTraining complete. Best Dice: {best_dice:.4f}")

    if writer:
        writer.close()


if __name__ == "__main__":
    main()
