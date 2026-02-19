#!/usr/bin/env python3
"""
SimCLR Self-Supervised Pretraining for AutoScanAI
===================================================

Trains a ResNet18 encoder using SimCLR contrastive learning on ~74K
unlabeled brain MRI images. The learned encoder captures domain-specific
visual representations (tissue texture, ventricle shapes, tumor margins)
without requiring any labels.

Output:
    models/ssl_simclr_encoder.pth

Usage:
    python scripts/pretrain_contrastive.py

Author: AutoScanAI Team
"""

import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, UnidentifiedImageError
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from model_factory import get_model
from transforms_config import (
    NORMALIZE_MEAN_GRAY,
    NORMALIZE_STD_GRAY,
    RandomGaussianNoise,
)

# =============================================================================
# HYPERPARAMETERS
# =============================================================================

EPOCHS = 50
BATCH_SIZE = 256
LR = 3e-4
WEIGHT_DECAY = 1e-4
NT_XENT_TEMPERATURE = 0.5
WARMUP_EPOCHS = 5
IMG_SIZE = 224
BACKBONE = "resnet18"
PROJ_DIM = 128
PROJ_HIDDEN = 256
NUM_WORKERS = 4
SEED = 42

# Data directories (labels ignored — all images used as unlabeled)
DATA_DIRS = [
    ROOT / "data" / "Training",
    ROOT / "data" / "maxwell_brain_tumor" / "multi_class_dataset",
    ROOT / "data" / "mixed_brain_tumor_dataset" / "image",
    ROOT / "data" / "kaggle_external",
    ROOT / "data" / "kaggle_downloads",
    ROOT / "data" / "abouali_brain_tumor",
    ROOT / "data" / "diverse_training" / "train",
]


# =============================================================================
# SIMCLR AUGMENTATION
# =============================================================================

class SimCLRAugmentation:
    """Generate two randomly augmented views of the same image.

    Uses medical-specific augmentations: aggressive crops, blur, noise,
    intensity jitter to create hard positive pairs for contrastive learning.
    """

    def __init__(self, img_size=224):
        self.transform = T.Compose([
            T.Grayscale(1),
            T.RandomResizedCrop(img_size, scale=(0.6, 1.0)),
            T.RandomHorizontalFlip(0.5),
            T.RandomVerticalFlip(0.2),
            T.RandomRotation(30),
            T.RandomApply(
                [T.GaussianBlur(kernel_size=7, sigma=(0.1, 2.0))], p=0.5
            ),
            T.RandomApply(
                [T.ColorJitter(brightness=0.4, contrast=0.4)], p=0.8
            ),
            T.ToTensor(),
            RandomGaussianNoise(p=0.3, std=0.08),
            T.Normalize(NORMALIZE_MEAN_GRAY, NORMALIZE_STD_GRAY),
        ])

    def __call__(self, img):
        return self.transform(img), self.transform(img)


# =============================================================================
# UNLABELED DATASET
# =============================================================================

class UnlabeledBrainMRIDataset(Dataset):
    """Collects all JPG/PNG images recursively from multiple directories.

    Labels are ignored — every image is treated as an unlabeled sample.
    """

    VALID_EXTS = {".jpg", ".jpeg", ".png"}

    def __init__(self, data_dirs, transform):
        self.transform = transform
        self.paths = []
        for d in data_dirs:
            d = Path(d)
            if not d.exists():
                continue
            for p in d.rglob("*"):
                if p.suffix.lower() in self.VALID_EXTS:
                    self.paths.append(p)
        self.paths.sort()  # deterministic order

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        try:
            img = Image.open(self.paths[i]).convert("L")
        except (UnidentifiedImageError, OSError):
            # Skip corrupted images — return next valid one
            return self.__getitem__((i + 1) % len(self))
        view1, view2 = self.transform(img)
        return view1, view2


# =============================================================================
# ENCODER + PROJECTION HEAD
# =============================================================================

def create_ssl_encoder(backbone="resnet18"):
    """Create encoder compatible with downstream DiverseModel loading.

    Uses model_factory.get_model() so conv1/layer structure matches exactly.
    Replaces FC with Identity to output 512-d features.
    """
    model = get_model(num_classes=4, backbone=backbone, in_channels=1)
    model.fc = nn.Identity()
    return model


class ProjectionHead(nn.Module):
    """2-layer MLP projection head for SimCLR."""

    def __init__(self, in_dim=512, hidden_dim=256, out_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        return self.net(x)


# =============================================================================
# NT-XENT LOSS
# =============================================================================

class NTXentLoss(nn.Module):
    """Normalized Temperature-scaled Cross-Entropy Loss (SimCLR).

    For a batch of B pairs, creates 2B embeddings. Each positive pair
    (z1[i], z2[i]) is contrasted against 2(B-1) negatives.
    """

    def __init__(self, temperature=0.5):
        super().__init__()
        self.temperature = temperature

    def forward(self, z1, z2):
        B = z1.shape[0]
        device = z1.device

        # L2 normalize
        z1 = F.normalize(z1, dim=1)
        z2 = F.normalize(z2, dim=1)

        # Concatenate: [z1_0, ..., z1_B-1, z2_0, ..., z2_B-1]
        z = torch.cat([z1, z2], dim=0)  # (2B, D)

        # Cosine similarity matrix
        sim = torch.mm(z, z.t()) / self.temperature  # (2B, 2B)

        # Mask out self-similarity (diagonal)
        mask = torch.eye(2 * B, device=device, dtype=torch.bool)
        sim.masked_fill_(mask, -1e9)

        # Positive pairs: (i, i+B) and (i+B, i)
        pos_idx_1 = torch.arange(B, device=device)
        pos_idx_2 = torch.arange(B, 2 * B, device=device)

        # For the first B rows, positive is at column i+B
        # For the last B rows, positive is at column i
        labels = torch.cat([pos_idx_2, pos_idx_1], dim=0)  # (2B,)

        loss = F.cross_entropy(sim, labels)
        return loss


# =============================================================================
# LEARNING RATE SCHEDULER WITH WARMUP
# =============================================================================

def get_lr_schedule(optimizer, warmup_epochs, total_epochs, steps_per_epoch):
    """Linear warmup + cosine decay scheduler."""

    def lr_lambda(step):
        warmup_steps = warmup_epochs * steps_per_epoch
        total_steps = total_epochs * steps_per_epoch
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# =============================================================================
# MAIN
# =============================================================================

def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 60)
    print("SIMCLR SELF-SUPERVISED PRETRAINING")
    print("=" * 60)
    print(f"  Device       : {device}")
    print(f"  Backbone     : {BACKBONE}")
    print(f"  Epochs       : {EPOCHS}")
    print(f"  Batch size   : {BATCH_SIZE}")
    print(f"  Learning rate: {LR}")
    print(f"  Temperature  : {NT_XENT_TEMPERATURE}")
    print(f"  Proj dim     : {PROJ_DIM}")
    print(f"  Warmup epochs: {WARMUP_EPOCHS}")

    # 1. Create dataset
    print("\nCollecting images...")
    augmentation = SimCLRAugmentation(IMG_SIZE)
    dataset = UnlabeledBrainMRIDataset(DATA_DIRS, augmentation)
    print(f"  Total images: {len(dataset)}")

    if len(dataset) == 0:
        print("ERROR: No images found. Check DATA_DIRS.")
        sys.exit(1)

    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        drop_last=True,
    )
    steps_per_epoch = len(dataloader)
    print(f"  Batches/epoch: {steps_per_epoch}")

    # 2. Create model
    encoder = create_ssl_encoder(BACKBONE).to(device)
    proj_head = ProjectionHead(
        in_dim=512, hidden_dim=PROJ_HIDDEN, out_dim=PROJ_DIM
    ).to(device)

    enc_params = sum(p.numel() for p in encoder.parameters())
    proj_params = sum(p.numel() for p in proj_head.parameters())
    print(f"  Encoder params : {enc_params:,}")
    print(f"  ProjHead params: {proj_params:,}")

    # 3. Optimizer + scheduler
    params = list(encoder.parameters()) + list(proj_head.parameters())
    optimizer = torch.optim.Adam(params, lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = get_lr_schedule(optimizer, WARMUP_EPOCHS, EPOCHS, steps_per_epoch)

    criterion = NTXentLoss(temperature=NT_XENT_TEMPERATURE).to(device)

    # 4. Training loop
    print(f"\n{'=' * 60}")
    print("TRAINING")
    print(f"{'=' * 60}")

    loss_history = []
    best_loss = float("inf")
    start_time = time.time()

    for epoch in range(EPOCHS):
        encoder.train()
        proj_head.train()

        epoch_loss = 0.0
        n_batches = 0

        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1:3d}/{EPOCHS}", leave=False)
        for view1, view2 in pbar:
            view1 = view1.to(device, non_blocking=True)
            view2 = view2.to(device, non_blocking=True)

            # Forward
            h1 = encoder(view1)
            h2 = encoder(view2)
            z1 = proj_head(h1)
            z2 = proj_head(h2)

            loss = criterion(z1, z2)

            # Backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

            epoch_loss += loss.item()
            n_batches += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        avg_loss = epoch_loss / max(1, n_batches)
        loss_history.append(avg_loss)
        lr_now = optimizer.param_groups[0]["lr"]

        if avg_loss < best_loss:
            best_loss = avg_loss

        elapsed = time.time() - start_time
        print(
            f"  Epoch {epoch+1:3d}/{EPOCHS} | "
            f"loss={avg_loss:.4f} | best={best_loss:.4f} | "
            f"lr={lr_now:.2e} | time={elapsed:.0f}s"
        )

    total_time = time.time() - start_time
    print(f"\nTraining complete in {total_time:.0f}s ({total_time/60:.1f}min)")

    # 5. Save checkpoint
    save_path = ROOT / "models" / "ssl_simclr_encoder.pth"
    save_path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "encoder_state_dict": encoder.state_dict(),
        "projection_head_state_dict": proj_head.state_dict(),
        "epoch": EPOCHS,
        "final_loss": loss_history[-1] if loss_history else None,
        "best_loss": best_loss,
        "loss_history": loss_history,
        "num_images": len(dataset),
        "config": {
            "backbone": BACKBONE,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "lr": LR,
            "weight_decay": WEIGHT_DECAY,
            "nt_xent_temperature": NT_XENT_TEMPERATURE,
            "warmup_epochs": WARMUP_EPOCHS,
            "proj_dim": PROJ_DIM,
            "proj_hidden": PROJ_HIDDEN,
            "img_size": IMG_SIZE,
            "seed": SEED,
        },
        "timestamp": datetime.now().isoformat(),
    }
    torch.save(checkpoint, str(save_path))
    print(f"\n  Saved: {save_path}")
    print(f"  File size: {save_path.stat().st_size / 1e6:.1f} MB")

    # 6. Save training log
    log_path = ROOT / "baselines" / "v1" / "ssl_pretrain_log.json"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = {
        "method": "SimCLR",
        "backbone": BACKBONE,
        "epochs": EPOCHS,
        "num_images": len(dataset),
        "final_loss": loss_history[-1] if loss_history else None,
        "best_loss": best_loss,
        "loss_history": loss_history,
        "total_time_seconds": total_time,
        "config": checkpoint["config"],
        "timestamp": datetime.now().isoformat(),
    }
    with open(log_path, "w") as f:
        json.dump(log, f, indent=2)
    print(f"  Saved: {log_path}")

    print(f"\n{'=' * 60}")
    print("DONE")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
