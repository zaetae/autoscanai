#!/usr/bin/env python3
"""
Train 5-Class Model with Invalid / Non-Diagnostic Class
=========================================================

Fine-tunes the 4-class DiverseModel checkpoint to a 5-class model by:
  1. Extending FC layer from Linear(512,4) → Linear(512,5)
  2. Preserving first 4 class weights, zero-init 5th row
  3. Training with differential LR (backbone=1e-5, FC=1e-3)
  4. Freezing temperature for the first 2 epochs

Usage:
    python scripts/train_5class_invalid.py [--epochs 8] [--batch-size 32]

Author: AutoScanAI Team
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# ── Constants ──
CLASS_NAMES_5 = ["glioma", "meningioma", "notumor", "pituitary", "invalid"]
CHECKPOINT_4CLASS = ROOT / "models" / "autoscanai_diverse_trained.pth"
SAVE_PATH = ROOT / "models" / "autoscanai_diverse_5class.pth"


# =============================================================================
# Model
# =============================================================================

class DiverseModel(nn.Module):
    """ResNet18 with 1-channel input and learnable temperature."""
    def __init__(self, num_classes=5, dropout=0.0):
        super().__init__()
        self.backbone = models.resnet18(weights=None)
        self.backbone.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
        in_feat = self.backbone.fc.in_features
        if dropout > 0:
            self.backbone.fc = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(in_feat, num_classes),
            )
        else:
            self.backbone.fc = nn.Linear(in_feat, num_classes)
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, x):
        return self.backbone(x) / self.temperature


# =============================================================================
# FC layer extension
# =============================================================================

def extend_fc_layer(state_dict_4class: dict) -> dict:
    """Extend FC layer from (4, 512) → (5, 512).

    - First 4 rows of weight: copy from checkpoint
    - 5th row: zeros (no prior knowledge)
    - First 4 bias values: copy from checkpoint
    - 5th bias: +0.1 (small positive to avoid dead neuron at init)
    """
    new_sd = {}
    for key, val in state_dict_4class.items():
        if key == "backbone.fc.weight":
            new_row = torch.zeros(1, val.shape[1])
            new_sd[key] = torch.cat([val, new_row], dim=0)
        elif key == "backbone.fc.bias":
            new_bias = torch.tensor([0.1])
            new_sd[key] = torch.cat([val, new_bias], dim=0)
        else:
            new_sd[key] = val
    return new_sd


# =============================================================================
# Dataset
# =============================================================================

class TrainingDataset5Class(Dataset):
    """Training dataset for 5-class (4 real + invalid)."""

    def __init__(self, data_dir, transform):
        self.transform = transform
        self.samples = []  # (img_224_uint8, label_int)

        data_dir = Path(data_dir)
        for ci, cn in enumerate(CLASS_NAMES_5):
            cd = data_dir / cn
            if not cd.exists():
                print(f"  Warning: {cd} not found, skipping")
                continue
            count = 0
            for p in sorted(cd.glob("*.jpg")):
                img = np.array(Image.open(p).convert("L"))
                img = cv2.resize(img, (224, 224))
                img = cv2.equalizeHist(img)
                self.samples.append((img, ci))
                count += 1
            print(f"  {cn}: {count} images (label={ci})")

        print(f"  Total: {len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_np, label = self.samples[idx]
        # Convert to tensor: float32, [0, 1] → normalize to [-1, 1]
        t = torch.from_numpy(img_np).float().unsqueeze(0) / 255.0
        t = (t - 0.5) / 0.5
        return t, label


# =============================================================================
# Training
# =============================================================================

def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += images.size(0)

    return {
        "loss": total_loss / total,
        "accuracy": correct / total,
    }


def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    per_class_correct = [0] * 5
    per_class_total = [0] * 5

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += images.size(0)

            for p, l in zip(preds.cpu().tolist(), labels.cpu().tolist()):
                per_class_total[l] += 1
                if p == l:
                    per_class_correct[l] += 1

    per_class_acc = {}
    for i, cn in enumerate(CLASS_NAMES_5):
        if per_class_total[i] > 0:
            per_class_acc[cn] = per_class_correct[i] / per_class_total[i]
        else:
            per_class_acc[cn] = 0.0

    return {
        "accuracy": correct / total if total > 0 else 0.0,
        "per_class": per_class_acc,
        "total": total,
    }


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--backbone-lr", type=float, default=1e-5)
    parser.add_argument("--fc-lr", type=float, default=1e-3)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--temp-freeze-epochs", type=int, default=2)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 60)
    print("TRAIN 5-CLASS MODEL WITH INVALID CLASS")
    print("=" * 60)
    print(f"Device:           {device}")
    print(f"Epochs:           {args.epochs}")
    print(f"Backbone LR:      {args.backbone_lr}")
    print(f"FC LR:            {args.fc_lr}")
    print(f"Temp freeze:      {args.temp_freeze_epochs} epochs")
    print(f"Label smoothing:  {args.label_smoothing}")

    # ── Step 1: Load and extend checkpoint ──
    print(f"\nLoading 4-class checkpoint: {CHECKPOINT_4CLASS}")
    ckpt = torch.load(str(CHECKPOINT_4CLASS), map_location="cpu", weights_only=False)
    sd_4class = ckpt["model_state_dict"]

    # Verify it's a 4-class checkpoint
    fc_w = sd_4class["backbone.fc.weight"]
    assert fc_w.shape[0] == 4, f"Expected 4-class FC, got {fc_w.shape[0]}"
    print(f"  FC weight shape: {fc_w.shape} → extending to (5, {fc_w.shape[1]})")

    sd_5class = extend_fc_layer(sd_4class)

    # ── Step 2: Create 5-class model ──
    model = DiverseModel(num_classes=5)
    model.load_state_dict(sd_5class, strict=True)
    model = model.to(device)
    print(f"  Model loaded with extended FC layer")
    print(f"  Temperature: {model.temperature.item():.4f}")

    # ── Step 3: Load data ──
    train_dir = ROOT / "data" / "Training"
    test_dir = ROOT / "data" / "Testing"
    transform = None  # handled in dataset __getitem__

    print(f"\nLoading training data:")
    train_ds = TrainingDataset5Class(train_dir, transform)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, num_workers=2, pin_memory=True)

    print(f"\nLoading test data:")
    test_ds = TrainingDataset5Class(test_dir, transform)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size,
                             shuffle=False, num_workers=2, pin_memory=True)

    # ── Step 4: Setup optimizer with parameter groups ──
    fc_params = list(model.backbone.fc.parameters())
    fc_param_ids = {id(p) for p in fc_params}
    backbone_params = [p for p in model.backbone.parameters()
                       if id(p) not in fc_param_ids]

    optimizer = torch.optim.Adam([
        {"params": backbone_params, "lr": args.backbone_lr},
        {"params": fc_params, "lr": args.fc_lr},
        {"params": [model.temperature], "lr": args.backbone_lr},
    ])

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    # Freeze temperature initially
    model.temperature.requires_grad = False

    # ── Step 5: Train ──
    print(f"\n{'=' * 60}")
    print("TRAINING")
    print(f"{'=' * 60}")

    history = []
    for epoch in range(args.epochs):
        # Unfreeze temperature after temp_freeze_epochs
        if epoch == args.temp_freeze_epochs:
            model.temperature.requires_grad = True
            print(f"  [Epoch {epoch+1}] Temperature unfrozen")

        t0 = time.time()
        train_stats = train_epoch(model, train_loader, optimizer, criterion, device)
        eval_stats = evaluate(model, test_loader, device)
        dt = time.time() - t0

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_stats["loss"],
            "train_acc": train_stats["accuracy"],
            "test_acc": eval_stats["accuracy"],
            "per_class": eval_stats["per_class"],
        })

        print(f"  Epoch {epoch+1}/{args.epochs}  "
              f"loss={train_stats['loss']:.4f}  "
              f"train_acc={train_stats['accuracy']:.3f}  "
              f"test_acc={eval_stats['accuracy']:.3f}  "
              f"T={model.temperature.item():.4f}  "
              f"({dt:.1f}s)")

    # ── Step 6: Final evaluation ──
    print(f"\n{'=' * 60}")
    print("FINAL EVALUATION")
    print(f"{'=' * 60}")

    final_eval = evaluate(model, test_loader, device)
    print(f"  Overall accuracy: {final_eval['accuracy']:.4f}")
    for cn, acc in final_eval["per_class"].items():
        print(f"    {cn:15s}: {acc:.4f}")

    # 4-class accuracy (excluding invalid from denominator)
    real_correct = sum(final_eval["per_class"][cn] * test_ds.samples.count(None)
                       for cn in CLASS_NAMES_5[:4]) if False else None
    # Compute 4-class accuracy manually
    model.eval()
    correct_4 = 0
    total_4 = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            mask_4class = labels < 4
            if not mask_4class.any():
                continue
            logits = model(images[mask_4class])
            preds = logits.argmax(dim=1)
            correct_4 += (preds == labels[mask_4class]).sum().item()
            total_4 += mask_4class.sum().item()

    acc_4class = correct_4 / total_4 if total_4 > 0 else 0.0
    print(f"\n  4-class accuracy (real data only): {acc_4class:.4f} ({correct_4}/{total_4})")

    # ── Step 7: Save ──
    SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "num_classes": 5,
        "class_names": CLASS_NAMES_5,
        "config": {
            "epochs": args.epochs,
            "backbone_lr": args.backbone_lr,
            "fc_lr": args.fc_lr,
            "label_smoothing": args.label_smoothing,
            "temp_freeze_epochs": args.temp_freeze_epochs,
        },
        "history": history,
        "final_eval": final_eval,
        "accuracy_4class": acc_4class,
    }, str(SAVE_PATH))
    print(f"\n  Saved: {SAVE_PATH}")
    print(f"{'=' * 60}")
    print("DONE")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
