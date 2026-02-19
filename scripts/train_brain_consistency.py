#!/usr/bin/env python3
"""
Train with Brain Consistency Auxiliary Loss
============================================

Fine-tunes the 4-class DiverseModel with an auxiliary head that predicts
brain-mask presence. The auxiliary loss encourages CAM mass to concentrate
inside the brain and penalizes outside-brain activation.

total_loss = cls_loss + lambda * brain_consistency_loss

Saves two checkpoints:
  - models/autoscanai_brain_consistency.pth (with aux head)
  - models/autoscanai_brain_consistency_base.pth (backbone only, for inference)

Usage:
    python scripts/train_brain_consistency.py [--epochs 6] [--lambda-bc 0.3]

Author: AutoScanAI Team
"""

import argparse
import sys
import time
import warnings
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from brain_mask import extract_brain_mask
from brain_consistency_loss import (
    BrainConsistencyLoss,
    DiverseModelWithAux,
)

CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]
CHECKPOINT_PATH = ROOT / "models" / "autoscanai_diverse_trained.pth"
SAVE_PATH = ROOT / "models" / "autoscanai_brain_consistency.pth"
SAVE_PATH_BASE = ROOT / "models" / "autoscanai_brain_consistency_base.pth"


# ── Model ──
class DiverseModel(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        self.backbone = models.resnet18(weights=None)
        self.backbone.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_classes)
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, x):
        return self.backbone(x) / self.temperature


# ── Dataset ──
class TrainingDatasetWithMask(Dataset):
    """Dataset that returns (image_tensor, label, brain_mask_tensor)."""

    def __init__(self, data_dir):
        self.samples = []  # (img_224_eq, label, brain_mask)
        data_dir = Path(data_dir)

        for ci, cn in enumerate(CLASS_NAMES):
            cd = data_dir / cn
            if not cd.exists():
                continue
            count = 0
            for p in sorted(cd.glob("*.jpg")):
                img = np.array(Image.open(p).convert("L"))
                img = cv2.resize(img, (224, 224))
                img_eq = cv2.equalizeHist(img)

                # Extract brain mask
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        mask = extract_brain_mask(img, method="otsu")
                except Exception:
                    mask = np.ones((224, 224), dtype=bool)

                self.samples.append((img_eq, ci, mask.astype(np.float32)))
                count += 1
            print(f"  {cn}: {count} images")

        print(f"  Total: {len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_np, label, mask_np = self.samples[idx]
        # Image tensor
        t = torch.from_numpy(img_np).float().unsqueeze(0) / 255.0
        t = (t - 0.5) / 0.5
        # Mask tensor (1, 224, 224)
        m = torch.from_numpy(mask_np).unsqueeze(0)
        return t, label, m


# ── Training ──
def train_epoch(model, loader, optimizer, cls_criterion, bc_loss_fn, lambda_bc, device):
    model.train()
    total_loss = 0.0
    total_cls = 0.0
    total_bc = 0.0
    correct = 0
    total = 0

    for images, labels, masks in loader:
        images = images.to(device)
        labels = labels.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()
        logits, pred_mask = model(images, return_aux=True)

        cls_loss = cls_criterion(logits, labels)
        bc_loss = bc_loss_fn(pred_mask, masks, model._layer4_features)
        loss = cls_loss + lambda_bc * bc_loss

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        total_cls += cls_loss.item() * images.size(0)
        total_bc += bc_loss.item() * images.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += images.size(0)

    return {
        "loss": total_loss / total,
        "cls_loss": total_cls / total,
        "bc_loss": total_bc / total,
        "accuracy": correct / total,
    }


def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    per_class_correct = [0] * 4
    per_class_total = [0] * 4

    with torch.no_grad():
        for images, labels, masks in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images, return_aux=False)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += images.size(0)

            for p, l in zip(preds.cpu().tolist(), labels.cpu().tolist()):
                per_class_total[l] += 1
                if p == l:
                    per_class_correct[l] += 1

    per_class_acc = {}
    for i, cn in enumerate(CLASS_NAMES):
        if per_class_total[i] > 0:
            per_class_acc[cn] = per_class_correct[i] / per_class_total[i]
        else:
            per_class_acc[cn] = 0.0

    return {
        "accuracy": correct / total if total > 0 else 0.0,
        "per_class": per_class_acc,
    }


def evaluate_mask_quality(model, loader, device):
    """Evaluate auxiliary mask prediction quality."""
    model.eval()
    total_iou = 0.0
    total_dice = 0.0
    count = 0

    with torch.no_grad():
        for images, labels, masks in loader:
            images = images.to(device)
            masks = masks.to(device)
            _, pred_mask = model(images, return_aux=True)

            pred_binary = (pred_mask > 0.5).float()
            gt = masks

            intersection = (pred_binary * gt).sum(dim=(1, 2, 3))
            union = pred_binary.sum(dim=(1, 2, 3)) + gt.sum(dim=(1, 2, 3)) - intersection
            iou = (intersection / (union + 1e-8)).mean().item()
            dice = (2 * intersection / (pred_binary.sum(dim=(1, 2, 3)) + gt.sum(dim=(1, 2, 3)) + 1e-8)).mean().item()

            total_iou += iou * images.size(0)
            total_dice += dice * images.size(0)
            count += images.size(0)

    return {
        "mask_iou": total_iou / count if count > 0 else 0.0,
        "mask_dice": total_dice / count if count > 0 else 0.0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--backbone-lr", type=float, default=1e-5)
    parser.add_argument("--aux-lr", type=float, default=1e-3)
    parser.add_argument("--lambda-bc", type=float, default=0.3)
    parser.add_argument("--alpha", type=float, default=0.5,
                        help="Weight for outside activation penalty in BC loss")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 60)
    print("TRAIN WITH BRAIN CONSISTENCY AUXILIARY LOSS")
    print("=" * 60)
    print(f"Device      : {device}")
    print(f"Epochs      : {args.epochs}")
    print(f"Lambda BC   : {args.lambda_bc}")
    print(f"Alpha (out) : {args.alpha}")
    print(f"Backbone LR : {args.backbone_lr}")
    print(f"Aux head LR : {args.aux_lr}")

    # ── Load base model ──
    print(f"\nLoading checkpoint: {CHECKPOINT_PATH.name}")
    base_model = DiverseModel(num_classes=4)
    ckpt = torch.load(str(CHECKPOINT_PATH), map_location="cpu", weights_only=False)
    base_model.load_state_dict(ckpt["model_state_dict"], strict=True)
    print(f"  Temperature: {base_model.temperature.item():.4f}")

    # ── Wrap with auxiliary head ──
    model = DiverseModelWithAux(base_model, target_size=224)
    model = model.to(device)
    print(f"  Aux head params: {sum(p.numel() for p in model.aux_head.parameters()):,}")

    # ── Data ──
    train_dir = ROOT / "data" / "Training"
    test_dir = ROOT / "data" / "Testing"

    print(f"\nLoading training data:")
    train_ds = TrainingDatasetWithMask(train_dir)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, num_workers=2, pin_memory=True)

    print(f"\nLoading test data:")
    test_ds = TrainingDatasetWithMask(test_dir)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size,
                             shuffle=False, num_workers=2, pin_memory=True)

    # ── Optimizer ──
    aux_params = list(model.aux_head.parameters())
    aux_param_ids = {id(p) for p in aux_params}
    backbone_params = [p for p in model.backbone.parameters()
                       if id(p) not in aux_param_ids]

    optimizer = torch.optim.Adam([
        {"params": backbone_params, "lr": args.backbone_lr},
        {"params": aux_params, "lr": args.aux_lr},
        {"params": [model.temperature], "lr": args.backbone_lr},
    ])

    cls_criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    bc_loss_fn = BrainConsistencyLoss(alpha=args.alpha)

    # ── Train ──
    print(f"\n{'=' * 60}")
    print("TRAINING")
    print(f"{'=' * 60}")

    history = []
    for epoch in range(args.epochs):
        t0 = time.time()
        train_stats = train_epoch(
            model, train_loader, optimizer, cls_criterion,
            bc_loss_fn, args.lambda_bc, device,
        )
        eval_stats = evaluate(model, test_loader, device)
        dt = time.time() - t0

        history.append({
            "epoch": epoch + 1,
            **train_stats,
            "test_acc": eval_stats["accuracy"],
        })

        print(f"  Epoch {epoch+1}/{args.epochs}  "
              f"loss={train_stats['loss']:.4f} "
              f"(cls={train_stats['cls_loss']:.4f}, bc={train_stats['bc_loss']:.4f})  "
              f"train_acc={train_stats['accuracy']:.3f}  "
              f"test_acc={eval_stats['accuracy']:.3f}  "
              f"T={model.temperature.item():.4f}  "
              f"({dt:.1f}s)")

    # ── Final evaluation ──
    print(f"\n{'=' * 60}")
    print("FINAL EVALUATION")
    print(f"{'=' * 60}")

    final_eval = evaluate(model, test_loader, device)
    mask_eval = evaluate_mask_quality(model, test_loader, device)

    print(f"  Classification accuracy: {final_eval['accuracy']:.4f}")
    for cn, acc in final_eval["per_class"].items():
        print(f"    {cn:12s}: {acc:.4f}")
    print(f"\n  Mask prediction:")
    print(f"    IoU:  {mask_eval['mask_iou']:.4f}")
    print(f"    Dice: {mask_eval['mask_dice']:.4f}")

    # ── Save ──
    SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "config": {
            "epochs": args.epochs,
            "lambda_bc": args.lambda_bc,
            "alpha": args.alpha,
            "backbone_lr": args.backbone_lr,
            "aux_lr": args.aux_lr,
        },
        "history": history,
        "final_eval": final_eval,
        "mask_eval": mask_eval,
    }, str(SAVE_PATH))
    print(f"\n  Saved (with aux): {SAVE_PATH}")

    # Save base model (without aux head) for inference
    base_sd = {}
    for k, v in model.state_dict().items():
        if not k.startswith("aux_head."):
            base_sd[k] = v
    torch.save({
        "model_state_dict": base_sd,
        "num_classes": 4,
        "class_names": CLASS_NAMES,
    }, str(SAVE_PATH_BASE))
    print(f"  Saved (base only): {SAVE_PATH_BASE}")

    print(f"\n{'=' * 60}")
    print("DONE")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
