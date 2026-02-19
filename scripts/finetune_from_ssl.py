#!/usr/bin/env python3
"""
Fine-tune Classifier from SSL Pretrained Encoder
===================================================

Two-phase fine-tuning:
  Phase A: Frozen encoder, train FC + temperature only (5 epochs)
  Phase B: Full unfreeze with differential LR (25 epochs)

Reports: accuracy, calibration (ECE), comparison vs baseline.

Output:
    models/ssl_finetuned_resnet18.pth
    baselines/v1/ssl_finetune_report.json

Usage:
    python scripts/finetune_from_ssl.py

Author: AutoScanAI Team
"""

import json
import math
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Subset
from torchvision import models
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dataset import BrainTumorJPEGRaw
from transforms_config import get_train_transforms, get_val_transforms

# =============================================================================
# CONFIG
# =============================================================================

CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]
NUM_CLASSES = 4
TRAIN_DIR = ROOT / "data" / "Training"
TEST_DIR = ROOT / "data" / "Testing"
SSL_CHECKPOINT = ROOT / "models" / "ssl_simclr_encoder.pth"
BASELINE_CHECKPOINT = ROOT / "models" / "autoscanai_diverse_trained.pth"

# Phase A: Frozen encoder
FROZEN_EPOCHS = 5
FROZEN_LR = 1e-3

# Phase B: Full fine-tune
FULL_EPOCHS = 25
ENCODER_LR = 1e-5
FC_LR = 1e-4

BATCH_SIZE = 64
VAL_FRACTION = 0.2
SEED = 42
NUM_WORKERS = 4


# =============================================================================
# MODEL
# =============================================================================

class DiverseModel(nn.Module):
    """Same architecture as in the main pipeline."""

    def __init__(self, num_classes=4):
        super().__init__()
        self.backbone = models.resnet18(weights=None)
        self.backbone.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_classes)
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, x):
        return self.backbone(x) / self.temperature


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


# =============================================================================
# DATA
# =============================================================================

def stratified_split(dataset, val_fraction=0.2, seed=42):
    """Stratified split into train/val index sets."""
    rng = np.random.RandomState(seed)
    by_class = defaultdict(list)
    for i, (_, label) in enumerate(dataset.samples):
        by_class[label].append(i)

    train_idx, val_idx = [], []
    for label in sorted(by_class.keys()):
        indices = by_class[label]
        rng.shuffle(indices)
        n_val = max(1, int(len(indices) * val_fraction))
        val_idx.extend(indices[:n_val])
        train_idx.extend(indices[n_val:])

    return train_idx, val_idx


# =============================================================================
# EVALUATION
# =============================================================================

def evaluate(model, dataloader, device):
    """Evaluate model on a dataloader. Returns metrics dict."""
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    all_logits = []

    with torch.no_grad():
        for imgs, labels in dataloader:
            imgs = imgs.to(device)
            logits = model(imgs)
            probs = F.softmax(logits, dim=1)
            preds = probs.argmax(dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())
            all_logits.extend(logits.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    accuracy = (all_preds == all_labels).mean()

    per_class = {}
    for ci, cn in enumerate(CLASS_NAMES):
        mask = all_labels == ci
        if mask.sum() > 0:
            per_class[cn] = float((all_preds[mask] == ci).mean())
        else:
            per_class[cn] = 0.0

    # ECE (Expected Calibration Error)
    ece = compute_ece(all_probs, all_labels, n_bins=15)

    return {
        "accuracy": float(accuracy),
        "per_class_accuracy": per_class,
        "ece": float(ece),
        "n_samples": len(all_labels),
    }


def compute_ece(probs, labels, n_bins=15):
    """Compute Expected Calibration Error."""
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correct = (predictions == labels).astype(float)

    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
        if mask.sum() > 0:
            avg_conf = confidences[mask].mean()
            avg_acc = correct[mask].mean()
            ece += mask.sum() * abs(avg_conf - avg_acc)
    return ece / len(labels)


def optimize_temperature(model, dataloader, device, T_range=(0.1, 5.0), n_steps=200):
    """Grid search for optimal temperature minimizing NLL."""
    model.eval()
    all_logits = []
    all_labels = []

    with torch.no_grad():
        for imgs, labels in dataloader:
            imgs = imgs.to(device)
            # Get raw logits (before temperature)
            raw_logits = model.backbone(imgs)
            all_logits.append(raw_logits.cpu().numpy())
            all_labels.append(labels.numpy())

    all_logits = np.concatenate(all_logits)
    all_labels = np.concatenate(all_labels)

    best_T = 1.0
    best_nll = float("inf")
    for T in np.linspace(T_range[0], T_range[1], n_steps):
        scaled = all_logits / T
        e = np.exp(scaled - scaled.max(axis=1, keepdims=True))
        probs = e / e.sum(axis=1, keepdims=True)
        nll = -np.mean(np.log(probs[np.arange(len(all_labels)), all_labels] + 1e-12))
        if nll < best_nll:
            best_nll = nll
            best_T = T

    return float(best_T), float(best_nll)


# =============================================================================
# TRAINING
# =============================================================================

def train_one_epoch(model, dataloader, optimizer, device):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for imgs, labels in dataloader:
        imgs = imgs.to(device)
        labels = labels.to(device)

        logits = model(imgs)
        loss = F.cross_entropy(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * imgs.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += imgs.size(0)

    return total_loss / total, correct / total


# =============================================================================
# MAIN
# =============================================================================

def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 60)
    print("FINE-TUNE FROM SSL PRETRAINED ENCODER")
    print("=" * 60)
    print(f"  Device          : {device}")
    print(f"  SSL checkpoint  : {SSL_CHECKPOINT.name}")
    print(f"  Frozen epochs   : {FROZEN_EPOCHS}")
    print(f"  Full epochs     : {FULL_EPOCHS}")
    print(f"  Batch size      : {BATCH_SIZE}")

    # 1. Check SSL checkpoint exists
    if not SSL_CHECKPOINT.exists():
        print(f"\nERROR: SSL checkpoint not found: {SSL_CHECKPOINT}")
        print("Run scripts/pretrain_contrastive.py first.")
        sys.exit(1)

    # 2. Load data
    print("\nLoading training data...")
    train_transform = get_train_transforms(preset="strong")
    val_transform = get_val_transforms()

    full_dataset = BrainTumorJPEGRaw(str(TRAIN_DIR), transform=None)
    train_idx, val_idx = stratified_split(full_dataset, VAL_FRACTION, SEED)

    # Create separate datasets with appropriate transforms
    train_dataset = BrainTumorJPEGRaw(str(TRAIN_DIR), transform=train_transform)
    val_dataset = BrainTumorJPEGRaw(str(TRAIN_DIR), transform=val_transform)

    train_subset = Subset(train_dataset, train_idx)
    val_subset = Subset(val_dataset, val_idx)

    train_loader = DataLoader(
        train_subset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=True,
    )
    val_loader = DataLoader(
        val_subset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True,
    )

    print(f"  Train: {len(train_subset)}")
    print(f"  Val  : {len(val_subset)}")

    # 3. Create model and load SSL weights
    print("\nLoading SSL encoder weights...")
    model = DiverseModel(NUM_CLASSES)

    ssl_ckpt = torch.load(str(SSL_CHECKPOINT), map_location="cpu", weights_only=False)
    ssl_state = ssl_ckpt["encoder_state_dict"]

    # Map SSL encoder keys to DiverseModel backbone keys
    backbone_state = {"backbone." + k: v for k, v in ssl_state.items()}
    missing, unexpected = model.load_state_dict(backbone_state, strict=False)
    print(f"  Missing keys  : {len(missing)} (expected: fc + temperature)")
    print(f"  Unexpected keys: {len(unexpected)}")

    model = model.to(device)

    # 4. Phase A: Frozen encoder
    print(f"\n{'=' * 60}")
    print(f"PHASE A: FROZEN ENCODER ({FROZEN_EPOCHS} epochs)")
    print(f"{'=' * 60}")

    # Freeze everything except FC and temperature
    for name, param in model.named_parameters():
        if "backbone.fc" in name or "temperature" in name:
            param.requires_grad = True
        else:
            param.requires_grad = False

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Trainable params: {trainable:,} / {total_params:,}")

    optimizer_a = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=FROZEN_LR,
    )

    for epoch in range(FROZEN_EPOCHS):
        loss, acc = train_one_epoch(model, train_loader, optimizer_a, device)
        val_metrics = evaluate(model, val_loader, device)
        print(
            f"  Epoch {epoch+1}/{FROZEN_EPOCHS} | "
            f"loss={loss:.4f} | train_acc={acc:.4f} | "
            f"val_acc={val_metrics['accuracy']:.4f}"
        )

    # 5. Phase B: Full fine-tune
    print(f"\n{'=' * 60}")
    print(f"PHASE B: FULL FINE-TUNE ({FULL_EPOCHS} epochs)")
    print(f"{'=' * 60}")

    # Unfreeze all parameters
    for param in model.parameters():
        param.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable params: {trainable:,}")

    # Differential learning rates
    encoder_params = []
    fc_params = []
    for name, param in model.named_parameters():
        if "backbone.fc" in name or "temperature" in name:
            fc_params.append(param)
        else:
            encoder_params.append(param)

    optimizer_b = torch.optim.Adam([
        {"params": encoder_params, "lr": ENCODER_LR},
        {"params": fc_params, "lr": FC_LR},
    ], weight_decay=1e-4)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer_b, T_max=FULL_EPOCHS, eta_min=1e-7
    )

    best_val_acc = 0.0
    best_state = None

    for epoch in range(FULL_EPOCHS):
        loss, acc = train_one_epoch(model, train_loader, optimizer_b, device)
        scheduler.step()
        val_metrics = evaluate(model, val_loader, device)

        if val_metrics["accuracy"] > best_val_acc:
            best_val_acc = val_metrics["accuracy"]
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        print(
            f"  Epoch {epoch+1}/{FULL_EPOCHS} | "
            f"loss={loss:.4f} | train_acc={acc:.4f} | "
            f"val_acc={val_metrics['accuracy']:.4f} | "
            f"best={best_val_acc:.4f}"
        )

    # Load best model
    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"\n  Best val accuracy: {best_val_acc:.4f}")

    # 6. Optimize temperature on validation set
    print("\nOptimizing temperature on validation set...")
    opt_T, opt_nll = optimize_temperature(model, val_loader, device)
    print(f"  Optimal T = {opt_T:.4f} (NLL = {opt_nll:.4f})")
    model.temperature.data.fill_(opt_T)

    # 7. Final evaluation
    print(f"\n{'=' * 60}")
    print("FINAL EVALUATION")
    print(f"{'=' * 60}")

    # Validation set
    val_metrics = evaluate(model, val_loader, device)
    print(f"\n  Validation:")
    print(f"    Accuracy: {val_metrics['accuracy']:.4f}")
    print(f"    ECE     : {val_metrics['ece']:.4f}")
    for cn, acc in val_metrics["per_class_accuracy"].items():
        print(f"    {cn:15s}: {acc:.4f}")

    # Test set
    test_dataset = BrainTumorJPEGRaw(str(TEST_DIR), transform=val_transform)
    # Filter to 4 real classes only
    test_dataset.samples = [
        (p, l) for p, l in test_dataset.samples if l < NUM_CLASSES
    ]
    test_loader = DataLoader(
        test_dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True,
    )

    test_metrics = evaluate(model, test_loader, device)
    print(f"\n  Test:")
    print(f"    Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"    ECE     : {test_metrics['ece']:.4f}")
    for cn, acc in test_metrics["per_class_accuracy"].items():
        print(f"    {cn:15s}: {acc:.4f}")

    # 8. Baseline comparison
    baseline_acc = None
    if BASELINE_CHECKPOINT.exists():
        print("\n  Loading baseline for comparison...")
        baseline_model = DiverseModel(NUM_CLASSES)
        ckpt = torch.load(str(BASELINE_CHECKPOINT), map_location="cpu", weights_only=False)
        baseline_model.load_state_dict(ckpt["model_state_dict"], strict=True)
        baseline_model = baseline_model.to(device).eval()
        baseline_metrics = evaluate(baseline_model, test_loader, device)
        baseline_acc = baseline_metrics["accuracy"]
        print(f"    Baseline test accuracy: {baseline_acc:.4f}")
        print(f"    SSL test accuracy     : {test_metrics['accuracy']:.4f}")
        diff = test_metrics["accuracy"] - baseline_acc
        print(f"    Improvement           : {diff:+.4f} ({diff*100:+.2f}%)")

    # 9. DICOM normal evaluation
    dicom_metrics = None
    dicom_dir = ROOT / "data" / "diverse" / "dicom_samples"
    if dicom_dir.exists():
        print("\n  Evaluating on DICOM normals...")
        dicom_images = list(dicom_dir.rglob("*.png")) + list(dicom_dir.rglob("*.jpg"))
        if dicom_images:
            correct = 0
            total = 0
            model.eval()
            for img_path in dicom_images:
                try:
                    img = Image.open(img_path).convert("L")
                    t = val_transform(img).unsqueeze(0).to(device)
                    with torch.no_grad():
                        logits = model(t)
                        pred = logits.argmax(dim=1).item()
                    # Normal brain should predict "notumor" (class 2)
                    if pred == 2:
                        correct += 1
                    total += 1
                except Exception:
                    continue
            if total > 0:
                dicom_metrics = {
                    "total_images": total,
                    "notumor_predictions": correct,
                    "notumor_rate": correct / total,
                }
                print(f"    DICOM images: {total}")
                print(f"    Predicted notumor: {correct}/{total} ({correct/total:.4f})")

    # 10. Save model
    save_path = ROOT / "models" / "ssl_finetuned_resnet18.pth"
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "epoch": FROZEN_EPOCHS + FULL_EPOCHS,
        "val_accuracy": best_val_acc,
        "test_accuracy": test_metrics["accuracy"],
        "temperature": model.temperature.item(),
        "config": {
            "ssl_checkpoint": SSL_CHECKPOINT.name,
            "frozen_epochs": FROZEN_EPOCHS,
            "full_epochs": FULL_EPOCHS,
            "encoder_lr": ENCODER_LR,
            "fc_lr": FC_LR,
            "batch_size": BATCH_SIZE,
            "val_fraction": VAL_FRACTION,
            "seed": SEED,
            "optimal_temperature": opt_T,
        },
        "timestamp": datetime.now().isoformat(),
    }
    torch.save(checkpoint, str(save_path))
    print(f"\n  Saved: {save_path}")

    # 11. Save report
    report = {
        "method": "SimCLR + Fine-tune",
        "pretraining": {
            "encoder_checkpoint": SSL_CHECKPOINT.name,
        },
        "finetuning": {
            "frozen_epochs": FROZEN_EPOCHS,
            "full_epochs": FULL_EPOCHS,
            "train_images": len(train_subset),
            "val_images": len(val_subset),
            "encoder_lr": ENCODER_LR,
            "fc_lr": FC_LR,
            "optimal_temperature": opt_T,
        },
        "accuracy": {
            "val_accuracy": val_metrics["accuracy"],
            "val_per_class": val_metrics["per_class_accuracy"],
            "test_accuracy": test_metrics["accuracy"],
            "test_per_class": test_metrics["per_class_accuracy"],
        },
        "calibration": {
            "val_ece": val_metrics["ece"],
            "test_ece": test_metrics["ece"],
            "optimal_temperature": opt_T,
        },
        "timestamp": datetime.now().isoformat(),
    }

    if baseline_acc is not None:
        report["comparison_vs_baseline"] = {
            "baseline_test_accuracy": baseline_acc,
            "ssl_test_accuracy": test_metrics["accuracy"],
            "improvement": test_metrics["accuracy"] - baseline_acc,
        }

    if dicom_metrics is not None:
        report["dicom_evaluation"] = dicom_metrics

    # Add pretrain log if available
    pretrain_log = ROOT / "baselines" / "v1" / "ssl_pretrain_log.json"
    if pretrain_log.exists():
        with open(pretrain_log) as f:
            plog = json.load(f)
        report["pretraining"]["epochs"] = plog.get("epochs")
        report["pretraining"]["num_images"] = plog.get("num_images")
        report["pretraining"]["final_loss"] = plog.get("final_loss")
        report["pretraining"]["best_loss"] = plog.get("best_loss")

    report_path = ROOT / "baselines" / "v1" / "ssl_finetune_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, cls=NumpyEncoder)
    print(f"  Saved: {report_path}")

    print(f"\n{'=' * 60}")
    print("DONE")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
