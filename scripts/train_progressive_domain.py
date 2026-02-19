#!/usr/bin/env python3
"""
Progressive Domain Training for AutoScanAI
=============================================

Three-stage progressive domain adaptation:

  Stage 1: Train on original dataset (data/Training/)
           Standard augmentation, from scratch or pretrained weights.

  Stage 2: Fine-tune with heavy augmentation (blur, contrast, noise)
           Continues from Stage 1 checkpoint with aggressive augmentations
           to improve robustness.

  Stage 3: Fine-tune on real DICOM-derived / diverse samples
           data/diverse/ (skull variants, 1400 imgs) +
           data/diverse_training/train/ (processed variants, 2720 imgs)
           Continues from Stage 2 checkpoint.

Saves checkpoints after each stage.  Compares metrics across stages.

Output:
    models/progressive_stage1.pth
    models/progressive_stage2.pth
    models/progressive_stage3.pth
    baselines/v1/progressive_domain_report.json

Usage:
    python scripts/train_progressive_domain.py
    python scripts/train_progressive_domain.py --resume-from 2   # resume from stage 2
    python scripts/train_progressive_domain.py --device cpu

Author: AutoScanAI Team
"""

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Subset, ConcatDataset
from torchvision import models
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dataset import BrainTumorJPEGRaw
from brain_mask import extract_brain_mask
from cam_quality_loss import differentiable_cam, compute_cam_quality_loss
from transforms_config import (
    get_train_transforms,
    get_val_transforms,
    get_transforms,
    AUGMENTATION_STRONG,
    RandomGaussianNoise,
    RandomMotionBlur,
)

# =============================================================================
# CONFIG
# =============================================================================

CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]
NUM_CLASSES = 4
SEED = 42
NUM_WORKERS = 4
VAL_FRACTION = 0.2

# Directories
TRAIN_DIR = ROOT / "data" / "Training"
TEST_DIR = ROOT / "data" / "Testing"
DIVERSE_DIR = ROOT / "data" / "diverse"
DIVERSE_TRAINING_DIR = ROOT / "data" / "diverse_training" / "train"

# Stage 1: Original dataset training
STAGE1_EPOCHS = 30
STAGE1_LR = 1e-3
STAGE1_BATCH_SIZE = 64

# Stage 2: Heavy augmentation fine-tuning
STAGE2_EPOCHS = 20
STAGE2_LR = 3e-4
STAGE2_BATCH_SIZE = 64

# Stage 3: Diverse domain fine-tuning
STAGE3_EPOCHS = 15
STAGE3_ENCODER_LR = 1e-5
STAGE3_FC_LR = 5e-5
STAGE3_BATCH_SIZE = 64

# Heavy augmentation config for Stage 2
AUGMENTATION_HEAVY = {
    "horizontal_flip": True,
    "horizontal_flip_p": 0.5,
    "random_crop": True,
    "crop_scale": (0.75, 1.0),
    "crop_ratio": (0.9, 1.1),
    "rotation_degrees": 20,
    "color_jitter": True,
    "brightness": 0.4,
    "contrast": 0.4,
    "gaussian_noise": True,
    "noise_std": 0.08,
    "noise_p": 0.5,
    "motion_blur": True,
    "motion_blur_p": 0.4,
}

# CAM compactness regularization
LAMBDA_CAM_DEFAULT = 0.1
CAM_EDGE_WIDTH = 12

# Checkpoint paths
STAGE1_CKPT = ROOT / "models" / "progressive_stage1.pth"
STAGE2_CKPT = ROOT / "models" / "progressive_stage2.pth"
STAGE3_CKPT = ROOT / "models" / "progressive_stage3.pth"
REPORT_PATH = ROOT / "baselines" / "v1" / "progressive_domain_report.json"


# =============================================================================
# MODEL
# =============================================================================

class DiverseModel(nn.Module):
    """ResNet18 with learnable temperature (same as main pipeline)."""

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


def _get_fc_layer(model):
    """Extract the Linear layer from the model FC head."""
    fc = model.backbone.fc
    if isinstance(fc, nn.Sequential):
        for m in fc:
            if isinstance(m, nn.Linear):
                return m
    return fc


def _compute_brain_masks_from_batch(images, device):
    """Compute brain masks from a batch of normalized grayscale tensors.

    Denormalizes (mean=0.485, std=0.229), runs Otsu per image.

    Args:
        images: (B, 1, H, W) normalized tensor.
        device: torch device.

    Returns:
        (B, H, W) float tensor on device, values 0.0 or 1.0.
    """
    imgs_np = images.detach().cpu().numpy()
    B, _, H, W = imgs_np.shape
    masks = np.zeros((B, H, W), dtype=np.float32)
    for i in range(B):
        img = imgs_np[i, 0] * 0.229 + 0.485
        img = np.clip(img, 0, 1)
        img_uint8 = (img * 255).astype(np.uint8)
        try:
            mask = extract_brain_mask(img_uint8, method="otsu")
        except Exception:
            mask = np.ones((H, W), dtype=bool)
        masks[i] = mask.astype(np.float32)
    return torch.from_numpy(masks).to(device)


def _cam_center_inside_brain(cam, brain_masks):
    """Check if each CAM's center of mass falls inside the brain mask.

    Args:
        cam: (B, H, W) float tensor in [0, 1].
        brain_masks: (B, H, W) float tensor, 0/1.

    Returns:
        inside: (B,) bool tensor — True if CAM center is inside brain.
        centers: (B, 2) float tensor — (y, x) center coordinates.
    """
    B, H, W = cam.shape
    cam_flat = cam.view(B, -1)
    cam_sum = cam_flat.sum(dim=1, keepdim=True) + 1e-8
    p = (cam_flat / cam_sum).view(B, H, W)

    y_coords = torch.arange(H, device=cam.device, dtype=cam.dtype).view(1, H, 1)
    x_coords = torch.arange(W, device=cam.device, dtype=cam.dtype).view(1, 1, W)

    cy = (p * y_coords).sum(dim=(1, 2))
    cx = (p * x_coords).sum(dim=(1, 2))

    iy = cy.long().clamp(0, H - 1)
    ix = cx.long().clamp(0, W - 1)
    inside = brain_masks[torch.arange(B, device=cam.device), iy, ix] > 0.5

    centers = torch.stack([cy, cx], dim=1)
    return inside, centers


# =============================================================================
# DATA UTILITIES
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


class DiverseDataset(torch.utils.data.Dataset):
    """Dataset that loads images from directories with class-based naming.

    Handles data/diverse/ layout where folder names encode the class:
      glioma_skulls/ → glioma (0)
      meningioma_skulls/ → meningioma (1)
      notumor_diverse/, notumor_skulls/ → notumor (2)
      pituitary_skulls/ → pituitary (3)
    """

    CLASS_MAP = {
        "glioma": 0,
        "meningioma": 1,
        "notumor": 2,
        "pituitary": 3,
    }

    def __init__(self, root_dirs, transform=None, valid_exts=(".jpg", ".jpeg", ".png")):
        self.transform = transform
        self.samples = []

        for root_dir in root_dirs:
            root_dir = Path(root_dir)
            if not root_dir.exists():
                continue

            # Check if it has class subfolders directly (like diverse_training/train/)
            has_class_dirs = any(
                (root_dir / cls).is_dir() for cls in self.CLASS_MAP
            )

            if has_class_dirs:
                # Standard layout: {class_name}/image.ext
                for cls_name, idx in self.CLASS_MAP.items():
                    cls_dir = root_dir / cls_name
                    if not cls_dir.exists():
                        continue
                    for p in cls_dir.rglob("*"):
                        if p.suffix.lower() in valid_exts:
                            self.samples.append((p, idx))
            else:
                # Diverse layout: {class_prefix}_suffix/ (e.g. glioma_skulls/)
                for subdir in sorted(root_dir.iterdir()):
                    if not subdir.is_dir():
                        continue
                    # Map folder name to class
                    label = None
                    for cls_name, idx in self.CLASS_MAP.items():
                        if subdir.name.startswith(cls_name):
                            label = idx
                            break
                    if label is None:
                        continue
                    for p in subdir.rglob("*"):
                        if p.suffix.lower() in valid_exts:
                            self.samples.append((p, label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        img = Image.open(path).convert("L")
        if self.transform:
            img = self.transform(img)
        return img, label


# =============================================================================
# EVALUATION
# =============================================================================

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


def evaluate(model, dataloader, device):
    """Evaluate model. Returns metrics dict."""
    model.eval()
    all_preds, all_labels, all_probs = [], [], []

    with torch.no_grad():
        for imgs, labels in dataloader:
            imgs = imgs.to(device)
            logits = model(imgs)
            probs = F.softmax(logits, dim=1)
            preds = probs.argmax(dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())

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

    ece = compute_ece(all_probs, all_labels, n_bins=15)

    return {
        "accuracy": float(accuracy),
        "per_class_accuracy": per_class,
        "ece": float(ece),
        "n_samples": len(all_labels),
    }


def optimize_temperature(model, dataloader, device, T_range=(0.1, 5.0), n_steps=200):
    """Grid search for optimal temperature minimizing NLL."""
    model.eval()
    all_logits, all_labels = [], []

    with torch.no_grad():
        for imgs, labels in dataloader:
            imgs = imgs.to(device)
            raw_logits = model.backbone(imgs)
            all_logits.append(raw_logits.cpu().numpy())
            all_labels.append(labels.numpy())

    all_logits = np.concatenate(all_logits)
    all_labels = np.concatenate(all_labels)

    best_T, best_nll = 1.0, float("inf")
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


def train_one_epoch_cam(model, dataloader, optimizer, device, lambda_cam=0.0):
    """Train one epoch with optional CAM quality regularization and discard.

    When lambda_cam > 0, computes differentiable CAM from layer4 activations
    and adds entropy + compactness + edge penalties.  Samples whose CAM center
    of mass falls outside the brain mask are discarded from loss computation.

    When lambda_cam == 0, behaves identically to the original train_one_epoch.

    Returns:
        dict with loss, ce_loss, cam_loss, accuracy,
             cam_entropy, cam_edge, cam_compactness,
             discard_rate, kept_accuracy, discarded_accuracy.
    """
    model.train()

    total_loss = 0.0
    total_ce = 0.0
    total_cam = 0.0
    correct = 0
    total = 0
    total_kept = 0
    total_discarded = 0
    kept_correct = 0
    discarded_correct = 0
    cam_components_sum = defaultdict(float)

    activations_store = {}
    hook = None
    if lambda_cam > 0:
        def hook_fn(module, inp, out):
            activations_store["layer4"] = out
        hook = model.backbone.layer4.register_forward_hook(hook_fn)

    fc_layer = _get_fc_layer(model) if lambda_cam > 0 else None

    for imgs, labels in dataloader:
        imgs = imgs.to(device)
        labels = labels.to(device)

        logits = model(imgs)

        if lambda_cam > 0:
            brain_masks = _compute_brain_masks_from_batch(imgs, device)
            layer4_act = activations_store["layer4"]
            cam = differentiable_cam(
                layer4_act, fc_layer.weight, labels, input_size=(224, 224))

            # Determine which samples to keep (CAM center inside brain)
            keep_mask, _ = _cam_center_inside_brain(cam, brain_masks)
            n_kept = keep_mask.sum().item()
            n_disc = keep_mask.numel() - n_kept

            preds = logits.argmax(dim=1)
            match = preds.eq(labels)

            if n_kept > 0:
                # CE loss only on kept samples
                per_sample_ce = F.cross_entropy(logits, labels, reduction="none")
                ce_loss = per_sample_ce[keep_mask].mean()
                # CAM loss only on kept samples
                cam_loss, components = compute_cam_quality_loss(
                    cam[keep_mask], brain_masks[keep_mask],
                    edge_width=CAM_EDGE_WIDTH)
                loss = ce_loss + lambda_cam * cam_loss
            else:
                # All samples discarded — fall back to full-batch CE
                ce_loss = F.cross_entropy(logits, labels)
                cam_loss_val = 0.0
                components = {"entropy": 0.0, "edge": 0.0,
                              "compactness": 0.0, "total": 0.0}
                loss = ce_loss

            # Track discard stats
            total_kept += n_kept
            total_discarded += n_disc
            kept_correct += match[keep_mask].sum().item() if n_kept > 0 else 0
            discarded_correct += match[~keep_mask].sum().item() if n_disc > 0 else 0
        else:
            ce_loss = F.cross_entropy(logits, labels)
            components = {"entropy": 0.0, "edge": 0.0, "compactness": 0.0,
                          "total": 0.0}
            loss = ce_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        bs = imgs.size(0)
        total_loss += loss.item() * bs
        total_ce += ce_loss.item() * bs
        if lambda_cam > 0 and n_kept > 0:
            total_cam += cam_loss.item() * bs
        correct += logits.argmax(dim=1).eq(labels).sum().item()
        total += bs
        for k, v in components.items():
            cam_components_sum[k] += v * bs

    if hook is not None:
        hook.remove()

    n = total
    result = {
        "loss": total_loss / n,
        "ce_loss": total_ce / n,
        "cam_loss": total_cam / n,
        "accuracy": correct / n,
        "cam_entropy": cam_components_sum.get("entropy", 0.0) / n,
        "cam_edge": cam_components_sum.get("edge", 0.0) / n,
        "cam_compactness": cam_components_sum.get("compactness", 0.0) / n,
        "discard_rate": total_discarded / n if n > 0 else 0.0,
        "kept_accuracy": kept_correct / total_kept if total_kept > 0 else 0.0,
        "discarded_accuracy": (discarded_correct / total_discarded
                               if total_discarded > 0 else 0.0),
    }
    return result


def save_checkpoint(model, path, epoch, val_acc, stage, extra=None):
    """Save a stage checkpoint."""
    ckpt = {
        "model_state_dict": model.state_dict(),
        "epoch": epoch,
        "val_accuracy": val_acc,
        "temperature": model.temperature.item(),
        "stage": stage,
        "timestamp": datetime.now().isoformat(),
    }
    if extra:
        ckpt.update(extra)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, str(path))
    print(f"    Checkpoint saved: {path.name}")


# =============================================================================
# STAGE 1: Original Dataset Training
# =============================================================================

def run_stage1(model, device, lambda_cam=0.0):
    """Train on original dataset with standard augmentation."""
    print(f"\n{'=' * 60}")
    print("STAGE 1: ORIGINAL DATASET TRAINING")
    print(f"{'=' * 60}")
    print(f"  Data       : {TRAIN_DIR}")
    print(f"  Epochs     : {STAGE1_EPOCHS}")
    print(f"  LR         : {STAGE1_LR}")
    print(f"  Batch size : {STAGE1_BATCH_SIZE}")
    print(f"  Augment    : standard")
    print(f"  Lambda CAM : {lambda_cam}")

    train_transform = get_train_transforms(preset="standard")
    val_transform = get_val_transforms()

    full_dataset = BrainTumorJPEGRaw(str(TRAIN_DIR), transform=None)
    train_idx, val_idx = stratified_split(full_dataset, VAL_FRACTION, SEED)

    train_dataset = BrainTumorJPEGRaw(str(TRAIN_DIR), transform=train_transform)
    val_dataset = BrainTumorJPEGRaw(str(TRAIN_DIR), transform=val_transform)

    train_loader = DataLoader(
        Subset(train_dataset, train_idx), batch_size=STAGE1_BATCH_SIZE,
        shuffle=True, num_workers=NUM_WORKERS, pin_memory=True,
    )
    val_loader = DataLoader(
        Subset(val_dataset, val_idx), batch_size=STAGE1_BATCH_SIZE,
        shuffle=False, num_workers=NUM_WORKERS, pin_memory=True,
    )

    print(f"  Train: {len(train_idx)} images")
    print(f"  Val  : {len(val_idx)} images")

    optimizer = torch.optim.Adam(model.parameters(), lr=STAGE1_LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=STAGE1_EPOCHS, eta_min=1e-6
    )

    best_val_acc = 0.0
    best_state = None
    history = []

    for epoch in range(STAGE1_EPOCHS):
        stats = train_one_epoch_cam(
            model, train_loader, optimizer, device, lambda_cam)
        scheduler.step()
        val_metrics = evaluate(model, val_loader, device)

        if val_metrics["accuracy"] > best_val_acc:
            best_val_acc = val_metrics["accuracy"]
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        history.append({
            "epoch": epoch + 1,
            "loss": stats["loss"],
            "ce_loss": stats["ce_loss"],
            "cam_loss": stats["cam_loss"],
            "train_acc": stats["accuracy"],
            "val_acc": val_metrics["accuracy"],
            "cam_entropy": stats["cam_entropy"],
            "cam_edge": stats["cam_edge"],
            "cam_compactness": stats["cam_compactness"],
            "discard_rate": stats["discard_rate"],
            "kept_accuracy": stats["kept_accuracy"],
            "discarded_accuracy": stats["discarded_accuracy"],
        })

        print(
            f"  [{epoch+1:2d}/{STAGE1_EPOCHS}] "
            f"loss={stats['loss']:.4f}  ce={stats['ce_loss']:.4f}  "
            f"cam={stats['cam_loss']:.4f}  "
            f"acc={stats['accuracy']:.4f}  val={val_metrics['accuracy']:.4f}  "
            f"disc={stats['discard_rate']:.3f}  "
            f"kept={stats['kept_accuracy']:.3f}  "
            f"best={best_val_acc:.4f}"
        )

    if best_state is not None:
        model.load_state_dict(best_state)

    # Temperature calibration
    opt_T, _ = optimize_temperature(model, val_loader, device)
    model.temperature.data.fill_(opt_T)
    print(f"  Optimal temperature: {opt_T:.4f}")

    # Final eval
    val_metrics = evaluate(model, val_loader, device)
    save_checkpoint(model, STAGE1_CKPT, STAGE1_EPOCHS, best_val_acc, stage=1)

    return val_metrics, val_loader, history


# =============================================================================
# STAGE 2: Heavy Augmentation Fine-tuning
# =============================================================================

def run_stage2(model, device, lambda_cam=0.0):
    """Fine-tune with heavy augmentation (blur, contrast, noise)."""
    print(f"\n{'=' * 60}")
    print("STAGE 2: HEAVY AUGMENTATION FINE-TUNING")
    print(f"{'=' * 60}")
    print(f"  Data       : {TRAIN_DIR} (same data, heavier augmentation)")
    print(f"  Epochs     : {STAGE2_EPOCHS}")
    print(f"  LR         : {STAGE2_LR}")
    print(f"  Batch size : {STAGE2_BATCH_SIZE}")
    print(f"  Augment    : heavy (blur={AUGMENTATION_HEAVY['motion_blur_p']}, "
          f"noise_std={AUGMENTATION_HEAVY['noise_std']}, "
          f"contrast={AUGMENTATION_HEAVY['contrast']})")
    print(f"  Lambda CAM : {lambda_cam}")

    train_transform = get_transforms(
        mode="train", augmentation_config=AUGMENTATION_HEAVY
    )
    val_transform = get_val_transforms()

    full_dataset = BrainTumorJPEGRaw(str(TRAIN_DIR), transform=None)
    train_idx, val_idx = stratified_split(full_dataset, VAL_FRACTION, SEED)

    train_dataset = BrainTumorJPEGRaw(str(TRAIN_DIR), transform=train_transform)
    val_dataset = BrainTumorJPEGRaw(str(TRAIN_DIR), transform=val_transform)

    train_loader = DataLoader(
        Subset(train_dataset, train_idx), batch_size=STAGE2_BATCH_SIZE,
        shuffle=True, num_workers=NUM_WORKERS, pin_memory=True,
    )
    val_loader = DataLoader(
        Subset(val_dataset, val_idx), batch_size=STAGE2_BATCH_SIZE,
        shuffle=False, num_workers=NUM_WORKERS, pin_memory=True,
    )

    print(f"  Train: {len(train_idx)} images")
    print(f"  Val  : {len(val_idx)} images")

    optimizer = torch.optim.Adam(model.parameters(), lr=STAGE2_LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=STAGE2_EPOCHS, eta_min=1e-6
    )

    best_val_acc = 0.0
    best_state = None
    history = []

    for epoch in range(STAGE2_EPOCHS):
        stats = train_one_epoch_cam(
            model, train_loader, optimizer, device, lambda_cam)
        scheduler.step()
        val_metrics = evaluate(model, val_loader, device)

        if val_metrics["accuracy"] > best_val_acc:
            best_val_acc = val_metrics["accuracy"]
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        history.append({
            "epoch": epoch + 1,
            "loss": stats["loss"],
            "ce_loss": stats["ce_loss"],
            "cam_loss": stats["cam_loss"],
            "train_acc": stats["accuracy"],
            "val_acc": val_metrics["accuracy"],
            "cam_entropy": stats["cam_entropy"],
            "cam_edge": stats["cam_edge"],
            "cam_compactness": stats["cam_compactness"],
            "discard_rate": stats["discard_rate"],
            "kept_accuracy": stats["kept_accuracy"],
            "discarded_accuracy": stats["discarded_accuracy"],
        })

        print(
            f"  [{epoch+1:2d}/{STAGE2_EPOCHS}] "
            f"loss={stats['loss']:.4f}  ce={stats['ce_loss']:.4f}  "
            f"cam={stats['cam_loss']:.4f}  "
            f"acc={stats['accuracy']:.4f}  val={val_metrics['accuracy']:.4f}  "
            f"disc={stats['discard_rate']:.3f}  "
            f"kept={stats['kept_accuracy']:.3f}  "
            f"best={best_val_acc:.4f}"
        )

    if best_state is not None:
        model.load_state_dict(best_state)

    # Temperature calibration
    opt_T, _ = optimize_temperature(model, val_loader, device)
    model.temperature.data.fill_(opt_T)
    print(f"  Optimal temperature: {opt_T:.4f}")

    val_metrics = evaluate(model, val_loader, device)
    save_checkpoint(model, STAGE2_CKPT, STAGE2_EPOCHS, best_val_acc, stage=2)

    return val_metrics, val_loader, history


# =============================================================================
# STAGE 3: Diverse Domain Fine-tuning
# =============================================================================

def run_stage3(model, device, lambda_cam=0.0):
    """Fine-tune on real DICOM-derived / diverse samples."""
    print(f"\n{'=' * 60}")
    print("STAGE 3: DIVERSE DOMAIN FINE-TUNING")
    print(f"{'=' * 60}")
    print(f"  Data       : {DIVERSE_DIR} + {DIVERSE_TRAINING_DIR}")
    print(f"  Epochs     : {STAGE3_EPOCHS}")
    print(f"  Encoder LR : {STAGE3_ENCODER_LR}")
    print(f"  FC LR      : {STAGE3_FC_LR}")
    print(f"  Batch size : {STAGE3_BATCH_SIZE}")
    print(f"  Augment    : standard (diverse data is already varied)")
    print(f"  Lambda CAM : {lambda_cam}")

    train_transform = get_train_transforms(preset="standard")
    val_transform = get_val_transforms()

    # Collect diverse data sources
    data_dirs = []
    if DIVERSE_DIR.exists():
        data_dirs.append(DIVERSE_DIR)
    if DIVERSE_TRAINING_DIR.exists():
        data_dirs.append(DIVERSE_TRAINING_DIR)

    if not data_dirs:
        print("  WARNING: No diverse data directories found. Skipping Stage 3.")
        return None, None, []

    # Load diverse dataset for training
    diverse_train = DiverseDataset(data_dirs, transform=train_transform)
    diverse_val = DiverseDataset(data_dirs, transform=val_transform)

    if len(diverse_train) == 0:
        print("  WARNING: No diverse images found. Skipping Stage 3.")
        return None, None, []

    print(f"  Total diverse images: {len(diverse_train)}")

    # Stratified split
    rng = np.random.RandomState(SEED)
    by_class = defaultdict(list)
    for i, (_, label) in enumerate(diverse_train.samples):
        by_class[label].append(i)

    train_idx, val_idx = [], []
    for label in sorted(by_class.keys()):
        indices = by_class[label]
        rng.shuffle(indices)
        n_val = max(1, int(len(indices) * VAL_FRACTION))
        val_idx.extend(indices[:n_val])
        train_idx.extend(indices[n_val:])

    train_loader = DataLoader(
        Subset(diverse_train, train_idx), batch_size=STAGE3_BATCH_SIZE,
        shuffle=True, num_workers=NUM_WORKERS, pin_memory=True,
    )
    val_loader = DataLoader(
        Subset(diverse_val, val_idx), batch_size=STAGE3_BATCH_SIZE,
        shuffle=False, num_workers=NUM_WORKERS, pin_memory=True,
    )

    print(f"  Train: {len(train_idx)} images")
    print(f"  Val  : {len(val_idx)} images")

    # Class distribution
    for cls_name, idx in DiverseDataset.CLASS_MAP.items():
        n = sum(1 for _, l in diverse_train.samples if l == idx)
        print(f"    {cls_name:15s}: {n}")

    # Differential LR: freeze-resistant fine-tuning
    encoder_params = []
    fc_params = []
    for name, param in model.named_parameters():
        if "backbone.fc" in name or "temperature" in name:
            fc_params.append(param)
        else:
            encoder_params.append(param)

    optimizer = torch.optim.Adam([
        {"params": encoder_params, "lr": STAGE3_ENCODER_LR},
        {"params": fc_params, "lr": STAGE3_FC_LR},
    ], weight_decay=1e-4)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=STAGE3_EPOCHS, eta_min=1e-7
    )

    best_val_acc = 0.0
    best_state = None
    history = []

    for epoch in range(STAGE3_EPOCHS):
        stats = train_one_epoch_cam(
            model, train_loader, optimizer, device, lambda_cam)
        scheduler.step()
        val_metrics = evaluate(model, val_loader, device)

        if val_metrics["accuracy"] > best_val_acc:
            best_val_acc = val_metrics["accuracy"]
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        history.append({
            "epoch": epoch + 1,
            "loss": stats["loss"],
            "ce_loss": stats["ce_loss"],
            "cam_loss": stats["cam_loss"],
            "train_acc": stats["accuracy"],
            "val_acc": val_metrics["accuracy"],
            "cam_entropy": stats["cam_entropy"],
            "cam_edge": stats["cam_edge"],
            "cam_compactness": stats["cam_compactness"],
            "discard_rate": stats["discard_rate"],
            "kept_accuracy": stats["kept_accuracy"],
            "discarded_accuracy": stats["discarded_accuracy"],
        })

        print(
            f"  [{epoch+1:2d}/{STAGE3_EPOCHS}] "
            f"loss={stats['loss']:.4f}  ce={stats['ce_loss']:.4f}  "
            f"cam={stats['cam_loss']:.4f}  "
            f"acc={stats['accuracy']:.4f}  val={val_metrics['accuracy']:.4f}  "
            f"disc={stats['discard_rate']:.3f}  "
            f"kept={stats['kept_accuracy']:.3f}  "
            f"best={best_val_acc:.4f}"
        )

    if best_state is not None:
        model.load_state_dict(best_state)

    # Temperature calibration
    opt_T, _ = optimize_temperature(model, val_loader, device)
    model.temperature.data.fill_(opt_T)
    print(f"  Optimal temperature: {opt_T:.4f}")

    val_metrics = evaluate(model, val_loader, device)
    save_checkpoint(model, STAGE3_CKPT, STAGE3_EPOCHS, best_val_acc, stage=3)

    return val_metrics, val_loader, history


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Progressive Domain Training")
    parser.add_argument("--resume-from", type=int, default=0,
                        help="Resume from stage N (load checkpoint N-1)")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--lambda-cam", type=float, default=LAMBDA_CAM_DEFAULT,
                        help="Weight for CAM quality regularization (0=disabled)")
    args = parser.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    lambda_cam = args.lambda_cam

    print("=" * 60)
    print("PROGRESSIVE DOMAIN TRAINING")
    print("=" * 60)
    print(f"  Device     : {device}")
    print(f"  Stages     : 3")
    print(f"  Resume from: {args.resume_from or 'start'}")
    print(f"  Lambda CAM : {lambda_cam}")

    # Create model
    model = DiverseModel(NUM_CLASSES).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters : {total_params:,}")

    report = {
        "method": "Progressive Domain Training",
        "config": {"lambda_cam": lambda_cam, "cam_edge_width": CAM_EDGE_WIDTH},
        "stages": {},
        "timestamp": datetime.now().isoformat(),
    }

    # Stage tracking
    stage_metrics = {}

    # ── Resume logic ──────────────────────────────────────────────────
    if args.resume_from >= 2 and STAGE1_CKPT.exists():
        print(f"\n  Loading Stage 1 checkpoint...")
        ckpt = torch.load(str(STAGE1_CKPT), map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"  Stage 1 val_acc={ckpt['val_accuracy']:.4f}")

    if args.resume_from >= 3 and STAGE2_CKPT.exists():
        print(f"\n  Loading Stage 2 checkpoint...")
        ckpt = torch.load(str(STAGE2_CKPT), map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"  Stage 2 val_acc={ckpt['val_accuracy']:.4f}")

    # ── Stage 1 ───────────────────────────────────────────────────────
    if args.resume_from < 2:
        t0 = time.time()
        s1_metrics, s1_val_loader, s1_history = run_stage1(model, device, lambda_cam)
        s1_time = time.time() - t0
        stage_metrics["stage1"] = s1_metrics
        report["stages"]["stage1"] = {
            "name": "Original Dataset Training",
            "data": str(TRAIN_DIR),
            "epochs": STAGE1_EPOCHS,
            "lr": STAGE1_LR,
            "lambda_cam": lambda_cam,
            "augmentation": "standard",
            "val_accuracy": s1_metrics["accuracy"],
            "val_per_class": s1_metrics["per_class_accuracy"],
            "val_ece": s1_metrics["ece"],
            "temperature": model.temperature.item(),
            "time_seconds": s1_time,
            "history": s1_history,
        }
        print(f"\n  Stage 1 complete: val_acc={s1_metrics['accuracy']:.4f}, "
              f"ECE={s1_metrics['ece']:.4f}, T={model.temperature.item():.4f}")

    # ── Stage 2 ───────────────────────────────────────────────────────
    if args.resume_from < 3:
        t0 = time.time()
        s2_metrics, s2_val_loader, s2_history = run_stage2(model, device, lambda_cam)
        s2_time = time.time() - t0
        stage_metrics["stage2"] = s2_metrics
        report["stages"]["stage2"] = {
            "name": "Heavy Augmentation Fine-tuning",
            "data": str(TRAIN_DIR),
            "epochs": STAGE2_EPOCHS,
            "lr": STAGE2_LR,
            "lambda_cam": lambda_cam,
            "augmentation": "heavy",
            "augmentation_config": AUGMENTATION_HEAVY,
            "val_accuracy": s2_metrics["accuracy"],
            "val_per_class": s2_metrics["per_class_accuracy"],
            "val_ece": s2_metrics["ece"],
            "temperature": model.temperature.item(),
            "time_seconds": s2_time,
            "history": s2_history,
        }
        print(f"\n  Stage 2 complete: val_acc={s2_metrics['accuracy']:.4f}, "
              f"ECE={s2_metrics['ece']:.4f}, T={model.temperature.item():.4f}")

    # ── Stage 3 ───────────────────────────────────────────────────────
    t0 = time.time()
    s3_metrics, s3_val_loader, s3_history = run_stage3(model, device, lambda_cam)
    s3_time = time.time() - t0
    if s3_metrics is not None:
        stage_metrics["stage3"] = s3_metrics
        report["stages"]["stage3"] = {
            "name": "Diverse Domain Fine-tuning",
            "data": f"{DIVERSE_DIR}, {DIVERSE_TRAINING_DIR}",
            "epochs": STAGE3_EPOCHS,
            "encoder_lr": STAGE3_ENCODER_LR,
            "fc_lr": STAGE3_FC_LR,
            "lambda_cam": lambda_cam,
            "augmentation": "standard (diverse data already varied)",
            "val_accuracy": s3_metrics["accuracy"],
            "val_per_class": s3_metrics["per_class_accuracy"],
            "val_ece": s3_metrics["ece"],
            "temperature": model.temperature.item(),
            "time_seconds": s3_time,
            "history": s3_history,
        }
        print(f"\n  Stage 3 complete: val_acc={s3_metrics['accuracy']:.4f}, "
              f"ECE={s3_metrics['ece']:.4f}, T={model.temperature.item():.4f}")

    # ── Test evaluation ───────────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print("FINAL TEST EVALUATION")
    print(f"{'=' * 60}")

    val_transform = get_val_transforms()
    test_dataset = BrainTumorJPEGRaw(str(TEST_DIR), transform=val_transform)
    test_dataset.samples = [
        (p, l) for p, l in test_dataset.samples if l < NUM_CLASSES
    ]
    test_loader = DataLoader(
        test_dataset, batch_size=STAGE1_BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True,
    )

    test_metrics = evaluate(model, test_loader, device)
    report["test"] = {
        "accuracy": test_metrics["accuracy"],
        "per_class_accuracy": test_metrics["per_class_accuracy"],
        "ece": test_metrics["ece"],
        "n_samples": test_metrics["n_samples"],
    }

    print(f"\n  Test Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"  Test ECE     : {test_metrics['ece']:.4f}")
    for cn, acc in test_metrics["per_class_accuracy"].items():
        print(f"    {cn:15s}: {acc:.4f}")

    # ── Stage comparison ──────────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print("STAGE COMPARISON")
    print(f"{'=' * 60}")
    print(f"  {'Stage':30s} {'Val Acc':>10s} {'ECE':>10s}")
    print(f"  {'-' * 50}")
    for stage_name, metrics in stage_metrics.items():
        print(f"  {stage_name:30s} {metrics['accuracy']:10.4f} {metrics['ece']:10.4f}")
    print(f"  {'Final (test)':30s} {test_metrics['accuracy']:10.4f} {test_metrics['ece']:10.4f}")

    report["comparison"] = {
        stage: {"val_accuracy": m["accuracy"], "val_ece": m["ece"]}
        for stage, m in stage_metrics.items()
    }
    report["comparison"]["final_test"] = {
        "accuracy": test_metrics["accuracy"],
        "ece": test_metrics["ece"],
    }

    # ── Save report ───────────────────────────────────────────────────
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_PATH, "w") as f:
        json.dump(report, f, indent=2, cls=NumpyEncoder)
    print(f"\n  Report saved: {REPORT_PATH}")

    print(f"\n{'=' * 60}")
    print("PROGRESSIVE DOMAIN TRAINING COMPLETE")
    print(f"{'=' * 60}")
    print(f"  Checkpoints:")
    for ckpt in [STAGE1_CKPT, STAGE2_CKPT, STAGE3_CKPT]:
        status = "saved" if ckpt.exists() else "skipped"
        print(f"    {ckpt.name}: {status}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
