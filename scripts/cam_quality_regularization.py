#!/usr/bin/env python3
"""
CAM Quality Regularization Training
======================================

Trains with: total_loss = classification_loss + λ * cam_quality_loss

Where cam_quality_loss = w_entropy * entropy + w_edge * edge + w_compact * compactness

Three loss terms penalize anatomically implausible CAM activations:
  1. Entropy penalty     — diffuse, unfocused activations
  2. Edge penalty        — activation at skull/image edges
  3. Compactness reward  — concentrated activation within brain mask

Uses differentiable CAM (FC weights × layer4 activations) so all losses
are end-to-end differentiable through a single backward pass.

Evaluation:
  - Classification accuracy (baseline vs. regularized)
  - CAM quality metrics: entropy, edge ratio, compactness, fragmentation
  - Anatomical sanity check failure rate

Usage:
    python scripts/cam_quality_regularization.py
    python scripts/cam_quality_regularization.py --lambda-cam 0.5 --epochs 8

Author: AutoScanAI Team
"""

import sys, json, math
from pathlib import Path
from collections import defaultdict

import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from inference_policy import CLASS_NAMES, _softmax, DomainTemperatureScaler
from brain_mask import extract_brain_mask
from cam_quality_loss import (
    differentiable_cam,
    cam_entropy_loss,
    cam_edge_activation_loss,
    cam_compactness_loss,
    compute_cam_quality_loss,
)
from anatomical_sanity import run_anatomical_sanity_checks


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class DiverseModel(nn.Module):
    def __init__(self, num_classes=4, dropout=0.0):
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


def _get_fc_layer(model):
    """Extract the Linear layer from the model FC head."""
    fc = model.backbone.fc
    if isinstance(fc, nn.Sequential):
        for m in fc:
            if isinstance(m, nn.Linear):
                return m
    return fc


# ---------------------------------------------------------------------------
# GradCAM for evaluation (not used in training)
# ---------------------------------------------------------------------------

class SimpleGradCAM:
    """Lightweight GradCAM for evaluation only."""

    def __init__(self, model, device):
        self.model = model
        self.device = device
        self._activation = None
        self._gradient = None
        target = model.backbone.layer4[-1]
        target.register_forward_hook(self._fwd_hook)
        target.register_full_backward_hook(self._bwd_hook)

    def _fwd_hook(self, module, inp, out):
        self._activation = out.detach()

    def _bwd_hook(self, module, grad_in, grad_out):
        self._gradient = grad_out[0].detach()

    @torch.no_grad()
    def generate(self, x, target_class=None):
        self.model.zero_grad()
        with torch.enable_grad():
            x_req = x.clone().requires_grad_(True)
            logits = self.model(x_req)
            if target_class is None:
                target_class = logits.argmax(1).item()
            logits[0, target_class].backward()

        act = self._activation[0]
        grad = self._gradient[0]
        weights = grad.mean(dim=(1, 2))
        cam = F.relu((weights[:, None, None] * act).sum(0))
        cam = cam.cpu().numpy()
        if cam.max() > 0:
            cam = cam / cam.max()
        cam = cv2.resize(cam, (224, 224), interpolation=cv2.INTER_CUBIC)
        cam = np.clip(cam, 0, 1).astype(np.float32)
        return cam, target_class, logits.detach().cpu().numpy()[0]


# ---------------------------------------------------------------------------
# Dataset with pre-computed brain masks
# ---------------------------------------------------------------------------

class TrainingDataset(Dataset):
    """Training dataset with pre-computed brain masks for CAM regularization."""

    def __init__(self, data_dir, transform):
        self.transform = transform
        self.samples = []  # (img_224, label, brain_mask_224)

        data_dir = Path(data_dir)
        for ci, cn in enumerate(CLASS_NAMES):
            cd = data_dir / cn
            if not cd.exists():
                continue
            for p in sorted(cd.glob("*.jpg")):
                img = np.array(Image.open(p).convert("L"))
                img = cv2.resize(img, (224, 224))
                img_eq = cv2.equalizeHist(img)

                try:
                    mask = extract_brain_mask(img, method="otsu")
                except Exception:
                    mask = np.ones((224, 224), dtype=bool)

                self.samples.append((img_eq, ci, mask.astype(np.float32)))

        print(f"  Loaded {len(self.samples)} training images with brain masks")

    def _to_tensor(self, img_np):
        rgb = np.stack([img_np] * 3, axis=-1)
        pil = Image.fromarray(rgb.astype(np.uint8))
        return self.transform(pil)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_np, label, mask = self.samples[idx]
        tensor = self._to_tensor(img_np)
        mask_tensor = torch.from_numpy(mask)
        return tensor, label, mask_tensor


# ---------------------------------------------------------------------------
# Training with CAM quality regularization
# ---------------------------------------------------------------------------

def train_epoch_cam_reg(model, loader, optimizer, device,
                         lambda_cam=0.1, label_smoothing=0.1):
    """Train one epoch with classification + CAM quality loss."""
    model.train()
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    # Hook to capture layer4 activations during forward pass
    activations_store = {}

    def hook_fn(module, inp, out):
        activations_store["layer4"] = out

    hook = model.backbone.layer4.register_forward_hook(hook_fn)

    fc_layer = _get_fc_layer(model)

    total_ce, total_cam, total_loss_sum = 0.0, 0.0, 0.0
    correct, total = 0, 0
    cam_components_sum = defaultdict(float)

    for images, labels, brain_masks in loader:
        images = images.to(device)
        labels = labels.to(device)
        brain_masks = brain_masks.to(device)

        optimizer.zero_grad()

        # Forward pass (also populates activations_store via hook)
        logits = model(images)
        ce_loss = criterion(logits, labels)

        # Compute differentiable CAM
        layer4_act = activations_store["layer4"]
        cam = differentiable_cam(
            layer4_act, fc_layer.weight, labels, input_size=(224, 224))

        # CAM quality loss
        cam_loss, components = compute_cam_quality_loss(
            cam, brain_masks, edge_width=12)

        # Total loss
        loss = ce_loss + lambda_cam * cam_loss
        loss.backward()
        optimizer.step()

        bs = labels.size(0)
        total_ce += ce_loss.item() * bs
        total_cam += cam_loss.item() * bs
        total_loss_sum += loss.item() * bs
        correct += logits.argmax(1).eq(labels).sum().item()
        total += bs
        for k, v in components.items():
            cam_components_sum[k] += v * bs

    hook.remove()

    n = total
    return {
        "loss": total_loss_sum / n,
        "ce_loss": total_ce / n,
        "cam_loss": total_cam / n,
        "accuracy": correct / n,
        "cam_entropy": cam_components_sum["entropy"] / n,
        "cam_edge": cam_components_sum["edge"] / n,
        "cam_compactness": cam_components_sum["compactness"] / n,
    }


def train_epoch_baseline(model, loader, optimizer, device, label_smoothing=0.1):
    """Train one epoch with classification loss only (baseline)."""
    model.train()
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    total_loss, correct, total = 0.0, 0, 0
    for images, labels, _masks in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * labels.size(0)
        correct += logits.argmax(1).eq(labels).sum().item()
        total += labels.size(0)

    return {"loss": total_loss / total, "accuracy": correct / total}


# ---------------------------------------------------------------------------
# CAM quality evaluation
# ---------------------------------------------------------------------------

def evaluate_cam_quality(model, device, transform, test_dir, cam_threshold=0.5):
    """Evaluate CAM quality metrics and anatomical sanity on test set."""
    model.eval()
    test_dir = Path(test_dir)
    temp_scaler = DomainTemperatureScaler()
    grad_cam = SimpleGradCAM(model, device)

    records = []
    for ci, cn in enumerate(CLASS_NAMES):
        cd = test_dir / cn
        if not cd.exists():
            continue
        for p in tqdm(sorted(cd.glob("*.jpg")), desc=f"  eval {cn}"):
            img_gray = np.array(Image.open(p).convert("L"))
            img_resized = cv2.resize(img_gray, (224, 224))
            img_eq = cv2.equalizeHist(img_resized)

            # Inference
            rgb = np.stack([img_eq] * 3, axis=-1).astype(np.uint8)
            pil = Image.fromarray(rgb)
            tensor = transform(pil).unsqueeze(0).to(device)
            T = temp_scaler.get_temperature(img_eq)

            cam_np, pred_class, logits = grad_cam.generate(tensor)
            probs = _softmax(logits / T)
            confidence = float(probs.max())

            # Brain mask
            try:
                brain_mask = extract_brain_mask(img_resized, method="otsu")
            except Exception:
                brain_mask = np.ones((224, 224), dtype=bool)

            # CAM quality metrics (numpy)
            cam_bin = (cam_np > cam_threshold)
            total_act = float(cam_np.sum()) + 1e-8

            # Entropy
            flat = cam_np.flatten()
            flat_sum = flat.sum() + 1e-8
            p = flat / flat_sum
            cam_entropy = float(-np.sum(p * np.log(p + 1e-10)))
            max_ent = float(np.log(len(flat)))
            norm_entropy = cam_entropy / (max_ent + 1e-8)

            # Edge ratio (image border 15px)
            edge_mask = np.zeros_like(cam_np, dtype=bool)
            edge_mask[:15, :] = True
            edge_mask[-15:, :] = True
            edge_mask[:, :15] = True
            edge_mask[:, -15:] = True
            edge_ratio = float((cam_np * edge_mask).sum()) / total_act

            # Brain containment
            brain_act = float((cam_np * brain_mask.astype(float)).sum())
            containment = brain_act / total_act

            # Spatial compactness (weighted std of coordinates)
            if cam_np.sum() > 1e-8:
                ys, xs = np.mgrid[:224, :224]
                p_spatial = cam_np / cam_np.sum()
                mean_y = (p_spatial * ys).sum()
                mean_x = (p_spatial * xs).sum()
                var_y = (p_spatial * (ys - mean_y) ** 2).sum()
                var_x = (p_spatial * (xs - mean_x) ** 2).sum()
                spatial_spread = float(np.sqrt(var_y + var_x)) / 224.0
            else:
                spatial_spread = 0.0

            # Anatomical sanity checks
            sanity = run_anatomical_sanity_checks(
                cam_np, brain_mask,
                cam_threshold=cam_threshold,
                predicted_class=pred_class,
            )

            is_correct = (pred_class == ci)

            records.append({
                "true_class": ci,
                "pred_class": pred_class,
                "confidence": confidence,
                "is_correct": is_correct,
                "norm_entropy": norm_entropy,
                "edge_ratio": edge_ratio,
                "containment": containment,
                "spatial_spread": spatial_spread,
                "any_flagged": not sanity.all_passed,
                "num_failures": sanity.num_failures,
                "num_warnings": sanity.num_warnings,
                "worst_severity": sanity.worst_severity,
            })

    return records


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="CAM Quality Regularization Training")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lambda-cam", type=float, default=0.1,
                        help="Weight for CAM quality loss")
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--cam-threshold", type=float, default=0.5)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 70)
    print("CAM QUALITY REGULARIZATION TRAINING")
    print("=" * 70)
    print(f"Device           : {device}")
    print(f"Epochs           : {args.epochs}")
    print(f"Learning rate    : {args.lr}")
    print(f"Lambda (CAM)     : {args.lambda_cam}")
    print(f"Label smoothing  : {args.label_smoothing}")
    print(f"Batch size       : {args.batch_size}")
    print(f"CAM threshold    : {args.cam_threshold}")
    print()

    # Load checkpoint
    ckpt_path = ROOT / "models" / "autoscanai_diverse_trained.pth"
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])

    train_dir = ROOT / "data" / "Training"
    test_dir = ROOT / "data" / "Testing"

    # -----------------------------------------------------------------------
    # Step 1: Load training data with brain masks
    # -----------------------------------------------------------------------
    print("STEP 1: LOAD TRAINING DATA + BRAIN MASKS")
    print("=" * 70)
    dataset = TrainingDataset(train_dir, transform)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        num_workers=0)

    # -----------------------------------------------------------------------
    # Step 2: Train baseline (classification only, from scratch checkpoint)
    # -----------------------------------------------------------------------
    print(f"\nSTEP 2: TRAIN BASELINE (classification only, {args.epochs} epochs)")
    print("=" * 70)

    model_baseline = DiverseModel(4)
    model_baseline.load_state_dict(ckpt["model_state_dict"], strict=False)
    model_baseline = model_baseline.to(device)
    opt_baseline = torch.optim.Adam(model_baseline.parameters(), lr=args.lr)

    baseline_history = []
    for epoch in range(args.epochs):
        stats = train_epoch_baseline(
            model_baseline, loader, opt_baseline, device, args.label_smoothing)
        baseline_history.append(stats)
        print(f"  Epoch {epoch+1}/{args.epochs}  "
              f"loss={stats['loss']:.4f}  acc={stats['accuracy']:.1%}")

    # -----------------------------------------------------------------------
    # Step 3: Train with CAM quality regularization (from same checkpoint)
    # -----------------------------------------------------------------------
    print(f"\nSTEP 3: TRAIN WITH CAM REGULARIZATION "
          f"(λ={args.lambda_cam}, {args.epochs} epochs)")
    print("=" * 70)

    model_camreg = DiverseModel(4)
    model_camreg.load_state_dict(ckpt["model_state_dict"], strict=False)
    model_camreg = model_camreg.to(device)
    opt_camreg = torch.optim.Adam(model_camreg.parameters(), lr=args.lr)

    camreg_history = []
    for epoch in range(args.epochs):
        stats = train_epoch_cam_reg(
            model_camreg, loader, opt_camreg, device,
            lambda_cam=args.lambda_cam, label_smoothing=args.label_smoothing)
        camreg_history.append(stats)
        print(f"  Epoch {epoch+1}/{args.epochs}  "
              f"loss={stats['loss']:.4f}  ce={stats['ce_loss']:.4f}  "
              f"cam={stats['cam_loss']:.4f}  acc={stats['accuracy']:.1%}  "
              f"ent={stats['cam_entropy']:.3f}  edge={stats['cam_edge']:.3f}  "
              f"compact={stats['cam_compactness']:.3f}")

    # -----------------------------------------------------------------------
    # Step 4: Evaluate both models on test set
    # -----------------------------------------------------------------------
    print(f"\nSTEP 4: EVALUATE ON TEST SET")
    print("=" * 70)

    model_baseline.eval()
    model_camreg.eval()

    print("\n  Evaluating baseline...")
    baseline_records = evaluate_cam_quality(
        model_baseline, device, transform, test_dir, args.cam_threshold)

    print("\n  Evaluating CAM-regularized...")
    camreg_records = evaluate_cam_quality(
        model_camreg, device, transform, test_dir, args.cam_threshold)

    # -----------------------------------------------------------------------
    # Step 5: Aggregate results
    # -----------------------------------------------------------------------
    def aggregate(records):
        n = len(records)
        accuracy = sum(r["is_correct"] for r in records) / n
        mean_entropy = np.mean([r["norm_entropy"] for r in records])
        mean_edge = np.mean([r["edge_ratio"] for r in records])
        mean_containment = np.mean([r["containment"] for r in records])
        mean_spread = np.mean([r["spatial_spread"] for r in records])
        flagged = sum(r["any_flagged"] for r in records)
        flag_rate = flagged / n

        incorrect = [r for r in records if not r["is_correct"]]
        n_incorrect = len(incorrect)
        n_flagged_incorrect = sum(r["any_flagged"] for r in incorrect)
        error_catch_rate = n_flagged_incorrect / n_incorrect if n_incorrect > 0 else 0.0

        correct_recs = [r for r in records if r["is_correct"]]
        n_correct = len(correct_recs)
        n_flagged_correct = sum(r["any_flagged"] for r in correct_recs)
        false_flag_rate = n_flagged_correct / n_correct if n_correct > 0 else 0.0

        return {
            "accuracy": accuracy,
            "mean_entropy": float(mean_entropy),
            "mean_edge_ratio": float(mean_edge),
            "mean_containment": float(mean_containment),
            "mean_spatial_spread": float(mean_spread),
            "flag_rate": flag_rate,
            "error_catch_rate": error_catch_rate,
            "false_flag_rate": false_flag_rate,
            "total": n,
            "correct": n - n_incorrect,
            "incorrect": n_incorrect,
            "flagged": flagged,
        }

    baseline_agg = aggregate(baseline_records)
    camreg_agg = aggregate(camreg_records)

    print(f"\n{'RESULTS COMPARISON':=^70}")
    print(f"  {'Metric':25s} {'Baseline':>12s} {'CAM-Reg':>12s} {'Delta':>12s}")
    print(f"  {'-' * 65}")

    comparisons = [
        ("Accuracy", "accuracy", True),
        ("Mean CAM Entropy", "mean_entropy", False),
        ("Mean Edge Ratio", "mean_edge_ratio", False),
        ("Mean Containment", "mean_containment", True),
        ("Mean Spatial Spread", "mean_spatial_spread", False),
        ("Flag Rate", "flag_rate", False),
        ("Error Catch Rate", "error_catch_rate", True),
        ("False Flag Rate", "false_flag_rate", False),
    ]

    for label, key, higher_better in comparisons:
        b = baseline_agg[key]
        c = camreg_agg[key]
        d = c - b
        arrow = "+" if d > 0 else ""
        tag = ""
        if abs(d) > 0.005:
            if (higher_better and d > 0) or (not higher_better and d < 0):
                tag = " [IMPROVED]"
            else:
                tag = " [WORSE]"
        print(f"  {label:25s} {b:12.4f} {c:12.4f} {arrow}{d:11.4f}{tag}")

    # Per-class accuracy
    print(f"\n{'PER-CLASS ACCURACY':=^70}")
    print(f"  {'Class':15s} {'Baseline':>10s} {'CAM-Reg':>10s} {'Delta':>10s}")
    print(f"  {'-' * 50}")
    for ci, cn in enumerate(CLASS_NAMES):
        b_class = [r for r in baseline_records if r["true_class"] == ci]
        c_class = [r for r in camreg_records if r["true_class"] == ci]
        b_acc = sum(r["is_correct"] for r in b_class) / len(b_class) if b_class else 0
        c_acc = sum(r["is_correct"] for r in c_class) / len(c_class) if c_class else 0
        print(f"  {cn:15s} {b_acc:10.1%} {c_acc:10.1%} {c_acc - b_acc:+10.2%}")

    # -----------------------------------------------------------------------
    # Step 6: Save
    # -----------------------------------------------------------------------
    print(f"\nSTEP 6: SAVE RESULTS")
    print("=" * 70)

    save_path = ROOT / "models" / "autoscanai_cam_regularized.pth"
    torch.save({
        "model_state_dict": model_camreg.state_dict(),
        "config": {
            "epochs": args.epochs,
            "lr": args.lr,
            "lambda_cam": args.lambda_cam,
            "label_smoothing": args.label_smoothing,
        },
        "training_history": camreg_history,
    }, str(save_path))
    print(f"  Model: {save_path}")

    report = {
        "config": {
            "epochs": args.epochs,
            "lr": args.lr,
            "lambda_cam": args.lambda_cam,
            "label_smoothing": args.label_smoothing,
            "cam_threshold": args.cam_threshold,
        },
        "baseline": baseline_agg,
        "cam_regularized": camreg_agg,
        "baseline_history": baseline_history,
        "cam_reg_history": camreg_history,
    }

    metrics_path = ROOT / "baselines" / "v1" / "cam_quality_regularization.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"  Metrics: {metrics_path}")

    # -----------------------------------------------------------------------
    # Visualization
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))

    # Panel 1: Training loss curves
    ax = axes[0, 0]
    epochs_x = range(1, args.epochs + 1)
    ax.plot(epochs_x, [h["loss"] for h in baseline_history],
            "b-o", label="Baseline", markersize=4)
    ax.plot(epochs_x, [h["loss"] for h in camreg_history],
            "r-s", label="CAM-Reg (total)", markersize=4)
    ax.plot(epochs_x, [h["ce_loss"] for h in camreg_history],
            "r--^", label="CAM-Reg (CE only)", markersize=4, alpha=0.7)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training Loss", fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Panel 2: CAM loss components over training
    ax = axes[0, 1]
    ax.plot(epochs_x, [h["cam_entropy"] for h in camreg_history],
            "g-o", label="Entropy", markersize=4)
    ax.plot(epochs_x, [h["cam_edge"] for h in camreg_history],
            "r-s", label="Edge", markersize=4)
    ax.plot(epochs_x, [h["cam_compactness"] for h in camreg_history],
            "b-^", label="Compactness", markersize=4)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss Component")
    ax.set_title("CAM Quality Loss Components", fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Panel 3: CAM metrics comparison (bar chart)
    ax = axes[0, 2]
    metrics_to_plot = ["mean_entropy", "mean_edge_ratio", "mean_spatial_spread"]
    labels_plot = ["Entropy", "Edge Ratio", "Spread"]
    x = np.arange(len(labels_plot))
    w = 0.35
    b_vals = [baseline_agg[m] for m in metrics_to_plot]
    c_vals = [camreg_agg[m] for m in metrics_to_plot]
    bars1 = ax.bar(x - w/2, b_vals, w, label="Baseline", color="steelblue")
    bars2 = ax.bar(x + w/2, c_vals, w, label="CAM-Reg", color="coral")
    ax.set_ylabel("Value")
    ax.set_title("CAM Quality Metrics (lower = better)", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels_plot)
    ax.legend()
    ax.grid(True, alpha=0.3)
    for bar in list(bars1) + list(bars2):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{bar.get_height():.3f}", ha="center", fontsize=7)

    # Panel 4: Accuracy + containment comparison
    ax = axes[1, 0]
    metrics2 = ["accuracy", "mean_containment"]
    labels2 = ["Accuracy", "Containment"]
    x2 = np.arange(len(labels2))
    b2 = [baseline_agg[m] for m in metrics2]
    c2 = [camreg_agg[m] for m in metrics2]
    bars1 = ax.bar(x2 - w/2, b2, w, label="Baseline", color="steelblue")
    bars2 = ax.bar(x2 + w/2, c2, w, label="CAM-Reg", color="coral")
    ax.set_ylabel("Value")
    ax.set_title("Accuracy & Containment (higher = better)", fontweight="bold")
    ax.set_xticks(x2)
    ax.set_xticklabels(labels2)
    ax.legend()
    ax.set_ylim(0, 1.1)
    ax.grid(True, alpha=0.3)
    for bar in list(bars1) + list(bars2):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{bar.get_height():.3f}", ha="center", fontsize=8)

    # Panel 5: Anatomical failure rates
    ax = axes[1, 1]
    metrics3 = ["flag_rate", "error_catch_rate", "false_flag_rate"]
    labels3 = ["Flag Rate", "Error Catch", "False Flag"]
    x3 = np.arange(len(labels3))
    b3 = [baseline_agg[m] for m in metrics3]
    c3 = [camreg_agg[m] for m in metrics3]
    bars1 = ax.bar(x3 - w/2, b3, w, label="Baseline", color="steelblue")
    bars2 = ax.bar(x3 + w/2, c3, w, label="CAM-Reg", color="coral")
    ax.set_ylabel("Rate")
    ax.set_title("Anatomical Sanity Rates", fontweight="bold")
    ax.set_xticks(x3)
    ax.set_xticklabels(labels3)
    ax.legend()
    ax.set_ylim(0, 1.1)
    ax.grid(True, alpha=0.3)
    for bar in list(bars1) + list(bars2):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{bar.get_height():.2f}", ha="center", fontsize=7)

    # Panel 6: Summary text
    ax = axes[1, 2]
    ax.axis("off")
    txt = (
        "CAM QUALITY REGULARIZATION\n"
        f"{'=' * 35}\n\n"
        f"Lambda (CAM)   : {args.lambda_cam}\n"
        f"Epochs         : {args.epochs}\n"
        f"Learning rate  : {args.lr}\n\n"
        f"BASELINE\n"
        f"  Accuracy     : {baseline_agg['accuracy']:.1%}\n"
        f"  Entropy      : {baseline_agg['mean_entropy']:.3f}\n"
        f"  Edge ratio   : {baseline_agg['mean_edge_ratio']:.3f}\n"
        f"  Containment  : {baseline_agg['mean_containment']:.3f}\n"
        f"  Flag rate    : {baseline_agg['flag_rate']:.1%}\n\n"
        f"CAM-REGULARIZED\n"
        f"  Accuracy     : {camreg_agg['accuracy']:.1%}\n"
        f"  Entropy      : {camreg_agg['mean_entropy']:.3f}\n"
        f"  Edge ratio   : {camreg_agg['mean_edge_ratio']:.3f}\n"
        f"  Containment  : {camreg_agg['mean_containment']:.3f}\n"
        f"  Flag rate    : {camreg_agg['flag_rate']:.1%}\n"
    )
    ax.text(0.05, 0.95, txt, transform=ax.transAxes, fontsize=9,
            va="top", fontfamily="monospace",
            bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.9))

    plt.suptitle("CAM Quality Regularization: Baseline vs. Regularized",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig_path = ROOT / "docs" / "dicom_pipeline" / "cam_quality_regularization.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(fig_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Figure: {fig_path}")

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)


if __name__ == "__main__":
    main()
