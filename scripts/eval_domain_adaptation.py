#!/usr/bin/env python3
"""
Domain Adaptation Analysis — Stratified Evaluation
=====================================================

Evaluates the progressive-domain-trained model on data/Testing/ and
stratifies accuracy along 4 axes:

  1. Tumor size      — GradCAM activation area
  2. CAM compactness — activation / bounding-box ratio
  3. Blur level      — Laplacian variance
  4. Slice position  — brain-mask coverage (proxy for axial centrality)

Output: docs/domain_adaptation_analysis.json

Usage:
    python scripts/eval_domain_adaptation.py
    python scripts/eval_domain_adaptation.py --device cpu
    python scripts/eval_domain_adaptation.py --cam-threshold 0.3
    python scripts/eval_domain_adaptation.py --checkpoint models/progressive_stage1.pth

Author: AutoScanAI Team
"""

import argparse
import json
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
from skimage.transform import resize as sk_resize
from torchvision import models
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dataset import BrainTumorJPEGRaw
from transforms_config import get_val_transforms
from brain_mask import get_brain_mask

# =============================================================================
# CONSTANTS
# =============================================================================

CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]
NUM_CLASSES = 4
TEST_DIR = ROOT / "data" / "Testing"
DEFAULT_CHECKPOINT = ROOT / "models" / "progressive_stage3.pth"
OUTPUT_PATH = ROOT / "docs" / "domain_adaptation_analysis.json"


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


def load_progressive_model(ckpt_path, device):
    """Load DiverseModel from a progressive training checkpoint."""
    model = DiverseModel(num_classes=NUM_CLASSES)
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device)
    model.eval()
    return model, ckpt


# =============================================================================
# GRADCAM
# =============================================================================

def compute_gradcam(model, img_tensor, target_class, target_layer):
    """Compute GradCAM heatmap for a target class.

    Args:
        model: DiverseModel in eval mode.
        img_tensor: (1, 1, 224, 224) normalized tensor on the correct device.
        target_class: int, class index to explain.
        target_layer: nn.Module to hook (e.g. model.backbone.layer4[-1]).

    Returns:
        heatmap: np.ndarray (224, 224), values in [0, 1].
    """
    activations = []
    gradients = []

    def fwd_hook(module, inp, out):
        activations.append(out.detach())

    def bwd_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0].detach())

    fwd_handle = target_layer.register_forward_hook(fwd_hook)
    bwd_handle = target_layer.register_full_backward_hook(bwd_hook)

    try:
        output = model(img_tensor)
        model.zero_grad()
        output[0, target_class].backward()

        act = activations[0][0].cpu().numpy()    # (C, H, W)
        grad = gradients[0][0].cpu().numpy()     # (C, H, W)

        # Channel weights = global average pooling of gradients
        weights = np.mean(grad, axis=(1, 2))     # (C,)

        # Weighted combination + ReLU
        cam = np.zeros(act.shape[1:], dtype=np.float32)
        for k, w in enumerate(weights):
            cam += w * act[k]
        cam = np.maximum(cam, 0)

        # Normalize
        if cam.max() > 0:
            cam = cam / cam.max()

        # Upsample to 224×224
        heatmap = sk_resize(
            cam, (224, 224), order=1,
            preserve_range=True, anti_aliasing=True,
        ).astype(np.float32)

        if heatmap.max() > 0:
            heatmap = heatmap / heatmap.max()

        return heatmap
    finally:
        fwd_handle.remove()
        bwd_handle.remove()


# =============================================================================
# METRIC COMPUTATION
# =============================================================================

def compute_tumor_size(heatmap, threshold=0.3, is_notumor=False):
    """Estimate tumor size as fraction of image above GradCAM threshold.

    For notumor class returns 0.0 by definition.
    """
    if is_notumor:
        return 0.0
    return float((heatmap >= threshold).sum() / heatmap.size)


def compute_cam_compactness(heatmap, threshold=0.3):
    """CAM compactness = activation_area / bounding_box_area.

    High (→1.0) = compact blob.  Low (→0.0) = scattered.
    Returns 0.0 if no activation above threshold.
    """
    binary = heatmap >= threshold
    if binary.sum() == 0:
        return 0.0

    activation_area = int(binary.sum())

    rows = np.any(binary, axis=1)
    cols = np.any(binary, axis=0)
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]

    bbox_area = (rmax - rmin + 1) * (cmax - cmin + 1)
    if bbox_area == 0:
        return 0.0

    return float(activation_area / bbox_area)


def compute_blur_level(image_np):
    """Estimate blur via Laplacian variance (higher = sharper)."""
    if image_np.dtype != np.uint8:
        img = (image_np * 255).astype(np.uint8) if image_np.max() <= 1.0 else image_np.astype(np.uint8)
    else:
        img = image_np
    laplacian = cv2.Laplacian(img, cv2.CV_64F)
    return float(laplacian.var())


def compute_slice_position(image_np):
    """Brain-mask coverage as proxy for axial slice centrality.

    Central slices show more brain tissue (higher coverage).
    Uses Otsu thresholding (not atlas) so coverage reflects actual
    image content rather than a fixed atlas shape.
    """
    try:
        from brain_mask import extract_brain_mask
        mask = extract_brain_mask(image_np, method="otsu")
        return float(mask.sum() / mask.size)
    except Exception:
        return 0.5  # fallback


# =============================================================================
# BINNING
# =============================================================================

def bin_values_quantile(values, n_bins=3, bin_names=None):
    """Assign quantile-based bin labels (tertiles by default).

    Returns:
        bin_labels: list[str], same length as values.
        bin_boundaries: dict mapping bin_name → (low, high).
    """
    arr = np.array(values, dtype=np.float64)
    quantiles = np.linspace(0, 100, n_bins + 1)
    boundaries = np.percentile(arr, quantiles)

    # Make sure boundaries are strictly non-decreasing and handle ties
    for i in range(1, len(boundaries)):
        if boundaries[i] <= boundaries[i - 1]:
            boundaries[i] = boundaries[i - 1] + 1e-12

    bin_labels = []
    for v in arr:
        assigned = False
        for i in range(n_bins):
            if i == n_bins - 1:
                bin_labels.append(bin_names[i])
                assigned = True
                break
            if v <= boundaries[i + 1]:
                bin_labels.append(bin_names[i])
                assigned = True
                break
        if not assigned:
            bin_labels.append(bin_names[-1])

    bin_boundaries = {}
    for i, name in enumerate(bin_names):
        bin_boundaries[name] = [float(boundaries[i]), float(boundaries[i + 1])]

    return bin_labels, bin_boundaries


# =============================================================================
# ECE
# =============================================================================

def compute_ece(probs, labels, n_bins=15):
    """Expected Calibration Error."""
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
    return ece / len(labels) if len(labels) > 0 else 0.0


# =============================================================================
# AGGREGATION
# =============================================================================

def aggregate_by_axis(per_image_data, axis_key):
    """Compute accuracy, ECE, per-class accuracy for each bin of an axis."""
    bins = defaultdict(list)
    for item in per_image_data:
        bins[item[axis_key]].append(item)

    result = {}
    for bin_name, items in sorted(bins.items()):
        true = np.array([it["true_class"] for it in items])
        pred = np.array([it["pred_class"] for it in items])
        probs = np.array([it["probs"] for it in items])

        acc = float((true == pred).mean())
        ece = compute_ece(probs, true)

        per_class = {}
        for ci, cn in enumerate(CLASS_NAMES):
            mask = true == ci
            if mask.sum() > 0:
                per_class[cn] = float((pred[mask] == ci).mean())
            else:
                per_class[cn] = None

        result[bin_name] = {
            "accuracy": acc,
            "n_samples": len(items),
            "ece": ece,
            "per_class": per_class,
        }

    return result


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Domain Adaptation Analysis — Stratified Evaluation"
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--cam-threshold", type=float, default=0.3,
                        help="GradCAM threshold for tumor-size and compactness")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Model checkpoint (default: progressive_stage3.pth)")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(args.checkpoint) if args.checkpoint else DEFAULT_CHECKPOINT

    print("=" * 60)
    print("DOMAIN ADAPTATION ANALYSIS")
    print("=" * 60)
    print(f"  Device        : {device}")
    print(f"  Checkpoint    : {ckpt_path.name}")
    print(f"  CAM threshold : {args.cam_threshold}")

    # ── Load model ────────────────────────────────────────────────────
    if not ckpt_path.exists():
        print(f"\nERROR: Checkpoint not found: {ckpt_path}")
        sys.exit(1)

    model, ckpt_info = load_progressive_model(ckpt_path, device)
    target_layer = model.backbone.layer4[-1]
    print(f"  Temperature   : {model.temperature.item():.4f}")

    # ── Load test data ────────────────────────────────────────────────
    test_dataset = BrainTumorJPEGRaw(str(TEST_DIR), transform=None)
    test_dataset.samples = [
        (p, l) for p, l in test_dataset.samples if l < NUM_CLASSES
    ]
    val_transform = get_val_transforms()

    print(f"  Test images   : {len(test_dataset.samples)}")

    # ── Process each image ────────────────────────────────────────────
    print(f"\nProcessing {len(test_dataset.samples)} images...")
    per_image_data = []
    t0 = time.time()

    for idx, (img_path, true_label) in enumerate(
        tqdm(test_dataset.samples, desc="Evaluating")
    ):
        # Load raw image for image-level metrics
        raw_img = np.array(Image.open(img_path).convert("L"))

        # Preprocess for model
        pil_img = Image.open(img_path).convert("L")
        img_tensor = val_transform(pil_img).unsqueeze(0).to(device)

        # Forward pass for prediction
        with torch.no_grad():
            logits = model(img_tensor)
            probs = F.softmax(logits, dim=1)
            pred_class = probs.argmax(dim=1).item()
            confidence = probs.max(dim=1).values.item()
            probs_np = probs[0].cpu().numpy()

        # GradCAM (needs gradients)
        heatmap = compute_gradcam(model, img_tensor, pred_class, target_layer)

        # 4 metric axes
        is_notumor = true_label == 2
        tumor_size = compute_tumor_size(heatmap, args.cam_threshold, is_notumor)
        cam_compactness = compute_cam_compactness(heatmap, args.cam_threshold)
        blur_level = compute_blur_level(raw_img)
        slice_position = compute_slice_position(raw_img)

        per_image_data.append({
            "path": str(img_path.relative_to(ROOT)),
            "true_class": int(true_label),
            "true_class_name": CLASS_NAMES[true_label],
            "pred_class": int(pred_class),
            "pred_class_name": CLASS_NAMES[pred_class],
            "confidence": float(confidence),
            "probs": probs_np.tolist(),
            "correct": int(pred_class == true_label),
            "tumor_size": tumor_size,
            "cam_compactness": cam_compactness,
            "blur_level": blur_level,
            "slice_position": slice_position,
        })

    elapsed = time.time() - t0
    print(f"  Done in {elapsed:.1f}s ({elapsed / len(per_image_data) * 1000:.0f}ms/image)")

    # ── Binning ───────────────────────────────────────────────────────
    print("\nBinning metrics into tertiles...")

    tumor_sizes = [d["tumor_size"] for d in per_image_data]
    compactnesses = [d["cam_compactness"] for d in per_image_data]
    blur_levels = [d["blur_level"] for d in per_image_data]
    slice_positions = [d["slice_position"] for d in per_image_data]

    ts_bins, ts_bounds = bin_values_quantile(
        tumor_sizes, 3, ["small", "medium", "large"]
    )
    cc_bins, cc_bounds = bin_values_quantile(
        compactnesses, 3, ["diffuse", "moderate", "compact"]
    )
    bl_bins, bl_bounds = bin_values_quantile(
        blur_levels, 3, ["blurry", "moderate", "sharp"]
    )
    sp_bins, sp_bounds = bin_values_quantile(
        slice_positions, 3, ["peripheral", "mid", "central"]
    )

    for i, d in enumerate(per_image_data):
        d["tumor_size_bin"] = ts_bins[i]
        d["cam_compactness_bin"] = cc_bins[i]
        d["blur_level_bin"] = bl_bins[i]
        d["slice_position_bin"] = sp_bins[i]

    # ── Overall metrics ───────────────────────────────────────────────
    all_true = np.array([d["true_class"] for d in per_image_data])
    all_pred = np.array([d["pred_class"] for d in per_image_data])
    all_probs = np.array([d["probs"] for d in per_image_data])

    overall_acc = float((all_true == all_pred).mean())
    overall_ece = compute_ece(all_probs, all_true)

    # ── Aggregate by axis ─────────────────────────────────────────────
    by_tumor_size = aggregate_by_axis(per_image_data, "tumor_size_bin")
    by_cam_compactness = aggregate_by_axis(per_image_data, "cam_compactness_bin")
    by_blur_level = aggregate_by_axis(per_image_data, "blur_level_bin")
    by_slice_position = aggregate_by_axis(per_image_data, "slice_position_bin")

    # ── Build output ──────────────────────────────────────────────────
    output = {
        "summary": {
            "overall_accuracy": overall_acc,
            "overall_ece": overall_ece,
            "n_samples": len(per_image_data),
            "model_checkpoint": str(ckpt_path.relative_to(ROOT)),
            "model_temperature": float(model.temperature.item()),
            "cam_threshold": args.cam_threshold,
            "timestamp": datetime.now().isoformat(),
        },
        "bin_boundaries": {
            "tumor_size": ts_bounds,
            "cam_compactness": cc_bounds,
            "blur_level": bl_bounds,
            "slice_position": sp_bounds,
        },
        "by_tumor_size": by_tumor_size,
        "by_cam_compactness": by_cam_compactness,
        "by_blur_level": by_blur_level,
        "by_slice_position": by_slice_position,
        "per_image": [
            {k: v for k, v in d.items() if k != "probs"}
            for d in per_image_data
        ],
    }

    # ── Save ──────────────────────────────────────────────────────────
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w") as f:
        json.dump(output, f, indent=2, cls=NumpyEncoder)
    print(f"\n  Report saved: {OUTPUT_PATH}")

    # ── Print summary ─────────────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print("RESULTS")
    print(f"{'=' * 60}")
    print(f"  Overall accuracy : {overall_acc:.4f}")
    print(f"  Overall ECE      : {overall_ece:.4f}")

    for axis_label, axis_data, bounds in [
        ("Tumor Size", by_tumor_size, ts_bounds),
        ("CAM Compactness", by_cam_compactness, cc_bounds),
        ("Blur Level", by_blur_level, bl_bounds),
        ("Slice Position", by_slice_position, sp_bounds),
    ]:
        print(f"\n  {axis_label}:")
        for bin_name, metrics in axis_data.items():
            lo, hi = bounds[bin_name]
            print(
                f"    {bin_name:12s}: acc={metrics['accuracy']:.4f}  "
                f"ece={metrics['ece']:.4f}  n={metrics['n_samples']:4d}  "
                f"[{lo:.3f}, {hi:.3f}]"
            )

    print(f"\n{'=' * 60}")
    print("DONE")
    print(f"{'=' * 60}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
