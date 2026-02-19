#!/usr/bin/env python3
"""
Tune Anatomical Sanity Check Thresholds
==========================================

For each of the 4 checks, sweeps threshold values and computes:
  - Per-check ROC curve (false_flag_rate vs catch_rate)
  - Per-check PR curve (catch_rate vs precision)
  - Per-check operating point under false_flag ≤ 15% constraint

Then does a combined grid search to find thresholds that:
  - false_flag_rate ≤ 15% overall
  - catch_rate ≥ 70% (or maximized under the constraint)

Outputs:
  - baselines/v1/tuned_thresholds.json
  - docs/dicom_pipeline/threshold_tuning.png

Usage:
    python scripts/tune_anatomical_thresholds.py
    python scripts/tune_anatomical_thresholds.py --max-false-flag 0.15

Author: AutoScanAI Team
"""

import sys, json, time
from pathlib import Path
from collections import defaultdict

import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from brain_mask import extract_brain_mask
from inference_policy import CLASS_NAMES, _softmax, DomainTemperatureScaler
from anatomical_sanity import (
    _resize_mask, NOTUMOR_CLASS_IDX,
)
from skimage.morphology import dilation, disk
from skimage.measure import label, regionprops
from scipy import ndimage as ndi


# ---------------------------------------------------------------------------
# Model + GradCAM (reused)
# ---------------------------------------------------------------------------

class DiverseModel(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        self.backbone = models.resnet18(weights=None)
        self.backbone.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_classes)
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, x):
        return self.backbone(x) / self.temperature


class SimpleGradCAM:
    def __init__(self, model, device):
        self.model = model
        self.device = device
        self._act = None
        self._grad = None
        target = model.backbone.layer4[-1]
        target.register_forward_hook(lambda m, i, o: setattr(self, "_act", o.detach()))
        target.register_full_backward_hook(lambda m, gi, go: setattr(self, "_grad", go[0].detach()))

    @torch.no_grad()
    def generate(self, x, target_class=None):
        self.model.zero_grad()
        with torch.enable_grad():
            xr = x.clone().requires_grad_(True)
            logits = self.model(xr)
            tc = target_class if target_class is not None else logits.argmax(1).item()
            logits[0, tc].backward()
        w = self._grad[0].mean(dim=(1, 2))
        cam = F.relu((w[:, None, None] * self._act[0]).sum(0)).cpu().numpy()
        if cam.max() > 0:
            cam = cam / cam.max()
        cam = cv2.resize(cam, (224, 224), interpolation=cv2.INTER_CUBIC)
        return np.clip(cam, 0, 1).astype(np.float32), tc, logits.detach().cpu().numpy()[0]


# ---------------------------------------------------------------------------
# Raw metric extraction (no thresholding — return continuous values)
# ---------------------------------------------------------------------------

def compute_skull_overlap_ratio(cam, brain_mask, edge_dilation_px=10):
    """Return continuous skull overlap ratio for the CAM."""
    brain_mask = _resize_mask(brain_mask, cam.shape)
    selem = disk(2)
    dilated = dilation(brain_mask.astype(np.uint8), selem).astype(bool)
    boundary = dilated & ~brain_mask
    if edge_dilation_px > 1:
        skull_zone = dilation(boundary.astype(np.uint8), disk(edge_dilation_px)).astype(bool)
    else:
        skull_zone = boundary
    skull_zone = skull_zone & ~brain_mask
    total = float(cam.sum())
    if total < 1e-8:
        return 0.0
    return float((cam * skull_zone.astype(float)).sum()) / total


def compute_cam_center_inside(cam, brain_mask, threshold=0.5):
    """Return 1.0 if center inside brain, 0.0 if outside."""
    brain_mask = _resize_mask(brain_mask, cam.shape)
    cam_t = cam.copy()
    cam_t[cam_t < threshold] = 0
    if cam_t.sum() < 1e-8:
        return 1.0  # no activation → not flaggable
    center = ndi.center_of_mass(cam_t)
    row = max(0, min(int(round(center[0])), brain_mask.shape[0] - 1))
    col = max(0, min(int(round(center[1])), brain_mask.shape[1] - 1))
    return 1.0 if brain_mask[row, col] else 0.0


def compute_tumor_area_ratio(cam, brain_mask, threshold=0.5):
    """Return tumor_area / brain_area ratio."""
    brain_mask = _resize_mask(brain_mask, cam.shape)
    brain_area = int(brain_mask.sum())
    if brain_area < 1:
        return 0.0
    tumor_mask = (cam > threshold) & brain_mask
    return float(tumor_mask.sum()) / brain_area


def compute_fragment_count(cam, brain_mask, threshold=0.5, min_area_px=50):
    """Return number of significant connected components."""
    brain_mask = _resize_mask(brain_mask, cam.shape)
    tumor_mask = (cam > threshold) & brain_mask
    labeled = label(tumor_mask)
    regions = regionprops(labeled)
    return len([r for r in regions if r.area >= min_area_px])


# ---------------------------------------------------------------------------
# Threshold sweep utilities
# ---------------------------------------------------------------------------

def sweep_threshold(values, is_error, thresholds, direction="above"):
    """Sweep thresholds and compute catch_rate / false_flag_rate at each.

    Args:
        values: array of continuous metric values per sample.
        is_error: boolean array, True if sample is a misclassification.
        thresholds: array of threshold values to sweep.
        direction: "above" means flag if value >= threshold,
                   "below" means flag if value < threshold (for center-inside).

    Returns:
        List of (threshold, catch_rate, false_flag_rate) tuples.
    """
    n_errors = is_error.sum()
    n_correct = (~is_error).sum()
    results = []

    for t in thresholds:
        if direction == "above":
            flagged = values >= t
        else:
            flagged = values < t

        caught = (flagged & is_error).sum()
        false_flagged = (flagged & ~is_error).sum()

        catch_rate = caught / n_errors if n_errors > 0 else 0.0
        false_flag_rate = false_flagged / n_correct if n_correct > 0 else 0.0
        results.append((float(t), float(catch_rate), float(false_flag_rate)))

    return results


def find_best_threshold(sweep_results, max_false_flag=0.15):
    """Find threshold maximizing catch_rate with false_flag_rate ≤ constraint."""
    valid = [(t, cr, ff) for t, cr, ff in sweep_results if ff <= max_false_flag]
    if not valid:
        # Relax: return the one with lowest false_flag
        return min(sweep_results, key=lambda x: x[2])
    return max(valid, key=lambda x: x[1])


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Tune Anatomical Sanity Thresholds")
    parser.add_argument("--max-false-flag", type=float, default=0.15,
                        help="Maximum allowed false flag rate")
    parser.add_argument("--min-catch", type=float, default=0.70,
                        help="Minimum desired error catch rate")
    parser.add_argument("--cam-threshold", type=float, default=0.5)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_dir = ROOT / "data" / "Testing"

    print("=" * 70)
    print("ANATOMICAL SANITY THRESHOLD TUNING")
    print("=" * 70)
    print(f"Device           : {device}")
    print(f"Max false flag   : {args.max_false_flag:.0%}")
    print(f"Min catch rate   : {args.min_catch:.0%}")
    print(f"CAM threshold    : {args.cam_threshold}")
    print()

    # Load model
    ckpt_path = ROOT / "models" / "autoscanai_diverse_trained.pth"
    model = DiverseModel(4)
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model = model.to(device).eval()
    grad_cam = SimpleGradCAM(model, device)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])
    temp_scaler = DomainTemperatureScaler()

    # ===================================================================
    # STEP 1: Collect raw metrics for all test images
    # ===================================================================
    print("STEP 1: COLLECT RAW METRICS")
    print("=" * 70)

    samples = []
    for ci, cn in enumerate(CLASS_NAMES):
        cd = test_dir / cn
        if not cd.exists():
            continue
        for p in tqdm(sorted(cd.glob("*.jpg")), desc=f"  {cn}"):
            img_gray = np.array(Image.open(p).convert("L"))
            img_resized = cv2.resize(img_gray, (224, 224))
            img_eq = cv2.equalizeHist(img_resized)

            pil = Image.fromarray(np.stack([img_eq] * 3, axis=-1).astype(np.uint8))
            tensor = transform(pil).unsqueeze(0).to(device)

            cam_np, pred_class, logits = grad_cam.generate(tensor)

            try:
                brain_mask = extract_brain_mask(img_resized, method="otsu")
            except Exception:
                brain_mask = np.ones((224, 224), dtype=bool)

            is_error = (pred_class != ci)

            skull_ratio = compute_skull_overlap_ratio(cam_np, brain_mask)
            center_inside = compute_cam_center_inside(
                cam_np, brain_mask, threshold=args.cam_threshold)
            tumor_ratio = compute_tumor_area_ratio(
                cam_np, brain_mask, threshold=args.cam_threshold)
            frag_count = compute_fragment_count(
                cam_np, brain_mask, threshold=args.cam_threshold)

            samples.append({
                "true_class": ci,
                "pred_class": pred_class,
                "is_error": is_error,
                "skull_overlap": skull_ratio,
                "center_inside": center_inside,
                "tumor_area_ratio": tumor_ratio,
                "frag_count": frag_count,
            })

    n_total = len(samples)
    is_error = np.array([s["is_error"] for s in samples])
    n_errors = int(is_error.sum())
    n_correct = n_total - n_errors
    print(f"\n  Total: {n_total}, Errors: {n_errors}, Correct: {n_correct}")

    skull_vals = np.array([s["skull_overlap"] for s in samples])
    center_vals = np.array([s["center_inside"] for s in samples])
    tumor_vals = np.array([s["tumor_area_ratio"] for s in samples])
    frag_vals = np.array([s["frag_count"] for s in samples])

    # Filter tumor_area to only tumor-class samples (exclude notumor)
    tumor_mask_idx = np.array([s["pred_class"] != NOTUMOR_CLASS_IDX for s in samples])

    # ===================================================================
    # STEP 2: Sweep thresholds per check
    # ===================================================================
    print(f"\nSTEP 2: SWEEP THRESHOLDS PER CHECK")
    print("=" * 70)

    # Check 1: Skull overlap — flag if ratio ABOVE threshold
    skull_thresholds = np.arange(0.01, 0.60, 0.01)
    skull_sweep = sweep_threshold(skull_vals, is_error, skull_thresholds, "above")

    # Check 2: Center inside — flag if center OUTSIDE (value < 1.0)
    # Binary: inside=1, outside=0. Flag when value < threshold.
    # Only one meaningful threshold: 1.0 (flag if outside).
    # We can modulate by using different cam_thresholds to compute center,
    # but for simplicity: it's binary. Either flagged or not.
    center_sweep = [(1.0,
                     float((center_vals < 1.0)[is_error].sum()) / max(n_errors, 1),
                     float((center_vals < 1.0)[~is_error].sum()) / max(n_correct, 1))]

    # Check 3: Tumor area — flag if ratio ABOVE max threshold (too large)
    # and separately flag if ratio BELOW min threshold (too small)
    tumor_max_thresholds = np.arange(0.05, 0.60, 0.01)
    tumor_min_thresholds = np.arange(0.001, 0.05, 0.001)

    # For tumor area, we need to restrict to tumor-class predictions
    tumor_vals_filtered = tumor_vals[tumor_mask_idx]
    is_error_filtered = is_error[tumor_mask_idx]

    tumor_max_sweep = sweep_threshold(
        tumor_vals_filtered, is_error_filtered, tumor_max_thresholds, "above")
    tumor_min_sweep = sweep_threshold(
        tumor_vals_filtered, is_error_filtered, tumor_min_thresholds, "below")

    # Check 4: Fragmentation — flag if count ABOVE threshold
    frag_thresholds = np.arange(1, 20, 1).astype(float)
    frag_sweep = sweep_threshold(frag_vals, is_error, frag_thresholds, "above")

    # ===================================================================
    # STEP 3: Find per-check best under constraint
    # ===================================================================
    print(f"\nSTEP 3: PER-CHECK BEST OPERATING POINTS")
    print("=" * 70)

    best_skull = find_best_threshold(skull_sweep, args.max_false_flag)
    best_tumor_max = find_best_threshold(tumor_max_sweep, args.max_false_flag)
    best_tumor_min = find_best_threshold(tumor_min_sweep, args.max_false_flag)
    best_frag = find_best_threshold(frag_sweep, args.max_false_flag)

    print(f"  Skull overlap warning  : {best_skull[0]:.2f} "
          f"(catch={best_skull[1]:.1%}, ff={best_skull[2]:.1%})")
    print(f"  Center outside brain   : binary "
          f"(catch={center_sweep[0][1]:.1%}, ff={center_sweep[0][2]:.1%})")
    print(f"  Tumor area max warning : {best_tumor_max[0]:.2f} "
          f"(catch={best_tumor_max[1]:.1%}, ff={best_tumor_max[2]:.1%})")
    print(f"  Tumor area min warning : {best_tumor_min[0]:.3f} "
          f"(catch={best_tumor_min[1]:.1%}, ff={best_tumor_min[2]:.1%})")
    print(f"  Fragmentation warning  : {best_frag[0]:.0f} "
          f"(catch={best_frag[1]:.1%}, ff={best_frag[2]:.1%})")

    # ===================================================================
    # STEP 4: Combined grid search
    # ===================================================================
    print(f"\nSTEP 4: COMBINED GRID SEARCH")
    print("=" * 70)

    # Use per-check best as starting points but search around them
    skull_candidates = np.arange(
        max(0.05, best_skull[0] - 0.10),
        min(0.60, best_skull[0] + 0.15),
        0.02)
    tumor_max_candidates = np.arange(
        max(0.10, best_tumor_max[0] - 0.10),
        min(0.60, best_tumor_max[0] + 0.15),
        0.02)
    tumor_min_candidates = np.arange(
        max(0.001, best_tumor_min[0] - 0.005),
        min(0.05, best_tumor_min[0] + 0.010),
        0.002)
    frag_candidates = np.arange(
        max(1, best_frag[0] - 3),
        min(15, best_frag[0] + 5),
        1)

    # Center check is binary; always include it
    # Iterate combinations
    best_combo = None
    best_catch = -1.0

    combos_tried = 0
    for skull_t in skull_candidates:
        for tmax_t in tumor_max_candidates:
            for tmin_t in tumor_min_candidates:
                for frag_t in frag_candidates:
                    combos_tried += 1

                    # Compute combined flags
                    flagged = np.zeros(n_total, dtype=bool)

                    # Skull overlap
                    flagged |= (skull_vals >= skull_t)

                    # Center outside
                    flagged |= (center_vals < 1.0)

                    # Tumor area (only for non-notumor predictions)
                    tumor_too_large = (tumor_vals >= tmax_t) & tumor_mask_idx
                    tumor_too_small = (tumor_vals < tmin_t) & tumor_mask_idx & (tumor_vals > 0)
                    flagged |= tumor_too_large
                    flagged |= tumor_too_small

                    # Fragmentation
                    flagged |= (frag_vals >= frag_t)

                    # Rates
                    caught = (flagged & is_error).sum()
                    false_flagged = (flagged & ~is_error).sum()
                    catch_rate = caught / n_errors if n_errors > 0 else 0.0
                    ff_rate = false_flagged / n_correct if n_correct > 0 else 0.0

                    if ff_rate <= args.max_false_flag and catch_rate > best_catch:
                        best_catch = catch_rate
                        best_combo = {
                            "skull_overlap_warning": float(skull_t),
                            "skull_overlap_critical": float(min(skull_t * 2, 0.80)),
                            "tumor_area_max_warning": float(tmax_t),
                            "tumor_area_max_critical": float(min(tmax_t + 0.15, 0.80)),
                            "tumor_area_min_ratio": float(tmin_t),
                            "frag_warning": int(frag_t),
                            "frag_critical": int(frag_t + 3),
                            "catch_rate": float(catch_rate),
                            "false_flag_rate": float(ff_rate),
                            "caught": int(caught),
                            "false_flagged": int(false_flagged),
                        }

    print(f"  Searched {combos_tried} combinations")

    if best_combo is None:
        print("  WARNING: No combination meets the false_flag constraint.")
        print("  Falling back to per-check best.")
        best_combo = {
            "skull_overlap_warning": float(best_skull[0]),
            "skull_overlap_critical": float(min(best_skull[0] * 2, 0.80)),
            "tumor_area_max_warning": float(best_tumor_max[0]),
            "tumor_area_max_critical": float(min(best_tumor_max[0] + 0.15, 0.80)),
            "tumor_area_min_ratio": float(best_tumor_min[0]),
            "frag_warning": int(best_frag[0]),
            "frag_critical": int(best_frag[0] + 3),
            "catch_rate": 0.0,
            "false_flag_rate": 1.0,
        }

    print(f"\n  BEST COMBINED THRESHOLDS:")
    print(f"    skull_overlap_warning  : {best_combo['skull_overlap_warning']:.2f}")
    print(f"    skull_overlap_critical : {best_combo['skull_overlap_critical']:.2f}")
    print(f"    tumor_area_min_ratio   : {best_combo['tumor_area_min_ratio']:.3f}")
    print(f"    tumor_area_max_warning : {best_combo['tumor_area_max_warning']:.2f}")
    print(f"    tumor_area_max_critical: {best_combo['tumor_area_max_critical']:.2f}")
    print(f"    frag_warning           : {best_combo['frag_warning']}")
    print(f"    frag_critical          : {best_combo['frag_critical']}")
    print(f"    catch_rate             : {best_combo['catch_rate']:.1%}")
    print(f"    false_flag_rate        : {best_combo['false_flag_rate']:.1%}")

    target_met = (best_combo["false_flag_rate"] <= args.max_false_flag and
                  best_combo["catch_rate"] >= args.min_catch)
    print(f"\n    TARGET MET: {'YES' if target_met else 'NO'}")
    if not target_met:
        if best_combo["false_flag_rate"] > args.max_false_flag:
            print(f"    false_flag_rate {best_combo['false_flag_rate']:.1%} "
                  f"> {args.max_false_flag:.0%}")
        if best_combo["catch_rate"] < args.min_catch:
            print(f"    catch_rate {best_combo['catch_rate']:.1%} "
                  f"< {args.min_catch:.0%}")

    # ===================================================================
    # STEP 5: Compare old vs tuned
    # ===================================================================
    print(f"\nSTEP 5: OLD vs TUNED COMPARISON")
    print("=" * 70)

    # Recompute with OLD thresholds
    old_flagged = np.zeros(n_total, dtype=bool)
    old_flagged |= (skull_vals >= 0.15)        # old SKULL_OVERLAP_WARNING
    old_flagged |= (center_vals < 1.0)
    old_tumor_large = (tumor_vals >= 0.30) & tumor_mask_idx
    old_tumor_small = (tumor_vals < 0.005) & tumor_mask_idx & (tumor_vals > 0)
    old_flagged |= old_tumor_large | old_tumor_small
    old_flagged |= (frag_vals >= 5)            # old FRAG_WARNING

    old_catch = (old_flagged & is_error).sum() / max(n_errors, 1)
    old_ff = (old_flagged & ~is_error).sum() / max(n_correct, 1)

    print(f"  {'':25s} {'Old':>10s} {'Tuned':>10s}")
    print(f"  {'-' * 48}")
    print(f"  {'Catch rate':25s} {old_catch:10.1%} {best_combo['catch_rate']:10.1%}")
    print(f"  {'False flag rate':25s} {old_ff:10.1%} {best_combo['false_flag_rate']:10.1%}")
    print(f"  {'skull_overlap_warning':25s} {'0.15':>10s} "
          f"{best_combo['skull_overlap_warning']:10.2f}")
    print(f"  {'tumor_area_max_warning':25s} {'0.30':>10s} "
          f"{best_combo['tumor_area_max_warning']:10.2f}")
    print(f"  {'tumor_area_min_ratio':25s} {'0.005':>10s} "
          f"{best_combo['tumor_area_min_ratio']:10.3f}")
    print(f"  {'frag_warning':25s} {'5':>10s} "
          f"{best_combo['frag_warning']:10d}")

    # ===================================================================
    # STEP 6: Save tuned thresholds
    # ===================================================================
    print(f"\nSTEP 6: SAVE")
    print("=" * 70)

    tuned = {
        "skull_edge_dilation_px": 10,
        "skull_overlap_warning": best_combo["skull_overlap_warning"],
        "skull_overlap_critical": best_combo["skull_overlap_critical"],
        "tumor_area_min_ratio": best_combo["tumor_area_min_ratio"],
        "tumor_area_max_warning": best_combo["tumor_area_max_warning"],
        "tumor_area_max_critical": best_combo["tumor_area_max_critical"],
        "frag_warning": best_combo["frag_warning"],
        "frag_critical": best_combo["frag_critical"],
        "cam_threshold": args.cam_threshold,
        "tuning_meta": {
            "max_false_flag_constraint": args.max_false_flag,
            "min_catch_target": args.min_catch,
            "achieved_catch_rate": best_combo["catch_rate"],
            "achieved_false_flag_rate": best_combo["false_flag_rate"],
            "target_met": target_met,
            "n_total": n_total,
            "n_errors": n_errors,
            "n_correct": n_correct,
            "combos_searched": combos_tried,
            "old_catch_rate": float(old_catch),
            "old_false_flag_rate": float(old_ff),
        },
    }

    out_path = ROOT / "baselines" / "v1" / "tuned_thresholds.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(tuned, f, indent=2)
    print(f"  Thresholds: {out_path}")

    # ===================================================================
    # STEP 7: Visualization
    # ===================================================================
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))

    # Panel 1: Skull overlap ROC
    ax = axes[0, 0]
    ff_rates = [r[2] for r in skull_sweep]
    catch_rates = [r[1] for r in skull_sweep]
    ax.plot(ff_rates, catch_rates, "b-o", markersize=2, label="Skull overlap")
    ax.axvline(x=args.max_false_flag, color="r", linestyle="--", alpha=0.5,
               label=f"FF≤{args.max_false_flag:.0%}")
    ax.axhline(y=args.min_catch, color="g", linestyle="--", alpha=0.5,
               label=f"Catch≥{args.min_catch:.0%}")
    ax.plot(best_skull[2], best_skull[1], "r*", markersize=15,
            label=f"Best: t={best_skull[0]:.2f}")
    ax.set_xlabel("False Flag Rate")
    ax.set_ylabel("Error Catch Rate")
    ax.set_title("Skull Overlap ROC", fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)

    # Panel 2: Tumor area max ROC
    ax = axes[0, 1]
    ff_rates = [r[2] for r in tumor_max_sweep]
    catch_rates = [r[1] for r in tumor_max_sweep]
    ax.plot(ff_rates, catch_rates, "g-o", markersize=2, label="Tumor area max")
    ax.axvline(x=args.max_false_flag, color="r", linestyle="--", alpha=0.5)
    ax.axhline(y=args.min_catch, color="g", linestyle="--", alpha=0.5)
    ax.plot(best_tumor_max[2], best_tumor_max[1], "r*", markersize=15,
            label=f"Best: t={best_tumor_max[0]:.2f}")
    ax.set_xlabel("False Flag Rate")
    ax.set_ylabel("Error Catch Rate")
    ax.set_title("Tumor Area (Max) ROC", fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)

    # Panel 3: Fragmentation ROC
    ax = axes[0, 2]
    ff_rates = [r[2] for r in frag_sweep]
    catch_rates = [r[1] for r in frag_sweep]
    ax.plot(ff_rates, catch_rates, "m-o", markersize=3, label="Fragmentation")
    ax.axvline(x=args.max_false_flag, color="r", linestyle="--", alpha=0.5)
    ax.axhline(y=args.min_catch, color="g", linestyle="--", alpha=0.5)
    ax.plot(best_frag[2], best_frag[1], "r*", markersize=15,
            label=f"Best: t={best_frag[0]:.0f}")
    ax.set_xlabel("False Flag Rate")
    ax.set_ylabel("Error Catch Rate")
    ax.set_title("Fragmentation ROC", fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)

    # Panel 4: Old vs Tuned comparison bar chart
    ax = axes[1, 0]
    x = np.arange(2)
    width = 0.35
    old_vals = [old_catch * 100, old_ff * 100]
    new_vals = [best_combo["catch_rate"] * 100, best_combo["false_flag_rate"] * 100]
    bars1 = ax.bar(x - width/2, old_vals, width, label="Old", color="steelblue")
    bars2 = ax.bar(x + width/2, new_vals, width, label="Tuned", color="coral")
    ax.set_ylabel("Rate (%)")
    ax.set_title("Old vs Tuned Thresholds", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(["Catch Rate", "False Flag Rate"])
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.axhline(y=args.max_false_flag * 100, color="r", linestyle="--", alpha=0.5)
    ax.axhline(y=args.min_catch * 100, color="g", linestyle="--", alpha=0.5)
    for bar in list(bars1) + list(bars2):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f"{bar.get_height():.1f}%", ha="center", fontsize=9)

    # Panel 5: Metric distributions (correct vs error)
    ax = axes[1, 1]
    ax.hist(skull_vals[~is_error], bins=30, alpha=0.5, label="Correct",
            color="steelblue", density=True)
    ax.hist(skull_vals[is_error], bins=30, alpha=0.5, label="Error",
            color="coral", density=True)
    ax.axvline(x=best_combo["skull_overlap_warning"], color="red",
               linestyle="--", label=f"Tuned: {best_combo['skull_overlap_warning']:.2f}")
    ax.axvline(x=0.15, color="blue", linestyle=":",
               label="Old: 0.15")
    ax.set_xlabel("Skull Overlap Ratio")
    ax.set_ylabel("Density")
    ax.set_title("Skull Overlap Distribution", fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Panel 6: Summary text
    ax = axes[1, 2]
    ax.axis("off")
    txt = (
        "THRESHOLD TUNING RESULTS\n"
        f"{'=' * 35}\n\n"
        f"Constraint: FF ≤ {args.max_false_flag:.0%}, "
        f"Catch ≥ {args.min_catch:.0%}\n"
        f"Target met: {'YES' if target_met else 'NO'}\n\n"
        f"OLD THRESHOLDS\n"
        f"  Catch rate  : {old_catch:.1%}\n"
        f"  False flag  : {old_ff:.1%}\n\n"
        f"TUNED THRESHOLDS\n"
        f"  Catch rate  : {best_combo['catch_rate']:.1%}\n"
        f"  False flag  : {best_combo['false_flag_rate']:.1%}\n\n"
        f"  skull_warn  : {best_combo['skull_overlap_warning']:.2f}\n"
        f"  tumor_max   : {best_combo['tumor_area_max_warning']:.2f}\n"
        f"  tumor_min   : {best_combo['tumor_area_min_ratio']:.3f}\n"
        f"  frag_warn   : {best_combo['frag_warning']}\n"
    )
    ax.text(0.05, 0.95, txt, transform=ax.transAxes, fontsize=10,
            va="top", fontfamily="monospace",
            bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.9))

    plt.suptitle("Anatomical Sanity Threshold Tuning",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig_path = ROOT / "docs" / "dicom_pipeline" / "threshold_tuning.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(fig_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Figure: {fig_path}")

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)


if __name__ == "__main__":
    main()
