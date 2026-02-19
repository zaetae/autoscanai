#!/usr/bin/env python3
"""
Evaluate Anatomical Sanity Checks on Test Set
===============================================

Runs all 4 anatomical sanity checks on the full test set and reports:
  - Per-check flag rates
  - Error catch rate  = (incorrect AND flagged) / total_incorrect
  - False flag rate   = (correct AND flagged) / total_correct
  - Per-class breakdown

Usage:
    python scripts/eval_anatomical_sanity.py
    python scripts/eval_anatomical_sanity.py --model models/autoscanai_hard_negative_finetuned.pth

Author: AutoScanAI Team
"""

import sys, json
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
sys.path.insert(0, str(ROOT / "scripts"))

from brain_mask import extract_brain_mask
from anatomical_sanity import run_anatomical_sanity_checks
from inference_policy import CLASS_NAMES, _softmax, DomainTemperatureScaler


# ---------------------------------------------------------------------------
# Model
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


# ---------------------------------------------------------------------------
# GradCAM helper (lightweight, no external deps)
# ---------------------------------------------------------------------------

class SimpleGradCAM:
    """Minimal GradCAM for evaluation (forward + backward on layer4)."""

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
        """Generate CAM. x is (1, C, H, W) tensor already on device."""
        self.model.zero_grad()
        with torch.enable_grad():
            x_req = x.clone().requires_grad_(True)
            logits = self.model(x_req)
            if target_class is None:
                target_class = logits.argmax(1).item()
            logits[0, target_class].backward()

        act = self._activation[0]   # (C, h, w)
        grad = self._gradient[0]    # (C, h, w)
        weights = grad.mean(dim=(1, 2))  # GAP
        cam = F.relu((weights[:, None, None] * act).sum(0))
        cam = cam.cpu().numpy()
        if cam.max() > 0:
            cam = cam / cam.max()
        # Upsample to 224x224
        cam = cv2.resize(cam, (224, 224), interpolation=cv2.INTER_CUBIC)
        cam = np.clip(cam, 0, 1).astype(np.float32)
        return cam, target_class, logits.detach().cpu().numpy()[0]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="Evaluate Anatomical Sanity Checks")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--cam-threshold", type=float, default=0.5)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_dir = ROOT / "data" / "Testing"

    print("=" * 70)
    print("ANATOMICAL SANITY CHECK EVALUATION")
    print("=" * 70)
    print(f"Device        : {device}")
    print(f"CAM threshold : {args.cam_threshold}")
    print()

    # Load model
    if args.model:
        ckpt_path = Path(args.model)
    else:
        ckpt_path = ROOT / "models" / "autoscanai_diverse_trained.pth"

    model = DiverseModel(4)
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model = model.to(device).eval()
    print(f"Model: {ckpt_path.name}")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])
    temp_scaler = DomainTemperatureScaler()
    grad_cam = SimpleGradCAM(model, device)

    # ---------------------------------------------------------------------------
    # Iterate test set
    # ---------------------------------------------------------------------------
    records = []
    check_names = ["skull_edge_overlap", "cam_center_outside_brain",
                    "tumor_area_range", "cam_fragmentation"]

    print("\nEvaluating...")
    for ci, cn in enumerate(CLASS_NAMES):
        cd = test_dir / cn
        if not cd.exists():
            continue
        for p in tqdm(sorted(cd.glob("*.jpg")), desc=f"  {cn}"):
            # Load and preprocess
            img_gray = np.array(Image.open(p).convert("L"))
            img_resized = cv2.resize(img_gray, (224, 224))
            img_eq = cv2.equalizeHist(img_resized)

            # Inference
            pil = Image.fromarray(np.stack([img_eq] * 3, axis=-1).astype(np.uint8))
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

            # Anatomical sanity checks
            sanity = run_anatomical_sanity_checks(
                cam_np, brain_mask,
                cam_threshold=args.cam_threshold,
                predicted_class=pred_class,
            )

            # Record
            is_correct = (pred_class == ci)
            flagged_checks = {c.name: (not c.passed) for c in sanity.checks}
            any_flagged = not sanity.all_passed

            records.append({
                "true_class": ci,
                "pred_class": pred_class,
                "confidence": confidence,
                "is_correct": is_correct,
                "any_flagged": any_flagged,
                "flagged_checks": flagged_checks,
                "worst_severity": sanity.worst_severity,
            })

    # ---------------------------------------------------------------------------
    # Aggregate
    # ---------------------------------------------------------------------------
    total = len(records)
    total_correct = sum(r["is_correct"] for r in records)
    total_incorrect = total - total_correct

    print(f"\n  Total images   : {total}")
    print(f"  Correct        : {total_correct}")
    print(f"  Incorrect      : {total_incorrect}")

    # Per-check stats
    per_check = {}
    for cname in check_names:
        flagged = sum(1 for r in records
                      if r["flagged_checks"].get(cname, False))
        flagged_correct = sum(1 for r in records
                              if r["flagged_checks"].get(cname, False)
                              and r["is_correct"])
        flagged_incorrect = flagged - flagged_correct

        per_check[cname] = {
            "flagged": flagged,
            "flagged_correct": flagged_correct,
            "flagged_incorrect": flagged_incorrect,
            "error_catch_rate": (flagged_incorrect / total_incorrect
                                 if total_incorrect > 0 else 0.0),
            "false_flag_rate": (flagged_correct / total_correct
                                if total_correct > 0 else 0.0),
        }

    # Combined (any flag)
    any_flagged_total = sum(1 for r in records if r["any_flagged"])
    any_flagged_incorrect = sum(1 for r in records
                                if r["any_flagged"] and not r["is_correct"])
    any_flagged_correct = any_flagged_total - any_flagged_incorrect
    combined = {
        "any_flagged": any_flagged_total,
        "any_flagged_incorrect": any_flagged_incorrect,
        "any_flagged_correct": any_flagged_correct,
        "error_catch_rate": (any_flagged_incorrect / total_incorrect
                             if total_incorrect > 0 else 0.0),
        "false_flag_rate": (any_flagged_correct / total_correct
                            if total_correct > 0 else 0.0),
    }

    # Per-class stats
    per_class = {}
    for ci, cn in enumerate(CLASS_NAMES):
        class_records = [r for r in records if r["true_class"] == ci]
        n = len(class_records)
        n_correct = sum(r["is_correct"] for r in class_records)
        n_incorrect = n - n_correct
        n_flagged = sum(r["any_flagged"] for r in class_records)
        n_flagged_incorrect = sum(1 for r in class_records
                                  if r["any_flagged"] and not r["is_correct"])
        per_class[cn] = {
            "total": n,
            "correct": n_correct,
            "incorrect": n_incorrect,
            "flagged": n_flagged,
            "flagged_incorrect": n_flagged_incorrect,
            "error_catch_rate": (n_flagged_incorrect / n_incorrect
                                 if n_incorrect > 0 else 0.0),
        }

    # ---------------------------------------------------------------------------
    # Print results
    # ---------------------------------------------------------------------------
    print(f"\n{'PER-CHECK RESULTS':=^70}")
    print(f"  {'Check':30s} {'Flagged':>8s} {'Err Caught':>11s} "
          f"{'Catch Rate':>11s} {'False Flag':>11s}")
    print(f"  {'-' * 65}")
    for cname in check_names:
        c = per_check[cname]
        print(f"  {cname:30s} {c['flagged']:8d} "
              f"{c['flagged_incorrect']:11d} "
              f"{c['error_catch_rate']:11.1%} "
              f"{c['false_flag_rate']:11.1%}")

    print(f"\n{'COMBINED':=^70}")
    print(f"  Any flag: {any_flagged_total} images flagged")
    print(f"  Errors caught: {any_flagged_incorrect} / {total_incorrect} "
          f"({combined['error_catch_rate']:.1%})")
    print(f"  False flags  : {any_flagged_correct} / {total_correct} "
          f"({combined['false_flag_rate']:.1%})")

    print(f"\n{'PER-CLASS':=^70}")
    print(f"  {'Class':15s} {'Total':>6s} {'Errors':>7s} {'Flagged':>8s} "
          f"{'Caught':>7s} {'Rate':>7s}")
    print(f"  {'-' * 55}")
    for cn in CLASS_NAMES:
        c = per_class[cn]
        print(f"  {cn:15s} {c['total']:6d} {c['incorrect']:7d} "
              f"{c['flagged']:8d} {c['flagged_incorrect']:7d} "
              f"{c['error_catch_rate']:7.1%}")

    # ---------------------------------------------------------------------------
    # Save
    # ---------------------------------------------------------------------------
    report = {
        "total_images": total,
        "total_correct": total_correct,
        "total_incorrect": total_incorrect,
        "per_check": per_check,
        "combined": combined,
        "per_class": per_class,
    }

    metrics_path = ROOT / "baselines" / "v1" / "anatomical_sanity_report.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n  Metrics: {metrics_path}")

    # ---------------------------------------------------------------------------
    # Figure
    # ---------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # Panel 1: Per-check error catch rate
    ax = axes[0]
    names = [n.replace("_", "\n") for n in check_names]
    rates = [per_check[n]["error_catch_rate"] * 100 for n in check_names]
    colors = ["#e74c3c", "#e67e22", "#3498db", "#9b59b6"]
    bars = ax.bar(names, rates, color=colors)
    ax.set_ylabel("Error Catch Rate (%)")
    ax.set_title("Per-Check Error Catch Rate", fontweight="bold")
    ax.set_ylim(0, max(rates + [10]) * 1.2)
    ax.grid(True, alpha=0.3)
    for bar, v in zip(bars, rates):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{v:.1f}%", ha="center", fontsize=9, fontweight="bold")

    # Panel 2: Combined metrics
    ax = axes[1]
    labels = ["Error\nCatch Rate", "False\nFlag Rate"]
    values = [combined["error_catch_rate"] * 100,
              combined["false_flag_rate"] * 100]
    bar_colors = ["#27ae60", "#e74c3c"]
    bars = ax.bar(labels, values, color=bar_colors, width=0.5)
    ax.set_ylabel("Rate (%)")
    ax.set_title("Combined Anatomical Checks", fontweight="bold")
    ax.set_ylim(0, max(values + [10]) * 1.3)
    ax.grid(True, alpha=0.3)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{v:.1f}%", ha="center", fontsize=10, fontweight="bold")

    # Panel 3: Summary text
    ax = axes[2]
    ax.axis("off")
    txt = (
        f"ANATOMICAL SANITY CHECKS\n"
        f"{'=' * 35}\n\n"
        f"Total images  : {total}\n"
        f"Correct       : {total_correct} ({total_correct/total:.1%})\n"
        f"Incorrect     : {total_incorrect} ({total_incorrect/total:.1%})\n\n"
        f"Images flagged: {any_flagged_total} ({any_flagged_total/total:.1%})\n"
        f"Errors caught : {any_flagged_incorrect}/{total_incorrect} "
        f"({combined['error_catch_rate']:.1%})\n"
        f"False flags   : {any_flagged_correct}/{total_correct} "
        f"({combined['false_flag_rate']:.1%})\n\n"
    )
    for cn in CLASS_NAMES:
        c = per_class[cn]
        txt += (f"{cn:12s}: {c['flagged_incorrect']}/{c['incorrect']} "
                f"errors caught ({c['error_catch_rate']:.0%})\n")

    ax.text(0.05, 0.95, txt, transform=ax.transAxes, fontsize=10,
            va="top", fontfamily="monospace",
            bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.9))

    plt.suptitle("Anatomical Sanity Check Evaluation", fontsize=14,
                 fontweight="bold")
    plt.tight_layout()
    fig_path = ROOT / "docs" / "dicom_pipeline" / "anatomical_sanity_results.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(fig_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Figure : {fig_path}")

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)


if __name__ == "__main__":
    main()
