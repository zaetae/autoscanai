#!/usr/bin/env python3
"""
Evaluate Brain Consistency Auxiliary Loss
==========================================

Compares baseline (4-class) vs brain-consistency-trained model on:
  1. Classification accuracy (4-class test set)
  2. Skull-only behavior (invalid skull images)
  3. CAM center-outside-brain rate

Usage:
    python scripts/eval_brain_consistency.py

Author: AutoScanAI Team
"""

import sys
import json
import warnings
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from brain_mask import extract_brain_mask
from anatomical_sanity import check_cam_center_in_brain

CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]
CHECKPOINT_BASELINE = ROOT / "models" / "autoscanai_diverse_trained.pth"
CHECKPOINT_BC = ROOT / "models" / "autoscanai_brain_consistency_base.pth"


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
    """Minimal GradCAM for evaluation."""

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
    def generate(self, x):
        self.model.zero_grad()
        with torch.enable_grad():
            x_req = x.clone().requires_grad_(True)
            logits = self.model(x_req)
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


def preprocess_tensor(img_eq):
    """Convert equalized image to model input tensor."""
    t = torch.from_numpy(img_eq).float().unsqueeze(0).unsqueeze(0) / 255.0
    t = (t - 0.5) / 0.5
    return t


def evaluate_model(model_name, model, device, test_dir, skull_dir):
    """Evaluate a single model on all metrics."""
    grad_cam = SimpleGradCAM(model, device)
    results = {
        "model": model_name,
        "accuracy": 0.0,
        "per_class": {},
        "cam_outside_brain_rate": 0.0,
        "skull_behavior": {},
    }

    # ── 1. Classification accuracy + CAM center-outside-brain rate ──
    correct = 0
    total = 0
    cam_outside = 0
    per_class_correct = defaultdict(int)
    per_class_total = defaultdict(int)

    for ci, cn in enumerate(CLASS_NAMES):
        cd = test_dir / cn
        if not cd.exists():
            continue
        for p in tqdm(sorted(cd.glob("*.jpg")), desc=f"  [{model_name}] {cn}"):
            img = np.array(Image.open(p).convert("L"))
            img = cv2.resize(img, (224, 224))
            img_eq = cv2.equalizeHist(img)

            tensor = preprocess_tensor(img_eq).to(device)
            cam, pred, logits = grad_cam.generate(tensor)

            per_class_total[cn] += 1
            total += 1
            if pred == ci:
                correct += 1
                per_class_correct[cn] += 1

            # Brain mask + CAM center check
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    brain_mask = extract_brain_mask(img, method="otsu")
            except Exception:
                brain_mask = np.ones((224, 224), dtype=bool)

            check = check_cam_center_in_brain(cam, brain_mask, threshold=0.5)
            if not check.passed:
                cam_outside += 1

    results["accuracy"] = correct / total if total > 0 else 0.0
    results["cam_outside_brain_rate"] = cam_outside / total if total > 0 else 0.0
    results["cam_outside_brain_count"] = cam_outside
    results["total_images"] = total

    for cn in CLASS_NAMES:
        n = per_class_total[cn]
        c = per_class_correct[cn]
        results["per_class"][cn] = c / n if n > 0 else 0.0

    # ── 2. Skull-only behavior ──
    if skull_dir and skull_dir.exists():
        skull_paths = sorted(skull_dir.glob("skull_*.jpg"))
        skull_total = len(skull_paths)
        skull_max_conf = []
        skull_entropy = []

        for p in tqdm(skull_paths, desc=f"  [{model_name}] skull"):
            img = np.array(Image.open(p).convert("L"))
            img = cv2.resize(img, (224, 224))
            img_eq = cv2.equalizeHist(img)

            tensor = preprocess_tensor(img_eq).to(device)
            with torch.no_grad():
                logits = model(tensor).cpu().numpy()[0]

            probs = np.exp(logits - logits.max())
            probs = probs / probs.sum()
            skull_max_conf.append(float(probs.max()))
            ent = -float(np.sum(probs * np.log(probs + 1e-10)))
            skull_entropy.append(ent)

        results["skull_behavior"] = {
            "count": skull_total,
            "mean_max_conf": float(np.mean(skull_max_conf)) if skull_max_conf else 0.0,
            "median_max_conf": float(np.median(skull_max_conf)) if skull_max_conf else 0.0,
            "mean_entropy": float(np.mean(skull_entropy)) if skull_entropy else 0.0,
        }

    return results


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_dir = ROOT / "data" / "Testing"
    skull_dir = test_dir / "invalid"

    print("=" * 60)
    print("BRAIN CONSISTENCY EVALUATION")
    print("=" * 60)
    print(f"Device: {device}")

    # ── Load baseline ──
    print(f"\nLoading baseline: {CHECKPOINT_BASELINE.name}")
    baseline = DiverseModel(4)
    ckpt = torch.load(str(CHECKPOINT_BASELINE), map_location="cpu", weights_only=False)
    baseline.load_state_dict(ckpt["model_state_dict"], strict=True)
    baseline = baseline.to(device).eval()

    # ── Load brain consistency ──
    bc_model = None
    if CHECKPOINT_BC.exists():
        print(f"Loading brain consistency: {CHECKPOINT_BC.name}")
        bc_model = DiverseModel(4)
        ckpt_bc = torch.load(str(CHECKPOINT_BC), map_location="cpu", weights_only=False)
        bc_model.load_state_dict(ckpt_bc["model_state_dict"], strict=True)
        bc_model = bc_model.to(device).eval()
    else:
        print(f"  WARNING: {CHECKPOINT_BC} not found, skipping comparison")

    # ── Evaluate ──
    print(f"\n{'=' * 60}")
    print("BASELINE EVALUATION")
    print(f"{'=' * 60}")
    baseline_results = evaluate_model("baseline", baseline, device, test_dir, skull_dir)

    bc_results = None
    if bc_model is not None:
        print(f"\n{'=' * 60}")
        print("BRAIN CONSISTENCY EVALUATION")
        print(f"{'=' * 60}")
        bc_results = evaluate_model("brain_consistency", bc_model, device, test_dir, skull_dir)

    # ── Print comparison ──
    print(f"\n{'=' * 60}")
    print("COMPARISON")
    print(f"{'=' * 60}")

    print(f"\n  {'Metric':35s} {'Baseline':>12s}", end="")
    if bc_results:
        print(f" {'Brain Consist':>14s} {'Delta':>10s}")
    else:
        print()

    print(f"  {'-' * 73}")

    def row(label, base_val, bc_val=None, fmt=".4f", lower_better=False):
        base_str = f"{base_val:{fmt}}"
        print(f"  {label:35s} {base_str:>12s}", end="")
        if bc_val is not None:
            bc_str = f"{bc_val:{fmt}}"
            delta = bc_val - base_val
            arrow = "↓" if (delta < 0) == (not lower_better) else "↑"
            if lower_better:
                arrow = "↓" if delta < 0 else "↑"
            print(f" {bc_str:>14s} {delta:>+10{fmt}} {arrow}")
        else:
            print()

    row("Overall accuracy",
        baseline_results["accuracy"],
        bc_results["accuracy"] if bc_results else None)

    for cn in CLASS_NAMES:
        row(f"  {cn}",
            baseline_results["per_class"][cn],
            bc_results["per_class"][cn] if bc_results else None)

    row("CAM center-outside-brain rate",
        baseline_results["cam_outside_brain_rate"],
        bc_results["cam_outside_brain_rate"] if bc_results else None,
        lower_better=True)

    if baseline_results.get("skull_behavior"):
        row("Skull: mean max confidence",
            baseline_results["skull_behavior"]["mean_max_conf"],
            bc_results["skull_behavior"]["mean_max_conf"] if bc_results and bc_results.get("skull_behavior") else None,
            lower_better=True)
        row("Skull: mean entropy",
            baseline_results["skull_behavior"]["mean_entropy"],
            bc_results["skull_behavior"]["mean_entropy"] if bc_results and bc_results.get("skull_behavior") else None)

    # ── Save report ──
    report = {
        "baseline": baseline_results,
    }
    if bc_results:
        report["brain_consistency"] = bc_results

    report_path = ROOT / "baselines" / "v1" / "brain_consistency_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n  Report: {report_path}")

    print(f"\n{'=' * 60}")
    print("DONE")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
