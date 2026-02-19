#!/usr/bin/env python3
"""
Evaluate Preprocessing Selector
================================

Compares classification with vs without the preprocessing selector on:
  1. Accuracy — overall and per-class
  2. Abstain rate — how often the prediction changes with preprocessing
  3. Unflagged error rate — errors not caught by anatomical checks

Reports per-pipeline selection frequency and overall metrics.

Usage:
    python scripts/eval_preprocess_selector.py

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
from torchvision import models
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from brain_mask import extract_brain_mask
from anatomical_sanity import run_anatomical_sanity_checks
from preprocess_selector import PreprocessSelector, PIPELINES

CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]
CHECKPOINT = ROOT / "models" / "autoscanai_diverse_trained.pth"


class DiverseModel(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        self.backbone = models.resnet18(weights=None)
        self.backbone.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_classes)
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, x):
        return self.backbone(x) / self.temperature


def predict(model, img_np, device):
    """Predict from a 224x224 uint8 grayscale image."""
    t = torch.from_numpy(img_np).float().unsqueeze(0).unsqueeze(0) / 255.0
    t = (t - 0.5) / 0.5
    t = t.to(device)
    with torch.no_grad():
        logits = model(t).cpu().numpy()[0]
    probs = np.exp(logits - logits.max())
    probs = probs / probs.sum()
    pred = int(probs.argmax())
    conf = float(probs.max())
    return pred, conf, probs


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_dir = ROOT / "data" / "Testing"

    print("=" * 60)
    print("PREPROCESSING SELECTOR EVALUATION")
    print("=" * 60)
    print(f"Device    : {device}")
    print(f"Checkpoint: {CHECKPOINT.name}")

    # Load model
    model = DiverseModel(4)
    ckpt = torch.load(str(CHECKPOINT), map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model = model.to(device).eval()

    selector = PreprocessSelector()

    # ── Evaluate ──
    results_baseline = []  # without selector (raw histeq, as done in training)
    results_selected = []  # with selector

    selection_counts = defaultdict(int)

    for ci, cn in enumerate(CLASS_NAMES):
        cd = test_dir / cn
        if not cd.exists():
            continue
        for p in tqdm(sorted(cd.glob("*.jpg")), desc=f"  {cn}"):
            img = np.array(Image.open(p).convert("L"))
            img = cv2.resize(img, (224, 224))

            # Baseline: histogram equalization (standard training pipeline)
            img_histeq = cv2.equalizeHist(img)
            pred_base, conf_base, probs_base = predict(model, img_histeq, device)

            # Selected: best preprocessing
            pp_result = selector.select(img)
            img_selected = pp_result.selected_image
            method = pp_result.selected_method
            pred_sel, conf_sel, probs_sel = predict(model, img_selected, device)

            selection_counts[method] += 1

            # Anatomical check on baseline
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    brain_mask = extract_brain_mask(img, method="otsu")
            except Exception:
                brain_mask = np.ones((224, 224), dtype=bool)

            # Simple CAM proxy (Sobel saliency) for anatomical check
            sx = cv2.Sobel(img_histeq.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
            sy = cv2.Sobel(img_histeq.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
            cam_proxy = np.sqrt(sx ** 2 + sy ** 2)
            if cam_proxy.max() > 0:
                cam_proxy = cam_proxy / cam_proxy.max()

            sanity = run_anatomical_sanity_checks(
                cam_proxy.astype(np.float32), brain_mask,
                cam_threshold=0.5, predicted_class=pred_base)
            any_flagged = not sanity.all_passed

            is_correct_base = (pred_base == ci)
            is_correct_sel = (pred_sel == ci)

            results_baseline.append({
                "true_class": ci,
                "pred": pred_base,
                "conf": conf_base,
                "correct": is_correct_base,
                "flagged": any_flagged,
            })
            results_selected.append({
                "true_class": ci,
                "pred": pred_sel,
                "conf": conf_sel,
                "correct": is_correct_sel,
                "method": method,
                "flagged": any_flagged,
            })

    total = len(results_baseline)

    # ── Metrics ──
    # Accuracy
    acc_base = sum(r["correct"] for r in results_baseline) / total
    acc_sel = sum(r["correct"] for r in results_selected) / total

    # Per-class
    per_class_base = {}
    per_class_sel = {}
    for ci, cn in enumerate(CLASS_NAMES):
        base_cls = [r for r in results_baseline if r["true_class"] == ci]
        sel_cls = [r for r in results_selected if r["true_class"] == ci]
        per_class_base[cn] = sum(r["correct"] for r in base_cls) / len(base_cls) if base_cls else 0.0
        per_class_sel[cn] = sum(r["correct"] for r in sel_cls) / len(sel_cls) if sel_cls else 0.0

    # Abstain rate: fraction of images where prediction changed
    changed = sum(1 for rb, rs in zip(results_baseline, results_selected)
                  if rb["pred"] != rs["pred"])
    abstain_rate = changed / total

    # Unflagged error rate
    unflagged_errors_base = sum(1 for r in results_baseline
                                if not r["correct"] and not r["flagged"])
    unflagged_errors_sel = sum(1 for r in results_selected
                               if not r["correct"] and not r["flagged"])
    unflagged_rate_base = unflagged_errors_base / total
    unflagged_rate_sel = unflagged_errors_sel / total

    # ── Print ──
    print(f"\n{'=' * 60}")
    print("RESULTS")
    print(f"{'=' * 60}")

    print(f"\n  Pipeline selection frequency:")
    for method in sorted(PIPELINES.keys()):
        count = selection_counts[method]
        frac = count / total if total > 0 else 0.0
        print(f"    {method:12s}: {count:5d} ({frac:.1%})")

    print(f"\n  {'Metric':35s} {'Baseline':>12s} {'Selected':>12s} {'Delta':>10s}")
    print(f"  {'-' * 73}")

    def row(label, base, sel, fmt=".4f"):
        delta = sel - base
        print(f"  {label:35s} {base:>12{fmt}} {sel:>12{fmt}} {delta:>+10{fmt}}")

    row("Overall accuracy", acc_base, acc_sel)
    for cn in CLASS_NAMES:
        row(f"  {cn}", per_class_base[cn], per_class_sel[cn])
    row("Abstain rate (pred changed)", 0.0, abstain_rate)
    row("Unflagged error rate", unflagged_rate_base, unflagged_rate_sel)

    # ── Save report ──
    report = {
        "total_images": total,
        "selection_counts": dict(selection_counts),
        "baseline": {
            "accuracy": acc_base,
            "per_class": per_class_base,
            "unflagged_error_rate": unflagged_rate_base,
            "unflagged_errors": unflagged_errors_base,
        },
        "selected": {
            "accuracy": acc_sel,
            "per_class": per_class_sel,
            "unflagged_error_rate": unflagged_rate_sel,
            "unflagged_errors": unflagged_errors_sel,
            "abstain_rate": abstain_rate,
        },
    }

    report_path = ROOT / "baselines" / "v1" / "preprocess_selector_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n  Report: {report_path}")

    print(f"\n{'=' * 60}")
    print("DONE")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
