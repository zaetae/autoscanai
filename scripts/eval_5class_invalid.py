#!/usr/bin/env python3
"""
Evaluate 5-Class Model with Invalid Class
==========================================

Reports:
  1. Skull-only false-positive rate (invalid/skull_* misclassified as real class)
  2. Overall invalid detection rate (per-type and combined)
  3. 4-class accuracy preservation on original test set

Usage:
    python scripts/eval_5class_invalid.py

Author: AutoScanAI Team
"""

import sys
import json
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

# ── Constants ──
CLASS_NAMES_5 = ["glioma", "meningioma", "notumor", "pituitary", "invalid"]
CLASS_NAMES_4 = ["glioma", "meningioma", "notumor", "pituitary"]
INVALID_CLASS_INDEX = 4
CHECKPOINT_5CLASS = ROOT / "models" / "autoscanai_diverse_5class.pth"
CHECKPOINT_4CLASS = ROOT / "models" / "autoscanai_diverse_trained.pth"


# ── Model ──
class DiverseModel(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        self.backbone = models.resnet18(weights=None)
        self.backbone.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_classes)
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, x):
        return self.backbone(x) / self.temperature


def preprocess(img_path):
    """Load, resize, equalize, and convert to tensor."""
    img = np.array(Image.open(img_path).convert("L"))
    img = cv2.resize(img, (224, 224))
    img = cv2.equalizeHist(img)
    t = torch.from_numpy(img).float().unsqueeze(0).unsqueeze(0) / 255.0
    t = (t - 0.5) / 0.5
    return t


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_dir = ROOT / "data" / "Testing"

    print("=" * 60)
    print("5-CLASS MODEL EVALUATION")
    print("=" * 60)
    print(f"Device    : {device}")
    print(f"Checkpoint: {CHECKPOINT_5CLASS.name}")

    # ── Load 5-class model ──
    model = DiverseModel(num_classes=5)
    ckpt = torch.load(str(CHECKPOINT_5CLASS), map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model = model.to(device).eval()
    print(f"Temperature: {model.temperature.item():.4f}")

    # ═════════════════════════════════════════════════════════════════════
    # Section 1: Invalid detection rate (per-type and combined)
    # ═════════════════════════════════════════════════════════════════════
    print(f"\n{'=' * 60}")
    print("INVALID DETECTION RATE")
    print(f"{'=' * 60}")

    invalid_dir = test_dir / "invalid"
    invalid_types = {"skull": [], "corner": [], "noise": [], "blank": []}

    if invalid_dir.exists():
        for p in sorted(invalid_dir.glob("*.jpg")):
            name = p.stem
            for itype in invalid_types:
                if name.startswith(itype):
                    invalid_types[itype].append(p)
                    break

    type_results = {}
    total_invalid = 0
    total_detected = 0

    for itype, paths in invalid_types.items():
        correct = 0
        misclassified_as = defaultdict(int)

        for p in tqdm(paths, desc=f"  {itype:8s}"):
            tensor = preprocess(p).to(device)
            with torch.no_grad():
                logits = model(tensor)
            pred = logits.argmax(dim=1).item()

            if pred == INVALID_CLASS_INDEX:
                correct += 1
            else:
                misclassified_as[CLASS_NAMES_5[pred]] += 1

        n = len(paths)
        detection_rate = correct / n if n > 0 else 0.0
        fp_rate = 1.0 - detection_rate

        type_results[itype] = {
            "total": n,
            "detected_as_invalid": correct,
            "detection_rate": detection_rate,
            "false_positive_rate": fp_rate,
            "misclassified_as": dict(misclassified_as),
        }
        total_invalid += n
        total_detected += correct

        print(f"  {itype:8s}: {correct}/{n} detected ({detection_rate:.1%}), "
              f"FP rate: {fp_rate:.1%}")

    combined_detection = total_detected / total_invalid if total_invalid > 0 else 0.0
    print(f"\n  Combined: {total_detected}/{total_invalid} ({combined_detection:.1%})")

    # ═════════════════════════════════════════════════════════════════════
    # Section 2: Skull-only false-positive rate
    # ═════════════════════════════════════════════════════════════════════
    skull_result = type_results.get("skull", {})
    skull_fp_rate = skull_result.get("false_positive_rate", 0.0)
    print(f"\n  Skull-only FP rate: {skull_fp_rate:.1%}")
    if skull_fp_rate < 0.05:
        print(f"  ✓ Target met: skull FP rate < 5%")
    else:
        print(f"  ✗ Target NOT met: skull FP rate >= 5%")

    # ═════════════════════════════════════════════════════════════════════
    # Section 3: 4-class accuracy preservation
    # ═════════════════════════════════════════════════════════════════════
    print(f"\n{'=' * 60}")
    print("4-CLASS ACCURACY PRESERVATION")
    print(f"{'=' * 60}")

    correct_4 = 0
    total_4 = 0
    per_class_correct = defaultdict(int)
    per_class_total = defaultdict(int)
    confusion = np.zeros((5, 5), dtype=int)

    for ci, cn in enumerate(CLASS_NAMES_4):
        cd = test_dir / cn
        if not cd.exists():
            continue
        for p in tqdm(sorted(cd.glob("*.jpg")), desc=f"  {cn:12s}"):
            tensor = preprocess(p).to(device)
            with torch.no_grad():
                logits = model(tensor)
            pred = logits.argmax(dim=1).item()

            confusion[ci][pred] += 1
            per_class_total[cn] += 1
            total_4 += 1
            if pred == ci:
                correct_4 += 1
                per_class_correct[cn] += 1

    acc_5class_on_4data = correct_4 / total_4 if total_4 > 0 else 0.0
    print(f"\n  5-class model on 4-class test set: {acc_5class_on_4data:.4f} "
          f"({correct_4}/{total_4})")

    # Per-class
    per_class_acc = {}
    for cn in CLASS_NAMES_4:
        n = per_class_total[cn]
        c = per_class_correct[cn]
        acc = c / n if n > 0 else 0.0
        per_class_acc[cn] = acc
        print(f"    {cn:12s}: {acc:.4f} ({c}/{n})")

    # Check how many real images got classified as "invalid"
    real_as_invalid = sum(confusion[ci][INVALID_CLASS_INDEX]
                         for ci in range(4))
    real_as_invalid_rate = real_as_invalid / total_4 if total_4 > 0 else 0.0
    print(f"\n  Real images misclassified as 'invalid': {real_as_invalid}/{total_4} "
          f"({real_as_invalid_rate:.2%})")

    # Compare with 4-class baseline
    baseline_acc = None
    baseline_path = ROOT / "baselines" / "v1" / "baseline_snapshot.json"
    if baseline_path.exists():
        with open(baseline_path) as f:
            baseline = json.load(f)
        baseline_acc = baseline.get("overall_accuracy") or baseline.get("accuracy")
        if baseline_acc is not None:
            delta = acc_5class_on_4data - baseline_acc
            print(f"\n  Baseline 4-class accuracy: {baseline_acc:.4f}")
            print(f"  Delta: {delta:+.4f}")
            if abs(delta) < 0.005:
                print(f"  ✓ Target met: accuracy degradation < 0.5%")
            elif delta < -0.005:
                print(f"  ✗ Target NOT met: accuracy degraded by {abs(delta):.2%}")
            else:
                print(f"  ✓ Accuracy actually improved by {delta:.2%}")

    # ═════════════════════════════════════════════════════════════════════
    # Save report
    # ═════════════════════════════════════════════════════════════════════
    report = {
        "invalid_detection": {
            "per_type": type_results,
            "combined": {
                "total": total_invalid,
                "detected": total_detected,
                "detection_rate": combined_detection,
            },
            "skull_fp_rate": skull_fp_rate,
            "skull_fp_target_met": skull_fp_rate < 0.05,
        },
        "accuracy_preservation": {
            "five_class_on_four_data": acc_5class_on_4data,
            "per_class": per_class_acc,
            "real_as_invalid": real_as_invalid,
            "real_as_invalid_rate": real_as_invalid_rate,
            "baseline_accuracy": baseline_acc,
            "total_4class_test": total_4,
        },
        "confusion_matrix": confusion.tolist(),
        "class_names": CLASS_NAMES_5,
    }

    report_path = ROOT / "baselines" / "v1" / "invalid_class_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)

    class NumpyEncoder(json.JSONEncoder):
        def default(self, obj):
            if isinstance(obj, (np.integer,)):
                return int(obj)
            if isinstance(obj, (np.floating,)):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            return super().default(obj)

    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, cls=NumpyEncoder)
    print(f"\n  Report: {report_path}")

    print(f"\n{'=' * 60}")
    print("DONE")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
