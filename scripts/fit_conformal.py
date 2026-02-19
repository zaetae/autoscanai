#!/usr/bin/env python3
"""
Fit RAPS Conformal Predictor
==============================

Calibrates a RAPS conformal predictor using a stratified 30/70 split
of the test set.  Saves:

  - models/conformal_params.json      (predictor parameters)
  - baselines/v1/conformal_report.json (evaluation metrics)

Usage:
    python scripts/fit_conformal.py

Author: AutoScanAI Team
"""

import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from conformal import RAPSConformalPredictor

CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]
CHECKPOINT = ROOT / "models" / "autoscanai_diverse_trained.pth"
TEST_DIR = ROOT / "data" / "Testing"

CAL_FRACTION = 0.30
SEED = 42
ALPHA = 0.02
LAM = 0.01
K_REG = 1


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


class DiverseModel(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        self.backbone = models.resnet18(weights=None)
        self.backbone.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_classes)
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, x):
        return self.backbone(x) / self.temperature


def load_test_samples():
    """Load all (path, label) pairs for the 4 real classes."""
    samples = []
    for ci, cn in enumerate(CLASS_NAMES):
        class_dir = TEST_DIR / cn
        if not class_dir.exists():
            continue
        for p in sorted(class_dir.glob("*.jpg")):
            samples.append((p, ci))
    return samples


def stratified_split(samples, cal_fraction=0.30, seed=42):
    """Stratified split into calibration and evaluation sets."""
    rng = np.random.RandomState(seed)

    by_class = defaultdict(list)
    for path, label in samples:
        by_class[label].append((path, label))

    cal, evl = [], []
    for label in sorted(by_class.keys()):
        items = by_class[label]
        rng.shuffle(items)
        n_cal = max(1, int(len(items) * cal_fraction))
        cal.extend(items[:n_cal])
        evl.extend(items[n_cal:])

    return cal, evl


def collect_logits(model, samples, device):
    """Run forward pass, return (logits [N,4], labels [N])."""
    all_logits = []
    all_labels = []

    for path, label in tqdm(samples, desc="  Forward pass"):
        img = np.array(Image.open(path).convert("L"))
        img = cv2.resize(img, (224, 224))
        img_eq = cv2.equalizeHist(img)

        t = torch.from_numpy(img_eq).float().unsqueeze(0).unsqueeze(0) / 255.0
        t = (t - 0.5) / 0.5
        t = t.to(device)

        with torch.no_grad():
            logits = model(t).cpu().numpy()[0]

        all_logits.append(logits)
        all_labels.append(label)

    return np.array(all_logits), np.array(all_labels)


def logits_to_probs(logits, T=1.0):
    """Apply temperature and softmax to logits array [N,K]."""
    scaled = logits / T
    e = np.exp(scaled - scaled.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def optimize_temperature_np(logits, labels, T_range=(0.1, 5.0), n_steps=200):
    """Grid search for optimal temperature minimizing NLL on numpy arrays."""
    best_T = 1.0
    best_nll = float("inf")
    for T in np.linspace(T_range[0], T_range[1], n_steps):
        probs = logits_to_probs(logits, T)
        # NLL = -mean(log(p[true_class]))
        nll = -np.mean(np.log(probs[np.arange(len(labels)), labels] + 1e-12))
        if nll < best_nll:
            best_nll = nll
            best_T = T
    return float(best_T), float(best_nll)


def evaluate_conformal(predictor, probs_array, labels):
    """Evaluate conformal predictor on data."""
    n = len(labels)
    covered = 0
    singletons = 0
    singleton_correct = 0
    ambiguous = 0
    empty = 0
    set_sizes = []
    per_class_covered = defaultdict(int)
    per_class_total = defaultdict(int)
    set_size_dist = defaultdict(int)

    for i in range(n):
        result = predictor.predict(probs_array[i])
        true_label = int(labels[i])

        per_class_total[CLASS_NAMES[true_label]] += 1

        if true_label in result.prediction_set:
            covered += 1
            per_class_covered[CLASS_NAMES[true_label]] += 1

        set_sizes.append(result.set_size)
        set_size_dist[result.set_size] += 1

        if result.is_singleton:
            singletons += 1
            if result.singleton_prediction == true_label:
                singleton_correct += 1
        elif result.is_ambiguous:
            ambiguous += 1
        elif result.is_empty:
            empty += 1

    coverage = covered / n if n > 0 else 0.0
    singleton_rate = singletons / n if n > 0 else 0.0
    ambiguous_rate = ambiguous / n if n > 0 else 0.0
    empty_rate = empty / n if n > 0 else 0.0
    singleton_accuracy = singleton_correct / singletons if singletons > 0 else 0.0
    avg_set_size = float(np.mean(set_sizes)) if set_sizes else 0.0

    per_class_coverage = {}
    for cn in CLASS_NAMES:
        total = per_class_total.get(cn, 0)
        cov = per_class_covered.get(cn, 0)
        per_class_coverage[cn] = cov / total if total > 0 else 0.0

    return {
        "coverage": coverage,
        "singleton_rate": singleton_rate,
        "ambiguous_rate": ambiguous_rate,
        "empty_rate": empty_rate,
        "singleton_accuracy": singleton_accuracy,
        "singleton_error_rate": 1.0 - singleton_accuracy,
        "avg_set_size": avg_set_size,
        "per_class_coverage": per_class_coverage,
        "set_size_distribution": dict(set_size_dist),
        "n_singletons": singletons,
        "n_ambiguous": ambiguous,
        "n_empty": empty,
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 60)
    print("RAPS CONFORMAL PREDICTION — CALIBRATION")
    print("=" * 60)
    print(f"  Device    : {device}")
    print(f"  Checkpoint: {CHECKPOINT.name}")
    print(f"  Alpha     : {ALPHA}")
    print(f"  Lambda    : {LAM}")
    print(f"  k_reg     : {K_REG}")
    print(f"  Cal frac  : {CAL_FRACTION}")
    print(f"  Seed      : {SEED}")

    # 1. Load model
    model = DiverseModel(4)
    ckpt = torch.load(str(CHECKPOINT), map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model = model.to(device).eval()
    T = model.temperature.item()
    print(f"  Temperature: {T:.4f}")

    # 2. Load samples
    samples = load_test_samples()
    print(f"  Total test images: {len(samples)}")

    # 3. Stratified split
    cal_samples, eval_samples = stratified_split(samples, CAL_FRACTION, SEED)
    print(f"  Calibration: {len(cal_samples)}")
    print(f"  Evaluation : {len(eval_samples)}")

    # 4. Collect logits
    print("\nCollecting calibration logits...")
    cal_logits, cal_labels = collect_logits(model, cal_samples, device)

    print("Collecting evaluation logits...")
    eval_logits, eval_labels = collect_logits(model, eval_samples, device)

    # 5. Optimize post-hoc temperature on calibration set
    print("\nOptimizing post-hoc temperature on calibration set...")
    opt_T, opt_nll = optimize_temperature_np(cal_logits, cal_labels)
    print(f"  Optimal post-hoc T = {opt_T:.4f} (NLL = {opt_nll:.4f})")

    # Apply optimal temperature to get calibrated probabilities
    cal_probs = logits_to_probs(cal_logits, opt_T)
    eval_probs = logits_to_probs(eval_logits, opt_T)

    cal_acc = (cal_probs.argmax(axis=1) == cal_labels).mean()
    eval_acc = (eval_probs.argmax(axis=1) == eval_labels).mean()
    print(f"  Cal accuracy  : {cal_acc:.4f}")
    print(f"  Eval accuracy : {eval_acc:.4f}")

    # 6. Calibrate RAPS
    np.random.seed(SEED)
    q_hat = RAPSConformalPredictor.calibrate(
        cal_probs, cal_labels, alpha=ALPHA, lam=LAM, k_reg=K_REG,
    )
    print(f"\n  q_hat = {q_hat:.6f}")

    # 6. Evaluate on calibration set (sanity check)
    predictor = RAPSConformalPredictor(
        q_hat=q_hat, alpha=ALPHA, lam=LAM, k_reg=K_REG, class_names=CLASS_NAMES,
    )
    cal_metrics = evaluate_conformal(predictor, cal_probs, cal_labels)
    print(f"\n  Calibration set coverage: {cal_metrics['coverage']:.4f}")

    # 7. Evaluate on evaluation set
    eval_metrics = evaluate_conformal(predictor, eval_probs, eval_labels)

    print(f"\n{'=' * 60}")
    print("EVALUATION RESULTS")
    print(f"{'=' * 60}")
    print(f"  Coverage           : {eval_metrics['coverage']:.4f} (target >= {1 - ALPHA:.2f})")
    print(f"  Singleton rate     : {eval_metrics['singleton_rate']:.4f}")
    print(f"  Singleton accuracy : {eval_metrics['singleton_accuracy']:.4f}")
    print(f"  Singleton error    : {eval_metrics['singleton_error_rate']:.4f} (target < {ALPHA:.2f})")
    print(f"  Ambiguous rate     : {eval_metrics['ambiguous_rate']:.4f}")
    print(f"  Empty rate         : {eval_metrics['empty_rate']:.4f}")
    print(f"  Avg set size       : {eval_metrics['avg_set_size']:.3f}")
    print(f"\n  Per-class coverage:")
    for cn, cov in eval_metrics["per_class_coverage"].items():
        print(f"    {cn:15s}: {cov:.4f}")
    print(f"\n  Set size distribution:")
    for size in sorted(eval_metrics["set_size_distribution"].keys()):
        count = eval_metrics["set_size_distribution"][size]
        print(f"    size {size}: {count}")

    # 8. Save conformal_params.json
    params = {
        "q_hat": q_hat,
        "alpha": ALPHA,
        "lambda": LAM,
        "k_reg": K_REG,
        "class_names": CLASS_NAMES,
        "calibration_n": len(cal_samples),
        "calibration_seed": SEED,
        "model_checkpoint": CHECKPOINT.name,
        "model_temperature": T,
        "posthoc_temperature": opt_T,
    }
    params_path = ROOT / "models" / "conformal_params.json"
    with open(params_path, "w") as f:
        json.dump(params, f, indent=2, cls=NumpyEncoder)
    print(f"\n  Saved: {params_path}")

    # 9. Save report
    report = {
        "method": "RAPS",
        "alpha": ALPHA,
        "lambda": LAM,
        "k_reg": K_REG,
        "q_hat": q_hat,
        "posthoc_temperature": opt_T,
        "calibration_set_size": len(cal_samples),
        "evaluation_set_size": len(eval_samples),
        "calibration_metrics": cal_metrics,
        "evaluation_metrics": eval_metrics,
        "timestamp": datetime.now().isoformat(),
    }
    report_path = ROOT / "baselines" / "v1" / "conformal_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, cls=NumpyEncoder)
    print(f"  Saved: {report_path}")

    print(f"\n{'=' * 60}")
    print("DONE")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
