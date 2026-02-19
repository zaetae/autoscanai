#!/usr/bin/env python3
"""
Agreement-Based Ensemble vs Single-Pass vs Entropy-Weighted
============================================================

Runs predictions under four preprocessing views:
  - original (histogram-equalized)
  - histEq   (double histeq for contrast boost)
  - series-normalized (CLAHE)
  - light-blur (Gaussian σ=0.5)

Decision rules compared:
  1. Single-pass     — use original only
  2. Entropy-weighted — average softmax probs weighted by 1/entropy
  3. Agreement-based  — if >=3 views agree, accept; else abstain

Reports:
  - accuracy
  - confident accuracy (accuracy on non-abstained samples)
  - abstention rate

Usage:
    python scripts/agreement_ensemble.py
    python scripts/agreement_ensemble.py --agree-threshold 3

Author: AutoScanAI Team
"""

import sys, json, math
from pathlib import Path
from collections import Counter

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
# Four preprocessing views
# ---------------------------------------------------------------------------

def get_four_views(image_np):
    """Return dict of four preprocessed views from a histeq image."""
    img = image_np.astype(np.uint8)
    return {
        "original": img,
        "histeq": cv2.equalizeHist(img),
        "series_norm": cv2.createCLAHE(
            clipLimit=2.0, tileGridSize=(8, 8)).apply(img),
        "light_blur": cv2.GaussianBlur(img, (3, 3), 0.5),
    }

VIEW_NAMES = ["original", "histeq", "series_norm", "light_blur"]


# ---------------------------------------------------------------------------
# Ensemble strategies (pure functions — testable)
# ---------------------------------------------------------------------------

def single_pass_decision(probs_dict):
    """Use only the 'original' view."""
    probs = probs_dict["original"]
    pred = int(probs.argmax())
    conf = float(probs.max())
    return pred, conf, False  # (pred, conf, abstained)


def entropy_weighted_decision(probs_dict):
    """Average probs weighted by inverse entropy."""
    weights = {}
    for name, probs in probs_dict.items():
        ent = -float(np.sum(probs * np.log(probs + 1e-10)))
        weights[name] = 1.0 / (ent + 1e-10)

    total_w = sum(weights.values())
    avg_probs = np.zeros_like(list(probs_dict.values())[0])
    for name, probs in probs_dict.items():
        avg_probs += (weights[name] / total_w) * probs

    pred = int(avg_probs.argmax())
    conf = float(avg_probs.max())
    return pred, conf, False


def agreement_decision(probs_dict, agree_threshold=3):
    """If >= agree_threshold views agree on class, accept; else abstain.

    When accepting, confidence = max prob from the majority-class view
    with highest confidence.
    """
    preds = {}
    confs = {}
    for name, probs in probs_dict.items():
        preds[name] = int(probs.argmax())
        confs[name] = float(probs.max())

    counter = Counter(preds.values())
    majority_class, majority_count = counter.most_common(1)[0]

    if majority_count >= agree_threshold:
        # Accept: use best conf among agreeing views
        best_conf = max(confs[n] for n in preds if preds[n] == majority_class)
        return majority_class, best_conf, False
    else:
        # Abstain
        return majority_class, 0.0, True


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_all_strategies(model, device, transform, test_dir, temp_scaler,
                            agree_threshold=3):
    """Run all three strategies on the test set. Return per-strategy results."""
    test_dir = Path(test_dir)

    def to_tensor(img_np):
        rgb = np.stack([img_np] * 3, axis=-1).astype(np.uint8)
        pil = Image.fromarray(rgb)
        return transform(pil).unsqueeze(0).to(device)

    results = {
        "single_pass": {"correct": 0, "total": 0, "abstained": 0,
                        "confident_correct": 0, "confident_total": 0},
        "entropy_weighted": {"correct": 0, "total": 0, "abstained": 0,
                             "confident_correct": 0, "confident_total": 0},
        "agreement": {"correct": 0, "total": 0, "abstained": 0,
                      "confident_correct": 0, "confident_total": 0},
    }

    for ci, cn in enumerate(CLASS_NAMES):
        cd = test_dir / cn
        if not cd.exists():
            continue
        for p in tqdm(sorted(cd.glob("*.jpg")), desc=f"  {cn}"):
            img = np.array(Image.open(p).convert("L"))
            img = cv2.resize(img, (224, 224))
            img_eq = cv2.equalizeHist(img)

            # Get 4 views
            views = get_four_views(img_eq)

            # Predict on each view
            probs_dict = {}
            for name in VIEW_NAMES:
                with torch.no_grad():
                    logits = model(to_tensor(views[name])).cpu().numpy()[0]
                T = temp_scaler.get_temperature(views[name])
                probs_dict[name] = _softmax(logits / T)

            # Strategy 1: Single-pass
            pred, conf, abstained = single_pass_decision(probs_dict)
            results["single_pass"]["total"] += 1
            if pred == ci:
                results["single_pass"]["correct"] += 1
            if not abstained:
                results["single_pass"]["confident_total"] += 1
                if pred == ci:
                    results["single_pass"]["confident_correct"] += 1

            # Strategy 2: Entropy-weighted
            pred, conf, abstained = entropy_weighted_decision(probs_dict)
            results["entropy_weighted"]["total"] += 1
            if pred == ci:
                results["entropy_weighted"]["correct"] += 1
            if not abstained:
                results["entropy_weighted"]["confident_total"] += 1
                if pred == ci:
                    results["entropy_weighted"]["confident_correct"] += 1

            # Strategy 3: Agreement-based
            pred, conf, abstained = agreement_decision(
                probs_dict, agree_threshold)
            results["agreement"]["total"] += 1
            if not abstained:
                results["agreement"]["confident_total"] += 1
                if pred == ci:
                    results["agreement"]["correct"] += 1
                    results["agreement"]["confident_correct"] += 1
            else:
                results["agreement"]["abstained"] += 1
                # For overall accuracy, count abstained as wrong
                # (they didn't commit to a prediction)

    # Compute summary metrics
    summary = {}
    for strategy, r in results.items():
        n = r["total"]
        summary[strategy] = {
            "accuracy": r["correct"] / n if n > 0 else 0.0,
            "confident_accuracy": (r["confident_correct"] / r["confident_total"]
                                    if r["confident_total"] > 0 else 0.0),
            "abstention_rate": r["abstained"] / n if n > 0 else 0.0,
            "total": n,
            "abstained": r["abstained"],
            "confident_total": r["confident_total"],
        }

    return summary


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def create_figure(summary, agree_threshold, output_path):
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    strategies = ["single_pass", "entropy_weighted", "agreement"]
    labels = ["Single-Pass", "Entropy-Weighted", "Agreement-Based"]
    colors = ["steelblue", "mediumseagreen", "coral"]

    # Panel 1: Accuracy
    ax = axes[0]
    accs = [summary[s]["accuracy"] * 100 for s in strategies]
    bars = ax.bar(labels, accs, color=colors)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Overall Accuracy", fontweight="bold")
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3)
    for bar, v in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{v:.1f}%", ha="center", fontsize=10, fontweight="bold")

    # Panel 2: Confident accuracy
    ax = axes[1]
    conf_accs = [summary[s]["confident_accuracy"] * 100 for s in strategies]
    bars = ax.bar(labels, conf_accs, color=colors)
    ax.set_ylabel("Confident Accuracy (%)")
    ax.set_title("Accuracy on Non-Abstained Samples", fontweight="bold")
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3)
    for bar, v in zip(bars, conf_accs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{v:.1f}%", ha="center", fontsize=10, fontweight="bold")

    # Panel 3: Summary
    ax = axes[2]
    ax.axis("off")
    txt = (
        f"AGREEMENT ENSEMBLE COMPARISON\n"
        f"{'=' * 35}\n\n"
        f"Views: original, histEq,\n"
        f"       series-norm, light-blur\n\n"
        f"Agreement threshold: >= {agree_threshold}\n\n"
    )
    for s, lbl in zip(strategies, labels):
        r = summary[s]
        txt += (f"{lbl}:\n"
                f"  Accuracy      : {r['accuracy']:.1%}\n"
                f"  Confident Acc : {r['confident_accuracy']:.1%}\n"
                f"  Abstention    : {r['abstention_rate']:.1%}\n\n")

    ax.text(0.05, 0.95, txt, transform=ax.transAxes, fontsize=10,
            va="top", fontfamily="monospace",
            bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.9))

    plt.suptitle("Ensemble Strategy Comparison", fontsize=14,
                 fontweight="bold")
    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Figure: {output_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="Agreement-Based Ensemble Comparison")
    parser.add_argument("--agree-threshold", type=int, default=3,
                        help="Min views that must agree to accept (default 3)")
    parser.add_argument("--model", type=str, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 70)
    print("AGREEMENT-BASED ENSEMBLE COMPARISON")
    print("=" * 70)
    print(f"Device             : {device}")
    print(f"Agreement threshold: >= {args.agree_threshold} of 4 views")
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
    test_dir = ROOT / "data" / "Testing"

    # Evaluate
    print("\nEvaluating all strategies...")
    summary = evaluate_all_strategies(
        model, device, transform, test_dir, temp_scaler,
        args.agree_threshold)

    # Print results
    print(f"\n{'RESULTS':=^70}")
    print(f"  {'Strategy':25s} {'Accuracy':>10s} {'Conf. Acc':>10s} "
          f"{'Abstain':>10s}")
    print(f"  {'-' * 60}")
    labels = {"single_pass": "Single-Pass",
              "entropy_weighted": "Entropy-Weighted",
              "agreement": "Agreement-Based"}
    for s, lbl in labels.items():
        r = summary[s]
        print(f"  {lbl:25s} {r['accuracy']:10.1%} "
              f"{r['confident_accuracy']:10.1%} "
              f"{r['abstention_rate']:10.1%}")

    # Save
    metrics_path = ROOT / "baselines" / "v1" / "agreement_ensemble_comparison.json"
    with open(metrics_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n  Metrics: {metrics_path}")

    fig_path = (ROOT / "docs" / "dicom_pipeline"
                / "agreement_ensemble_comparison.png")
    create_figure(summary, args.agree_threshold, fig_path)

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)


if __name__ == "__main__":
    main()
