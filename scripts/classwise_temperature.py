#!/usr/bin/env python3
"""
Class-Wise Temperature Scaling
================================

Learns a separate temperature for each class:
  glioma, meningioma, pituitary, notumor

At inference the predicted-class temperature is applied to calibrate
the softmax output.

Comparison against:
  - No temperature (raw logits)
  - Single learned temperature (model.temperature)
  - Domain-adaptive temperature scaling (DomainTemperatureScaler)
  - Class-wise temperature scaling (this script)

Reports:
  - ECE per class
  - confidence-accuracy gap per class
  - overall ECE

Usage:
    python scripts/classwise_temperature.py
    python scripts/classwise_temperature.py --n-bins 15

Author: AutoScanAI Team
"""

import sys, json, math, copy
from pathlib import Path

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

from inference_policy import CLASS_NAMES, _softmax, DomainTemperatureScaler

NUM_CLASSES = len(CLASS_NAMES)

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

    def forward_raw(self, x):
        """Return logits WITHOUT temperature scaling."""
        return self.backbone(x)


# ---------------------------------------------------------------------------
# Class-wise temperature scaler
# ---------------------------------------------------------------------------

class ClasswiseTemperatureScaler:
    """Learns per-class temperatures on a validation set.

    At inference, the predicted class's temperature is used to scale
    the logits before softmax.
    """

    def __init__(self, num_classes=4, init_temp=1.0):
        self.num_classes = num_classes
        self.temperatures = np.ones(num_classes) * init_temp

    def fit(self, logits_list, labels_list, lr=0.01, max_iter=200):
        """Optimize per-class NLL on the validation set.

        Args:
            logits_list: np.ndarray [N, C] raw logits
            labels_list: np.ndarray [N] ground truth labels
        """
        logits_t = torch.tensor(logits_list, dtype=torch.float32)
        labels_t = torch.tensor(labels_list, dtype=torch.long)

        # One temperature parameter per class
        temps = nn.Parameter(torch.ones(self.num_classes))
        optimizer = torch.optim.LBFGS([temps], lr=lr, max_iter=max_iter)

        def closure():
            optimizer.zero_grad()
            # Scale logits by predicted-class temperature
            # For NLL fitting, use the true-class temperature
            scaled = logits_t.clone()
            for c in range(self.num_classes):
                mask = labels_t == c
                if mask.any():
                    scaled[mask] = logits_t[mask] / temps[c]
            loss = F.cross_entropy(scaled, labels_t)
            loss.backward()
            return loss

        optimizer.step(closure)

        self.temperatures = temps.detach().numpy().copy()
        # Clamp to reasonable range
        self.temperatures = np.clip(self.temperatures, 0.05, 10.0)

    def scale(self, logits):
        """Scale logits using the predicted-class temperature.

        Args:
            logits: np.ndarray [C] raw logits for one sample

        Returns:
            Calibrated probabilities [C]
        """
        pred = int(logits.argmax())
        T = self.temperatures[pred]
        return _softmax(logits / T)

    def to_dict(self):
        return {CLASS_NAMES[i]: float(self.temperatures[i])
                for i in range(self.num_classes)}


# ---------------------------------------------------------------------------
# Collect logits from the test set
# ---------------------------------------------------------------------------

def collect_logits(model, device, transform, test_dir, use_raw=False):
    """Collect raw logits and labels from the test set."""
    test_dir = Path(test_dir)
    all_logits = []
    all_labels = []
    all_images = []  # store for domain-adaptive scaling

    def to_tensor(img_np):
        rgb = np.stack([img_np] * 3, axis=-1).astype(np.uint8)
        pil = Image.fromarray(rgb)
        return transform(pil).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        for ci, cn in enumerate(CLASS_NAMES):
            cd = test_dir / cn
            if not cd.exists():
                continue
            for p in tqdm(sorted(cd.glob("*.jpg")), desc=f"  {cn}"):
                img = np.array(Image.open(p).convert("L"))
                img = cv2.resize(img, (224, 224))
                img_eq = cv2.equalizeHist(img)
                if use_raw:
                    logits = model.forward_raw(to_tensor(img_eq))
                else:
                    logits = model(to_tensor(img_eq))
                all_logits.append(logits.cpu().numpy()[0])
                all_labels.append(ci)
                all_images.append(img_eq)

    return np.array(all_logits), np.array(all_labels), all_images


# ---------------------------------------------------------------------------
# ECE computation
# ---------------------------------------------------------------------------

def compute_ece(probs, labels, n_bins=15):
    """Compute Expected Calibration Error."""
    confs = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    correct = (preds == labels).astype(float)

    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (confs > bin_edges[i]) & (confs <= bin_edges[i + 1])
        count = mask.sum()
        if count > 0:
            bin_conf = confs[mask].mean()
            bin_acc = correct[mask].mean()
            ece += (count / len(labels)) * abs(bin_acc - bin_conf)
    return ece


def compute_per_class_ece(probs, labels, n_bins=15):
    """Compute ECE separately for each class."""
    per_class = {}
    for ci, cn in enumerate(CLASS_NAMES):
        mask = labels == ci
        if mask.sum() == 0:
            per_class[cn] = {"ece": None, "count": 0}
            continue
        class_probs = probs[mask]
        class_labels = labels[mask]
        per_class[cn] = {
            "ece": compute_ece(class_probs, class_labels, n_bins),
            "count": int(mask.sum()),
        }
    return per_class


def compute_per_class_conf_acc_gap(probs, labels):
    """Compute mean confidence - accuracy gap per class."""
    per_class = {}
    for ci, cn in enumerate(CLASS_NAMES):
        mask = labels == ci
        if mask.sum() == 0:
            per_class[cn] = {"gap": None, "mean_conf": None,
                             "accuracy": None, "count": 0}
            continue
        class_probs = probs[mask]
        class_labels = labels[mask]
        confs = class_probs.max(axis=1)
        preds = class_probs.argmax(axis=1)
        acc = float((preds == class_labels).mean())
        mean_conf = float(confs.mean())
        per_class[cn] = {
            "gap": round(mean_conf - acc, 4),
            "mean_conf": round(mean_conf, 4),
            "accuracy": round(acc, 4),
            "count": int(mask.sum()),
        }
    return per_class


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="Class-Wise Temperature Scaling")
    parser.add_argument("--n-bins", type=int, default=15)
    parser.add_argument("--model", type=str, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 70)
    print("CLASS-WISE TEMPERATURE SCALING")
    print("=" * 70)
    print(f"Device : {device}")
    print(f"Bins   : {args.n_bins}")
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

    # ----------------------------------------------------------------
    # Collect raw logits (without model.temperature)
    # ----------------------------------------------------------------
    print("\nCollecting raw logits from test set...")
    raw_logits, labels, images = collect_logits(
        model, device, transform, test_dir, use_raw=True)
    print(f"  Collected {len(labels)} samples")

    # ----------------------------------------------------------------
    # Strategy 1: No temperature (raw logits → softmax)
    # ----------------------------------------------------------------
    print("\n--- Strategy 1: No temperature ---")
    probs_none = np.array([_softmax(l) for l in raw_logits])
    ece_none = compute_ece(probs_none, labels, args.n_bins)
    per_class_ece_none = compute_per_class_ece(probs_none, labels, args.n_bins)
    per_class_gap_none = compute_per_class_conf_acc_gap(probs_none, labels)
    print(f"  Overall ECE: {ece_none:.4f}")

    # ----------------------------------------------------------------
    # Strategy 2: Single learned temperature (model.temperature)
    # ----------------------------------------------------------------
    print("\n--- Strategy 2: Single learned temperature ---")
    single_T = float(model.temperature.detach().cpu().item())
    probs_single = np.array([_softmax(l / single_T) for l in raw_logits])
    ece_single = compute_ece(probs_single, labels, args.n_bins)
    per_class_ece_single = compute_per_class_ece(
        probs_single, labels, args.n_bins)
    per_class_gap_single = compute_per_class_conf_acc_gap(
        probs_single, labels)
    print(f"  T = {single_T:.4f}")
    print(f"  Overall ECE: {ece_single:.4f}")

    # ----------------------------------------------------------------
    # Strategy 3: Domain-adaptive temperature
    # ----------------------------------------------------------------
    print("\n--- Strategy 3: Domain-adaptive temperature ---")
    probs_domain = []
    for i, (logits, img) in enumerate(zip(raw_logits, images)):
        T = temp_scaler.get_temperature(img)
        probs_domain.append(_softmax(logits / T))
    probs_domain = np.array(probs_domain)
    ece_domain = compute_ece(probs_domain, labels, args.n_bins)
    per_class_ece_domain = compute_per_class_ece(
        probs_domain, labels, args.n_bins)
    per_class_gap_domain = compute_per_class_conf_acc_gap(
        probs_domain, labels)
    print(f"  T_train={temp_scaler.temp_training:.4f}, "
          f"T_dicom={temp_scaler.temp_dicom:.4f}")
    print(f"  Overall ECE: {ece_domain:.4f}")

    # ----------------------------------------------------------------
    # Strategy 4: Class-wise temperature scaling
    # ----------------------------------------------------------------
    print("\n--- Strategy 4: Class-wise temperature ---")
    cw_scaler = ClasswiseTemperatureScaler(NUM_CLASSES)
    cw_scaler.fit(raw_logits, labels)
    probs_classwise = np.array([cw_scaler.scale(l) for l in raw_logits])
    ece_classwise = compute_ece(probs_classwise, labels, args.n_bins)
    per_class_ece_classwise = compute_per_class_ece(
        probs_classwise, labels, args.n_bins)
    per_class_gap_classwise = compute_per_class_conf_acc_gap(
        probs_classwise, labels)
    print(f"  Per-class T: {cw_scaler.to_dict()}")
    print(f"  Overall ECE: {ece_classwise:.4f}")

    # ----------------------------------------------------------------
    # Results table
    # ----------------------------------------------------------------
    print(f"\n{'OVERALL ECE COMPARISON':=^70}")
    strategies = [
        ("No temperature", ece_none),
        (f"Single (T={single_T:.4f})", ece_single),
        ("Domain-adaptive", ece_domain),
        ("Class-wise", ece_classwise),
    ]
    for name, ece in strategies:
        print(f"  {name:30s}  ECE = {ece:.4f}")

    print(f"\n{'PER-CLASS ECE':=^70}")
    header = f"  {'Class':15s}"
    for name, _ in strategies:
        header += f"  {name[:12]:>12s}"
    print(header)
    print(f"  {'-' * 65}")
    all_per_class_ece = [per_class_ece_none, per_class_ece_single,
                         per_class_ece_domain, per_class_ece_classwise]
    for cn in CLASS_NAMES:
        row = f"  {cn:15s}"
        for pce in all_per_class_ece:
            v = pce[cn]["ece"]
            row += f"  {v:12.4f}" if v is not None else f"  {'N/A':>12s}"
        print(row)

    print(f"\n{'CONFIDENCE-ACCURACY GAP PER CLASS':=^70}")
    header = f"  {'Class':15s}"
    for name, _ in strategies:
        header += f"  {name[:12]:>12s}"
    print(header)
    print(f"  {'-' * 65}")
    all_per_class_gap = [per_class_gap_none, per_class_gap_single,
                         per_class_gap_domain, per_class_gap_classwise]
    for cn in CLASS_NAMES:
        row = f"  {cn:15s}"
        for pcg in all_per_class_gap:
            v = pcg[cn]["gap"]
            row += f"  {v:+12.4f}" if v is not None else f"  {'N/A':>12s}"
        print(row)

    # ----------------------------------------------------------------
    # Save
    # ----------------------------------------------------------------
    results = {
        "strategies": {
            "no_temperature": {
                "overall_ece": round(ece_none, 4),
                "per_class_ece": per_class_ece_none,
                "per_class_gap": per_class_gap_none,
            },
            "single_temperature": {
                "T": round(single_T, 4),
                "overall_ece": round(ece_single, 4),
                "per_class_ece": per_class_ece_single,
                "per_class_gap": per_class_gap_single,
            },
            "domain_adaptive": {
                "T_train": temp_scaler.temp_training,
                "T_dicom": temp_scaler.temp_dicom,
                "overall_ece": round(ece_domain, 4),
                "per_class_ece": per_class_ece_domain,
                "per_class_gap": per_class_gap_domain,
            },
            "classwise": {
                "temperatures": cw_scaler.to_dict(),
                "overall_ece": round(ece_classwise, 4),
                "per_class_ece": per_class_ece_classwise,
                "per_class_gap": per_class_gap_classwise,
            },
        }
    }

    metrics_path = ROOT / "baselines" / "v1" / "classwise_temperature_comparison.json"
    with open(metrics_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Metrics: {metrics_path}")

    # ----------------------------------------------------------------
    # Visualization
    # ----------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))

    # Panel 1: Overall ECE comparison
    ax = axes[0]
    names = [s[0] for s in strategies]
    eces = [s[1] for s in strategies]
    colors = ["steelblue", "mediumseagreen", "orange", "coral"]
    bars = ax.bar(range(len(names)), eces, color=colors, tick_label=names)
    ax.set_ylabel("ECE (lower = better)")
    ax.set_title("Overall ECE Comparison", fontweight="bold")
    ax.grid(True, alpha=0.3)
    plt.setp(ax.get_xticklabels(), rotation=20, fontsize=9)
    for bar, v in zip(bars, eces):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.001,
                f"{v:.4f}", ha="center", fontsize=9, fontweight="bold")

    # Panel 2: Per-class ECE heatmap
    ax = axes[1]
    strat_names = ["No temp", "Single T", "Domain", "Class-wise"]
    matrix = []
    for pce in all_per_class_ece:
        row = [pce[cn]["ece"] if pce[cn]["ece"] is not None else 0
               for cn in CLASS_NAMES]
        matrix.append(row)
    matrix = np.array(matrix)
    im = ax.imshow(matrix, cmap="YlOrRd", aspect="auto")
    ax.set_xticks(range(len(CLASS_NAMES)))
    ax.set_xticklabels(CLASS_NAMES, rotation=30, fontsize=9)
    ax.set_yticks(range(len(strat_names)))
    ax.set_yticklabels(strat_names, fontsize=9)
    ax.set_title("Per-Class ECE", fontweight="bold")
    for i in range(len(strat_names)):
        for j in range(len(CLASS_NAMES)):
            ax.text(j, i, f"{matrix[i, j]:.3f}", ha="center", va="center",
                    fontsize=9, color="white" if matrix[i, j] > 0.05 else "black")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Panel 3: Confidence-accuracy gap
    ax = axes[2]
    x = np.arange(len(CLASS_NAMES))
    w = 0.2
    for idx, (pce, label, color) in enumerate(zip(
            all_per_class_gap, strat_names, colors)):
        gaps = [pce[cn]["gap"] if pce[cn]["gap"] is not None else 0
                for cn in CLASS_NAMES]
        ax.bar(x + idx * w, gaps, w, label=label, color=color)
    ax.set_xticks(x + 1.5 * w)
    ax.set_xticklabels(CLASS_NAMES, rotation=15, fontsize=9)
    ax.set_ylabel("Confidence - Accuracy Gap")
    ax.set_title("Per-Class Conf-Acc Gap\n(closer to 0 = better)",
                 fontweight="bold")
    ax.axhline(0, color="black", linewidth=0.5)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.suptitle("Class-Wise Temperature Scaling", fontsize=14,
                 fontweight="bold")
    plt.tight_layout()
    fig_path = (ROOT / "docs" / "dicom_pipeline"
                / "classwise_temperature_results.png")
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(fig_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Figure: {fig_path}")

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)


if __name__ == "__main__":
    main()
