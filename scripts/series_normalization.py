#!/usr/bin/env python3
"""
Per-Series DICOM Normalization Comparison

Given a DICOM series (multiple slices):
  - compute robust intensity percentiles (p2, p98) across the series
  - normalize each slice using the same p2/p98 (clip then scale)

Compare on DICOM normals:
  - no normalization
  - histeq
  - series-percentile normalization

Measure accuracy and stability under blur.
Save: series_normalization_comparison.png

Author: AutoScanAI Team
"""

import sys
from pathlib import Path
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image
from tqdm import tqdm
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from inference_policy import CLASS_NAMES, _softmax, DomainTemperatureScaler


# -- Model -------------------------------------------------------------------

class DiverseModel(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()
        self.backbone = models.resnet18(weights=None)
        self.backbone.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_classes)
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, x):
        return self.backbone(x) / self.temperature


# -- Normalization methods ---------------------------------------------------

def norm_none(img):
    """No normalization — just return raw image."""
    return img


def norm_histeq(img):
    """Per-slice histogram equalization."""
    return cv2.equalizeHist(img.astype(np.uint8))


class SeriesPercentileNormalizer:
    """Compute p2/p98 across a simulated series, apply to each slice."""

    def __init__(self, slices):
        """slices: list of np arrays (H, W), uint8 or float."""
        all_vals = np.concatenate([s.ravel() for s in slices])
        self.p2 = float(np.percentile(all_vals, 2))
        self.p98 = float(np.percentile(all_vals, 98))

    def normalize(self, img):
        """Clip to [p2, p98] then scale to [0, 255]."""
        out = img.astype(np.float32)
        if self.p98 > self.p2:
            out = np.clip(out, self.p2, self.p98)
            out = (out - self.p2) / (self.p98 - self.p2) * 255.0
        return out.astype(np.uint8)


# -- Blur helper -------------------------------------------------------------

def apply_edge_blur(image, level="light"):
    cfg = {"light": (0.5, 5), "medium": (1.0, 9), "heavy": (1.5, 11)}
    sigma, d = cfg[level]
    out = cv2.bilateralFilter(image.astype(np.uint8), d, 75, 75)
    return cv2.GaussianBlur(out, (3, 3), sigma)


# -- Simulated series --------------------------------------------------------

def simulate_series(img_np, n_slices=5):
    """Simulate a DICOM series from a single image.

    Returns list of n_slices images with varying intensity/translation.
    """
    h, w = img_np.shape[:2]
    slices = []
    rng = np.random.RandomState(42)

    for i in range(n_slices):
        # Intensity variation: ±10%
        factor = 0.90 + 0.04 * i  # 0.90, 0.94, 0.98, 1.02, 1.06
        shifted = np.clip(img_np.astype(np.float32) * factor, 0, 255)

        # Small translation
        dx = rng.randint(-3, 4)
        dy = rng.randint(-2, 3)
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        shifted = cv2.warpAffine(shifted.astype(np.uint8), M, (w, h))
        slices.append(shifted)

    return slices


# -- Evaluation pipeline -----------------------------------------------------

def evaluate_method(model, device, transform, test_dir, norm_fn_factory,
                    blur_level=None, desc="eval"):
    """Evaluate accuracy with a given normalization method.

    norm_fn_factory: callable(slices) -> callable(img) -> normalized_img
    If None, applies norm_fn directly (non-series-aware).
    """
    model.eval()
    correct, total = 0, 0

    def to_tensor(arr):
        rgb = np.stack([arr] * 3, axis=-1).astype(np.uint8)
        pil = Image.fromarray(rgb)
        return transform(pil).unsqueeze(0).to(device)

    for ci, cn in enumerate(CLASS_NAMES):
        cd = Path(test_dir) / cn
        if not cd.exists():
            continue
        for p in cd.glob("*.jpg"):
            img = np.array(Image.open(p).convert("L"))
            img = cv2.resize(img, (224, 224))

            # Simulate series
            series = simulate_series(img, n_slices=5)

            # Get normalization function for this series
            norm_fn = norm_fn_factory(series)

            # Evaluate on center slice (index 2)
            center = series[2]

            # Normalize
            center_norm = norm_fn(center)

            # Optionally blur
            if blur_level is not None:
                center_norm = apply_edge_blur(center_norm, blur_level)

            t = to_tensor(center_norm)
            with torch.no_grad():
                pred = model(t).argmax(1).item()

            correct += int(pred == ci)
            total += 1

    return correct / total if total > 0 else 0.0


def stability_score(model, device, transform, test_dir, norm_fn_factory):
    """Measure prediction stability across slices in a series.

    Returns fraction of series where all slices agree with center.
    """
    model.eval()
    stable, total = 0, 0

    def to_tensor(arr):
        rgb = np.stack([arr] * 3, axis=-1).astype(np.uint8)
        pil = Image.fromarray(rgb)
        return transform(pil).unsqueeze(0).to(device)

    for ci, cn in enumerate(CLASS_NAMES):
        cd = Path(test_dir) / cn
        if not cd.exists():
            continue
        for p in cd.glob("*.jpg"):
            img = np.array(Image.open(p).convert("L"))
            img = cv2.resize(img, (224, 224))

            series = simulate_series(img, n_slices=5)
            norm_fn = norm_fn_factory(series)

            preds = []
            for sl in series:
                sl_norm = norm_fn(sl)
                t = to_tensor(sl_norm)
                with torch.no_grad():
                    preds.append(model(t).argmax(1).item())

            # Stable if all predictions match center
            center_pred = preds[2]
            if all(p == center_pred for p in preds):
                stable += 1
            total += 1

    return stable / total if total > 0 else 0.0


# -- Main --------------------------------------------------------------------

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 70)
    print("PER-SERIES DICOM NORMALIZATION COMPARISON")
    print("=" * 70)

    ckpt_path = ROOT / "models" / "autoscanai_diverse_trained.pth"
    model = DiverseModel(4)
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model = model.to(device).eval()

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])

    test_dir = ROOT / "data" / "Testing"

    # Define norm method factories
    # Each returns a factory: series -> normalize_fn
    methods = {
        "none": lambda slices: norm_none,
        "histeq": lambda slices: norm_histeq,
        "series_p2p98": lambda slices: SeriesPercentileNormalizer(slices).normalize,
    }

    blur_levels = [None, "light", "medium", "heavy"]
    blur_names = ["normal", "blur_light", "blur_medium", "blur_heavy"]

    # Evaluate all combinations
    results = {}  # (method, blur) -> accuracy
    for mname, factory in methods.items():
        for bname, blevel in zip(blur_names, blur_levels):
            desc = f"{mname}/{bname}"
            print(f"  Evaluating {desc}...")
            acc = evaluate_method(model, device, transform, test_dir,
                                  factory, blevel, desc)
            results[(mname, bname)] = acc
            print(f"    acc = {acc:.1%}")

    # Stability
    print("\nMeasuring prediction stability across series...")
    stabilities = {}
    for mname, factory in methods.items():
        stab = stability_score(model, device, transform, test_dir, factory)
        stabilities[mname] = stab
        print(f"  {mname}: {stab:.1%} stable")

    # -- Visualisation --------------------------------------------------------
    out_dir = ROOT / "docs" / "dicom_pipeline"
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # 1. Accuracy comparison (grouped bar)
    ax = axes[0]
    x = np.arange(len(blur_names))
    w = 0.25
    method_names = list(methods.keys())
    colors = ["steelblue", "coral", "mediumseagreen"]

    for i, mname in enumerate(method_names):
        vals = [results[(mname, bn)] * 100 for bn in blur_names]
        bars = ax.bar(x + i * w, vals, w, label=mname, color=colors[i])
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                    f"{v:.1f}", ha="center", fontsize=7)

    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Accuracy by Normalization & Blur Level", fontweight="bold")
    ax.set_xticks(x + w)
    ax.set_xticklabels(blur_names, rotation=15)
    ax.legend()
    ax.set_ylim(0, 100)

    # 2. Stability comparison
    ax = axes[1]
    stab_vals = [stabilities[m] * 100 for m in method_names]
    bars = ax.bar(method_names, stab_vals, color=colors, edgecolor="black")
    ax.set_ylabel("Stability (%)")
    ax.set_title("Cross-Slice Prediction Stability", fontweight="bold")
    ax.set_ylim(0, 100)
    for bar, v in zip(bars, stab_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{v:.1f}%", ha="center", fontweight="bold")

    # 3. Summary
    ax = axes[2]
    ax.axis("off")
    txt = "SERIES NORMALIZATION SUMMARY\n" + "=" * 34 + "\n\n"
    for mname in method_names:
        txt += f"{mname}:\n"
        for bname in blur_names:
            acc = results[(mname, bname)]
            txt += f"  {bname:15s}: {acc:.1%}\n"
        txt += f"  stability      : {stabilities[mname]:.1%}\n\n"

    # Best method for blur robustness
    blur_avg = {}
    for mname in method_names:
        avg = np.mean([results[(mname, bn)] for bn in blur_names if "blur" in bn])
        blur_avg[mname] = avg

    best_method = max(blur_avg, key=blur_avg.get)
    txt += f"Best for blur: {best_method} ({blur_avg[best_method]:.1%} avg)\n"

    ax.text(0.05, 0.95, txt, transform=ax.transAxes, fontsize=9,
            va="top", fontfamily="monospace",
            bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.9))

    plt.suptitle("Per-Series DICOM Normalization Comparison",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    png_path = out_dir / "series_normalization_comparison.png"
    plt.savefig(png_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"\nPNG saved: {png_path}")


if __name__ == "__main__":
    main()
