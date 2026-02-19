#!/usr/bin/env python3
"""
CAM-Guided Feature Suppression Training
=========================================

For each training image, compute GradCAM using the baseline model, then
mask out non-CAM regions with probability p.  The model must learn to
succeed even when background cues are removed — only the diagnostically
relevant regions (as identified by GradCAM) are kept.

Pipeline:
  1. Pre-compute GradCAM masks for every training image (baseline model).
  2. Build a dataset that, with probability p, replaces each image with
     its CAM-masked version (non-CAM pixels set to mean background).
  3. Fine-tune for N epochs at low LR.
  4. Evaluate: accuracy, CAM compactness, brain masking test, edge blur
     robustness.  Compare baseline vs CAM-suppressed model.

Metrics reported:
  - accuracy (normal test set)
  - CAM compactness (CAM area / brain area — lower = more compact)
  - brain masking test (skull-only confidence should be low)
  - edge blur robustness (accuracy under light/medium/heavy blur)

Usage:
    python scripts/cam_feature_suppression.py
    python scripts/cam_feature_suppression.py --suppress-prob 0.5 --epochs 8
    python scripts/cam_feature_suppression.py --cam-threshold 0.4

Author: AutoScanAI Team
"""

import sys, copy, json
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

from brain_mask import extract_brain_mask

CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]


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
# GradCAM
# ---------------------------------------------------------------------------

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.gradients = None
        self.activations = None
        target_layer.register_forward_hook(self._fwd)
        target_layer.register_full_backward_hook(self._bwd)

    def _fwd(self, module, inp, out):
        self.activations = out

    def _bwd(self, module, grad_in, grad_out):
        self.gradients = grad_out[0]

    def generate(self, x, target_class=None):
        self.model.zero_grad()
        out = self.model(x)
        if target_class is None:
            target_class = out.argmax(dim=1)
        one_hot = torch.zeros_like(out)
        for i, tc in enumerate(target_class):
            one_hot[i, tc] = 1
        out.backward(gradient=one_hot, retain_graph=True)
        w = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear",
                            align_corners=False)
        cmin = cam.view(cam.size(0), -1).min(1)[0].view(-1, 1, 1, 1)
        cmax = cam.view(cam.size(0), -1).max(1)[0].view(-1, 1, 1, 1)
        cam = (cam - cmin) / (cmax - cmin + 1e-8)
        return cam.squeeze(1), out


# ---------------------------------------------------------------------------
# Feature suppression helpers
# ---------------------------------------------------------------------------

def create_cam_mask(cam_np, threshold=0.3):
    """Binary mask from CAM: True = diagnostically relevant (keep)."""
    return cam_np > threshold


def suppress_non_cam_regions(image_np, cam_mask, fill_value=None):
    """Zero out (or fill with mean) pixels outside the CAM mask.

    Args:
        image_np: Grayscale image (H, W), uint8.
        cam_mask: Boolean mask (H, W), True = keep.
        fill_value: Value for suppressed pixels. None → image mean.

    Returns:
        Suppressed image (H, W), uint8.
    """
    if fill_value is None:
        fill_value = int(image_np.mean())
    result = np.full_like(image_np, fill_value)
    result[cam_mask] = image_np[cam_mask]
    return result


def compute_cam_compactness(cam_np, brain_mask, cam_threshold=0.3):
    """CAM compactness = CAM area / brain area.  Lower = more compact."""
    cam_area = (cam_np > cam_threshold).sum()
    brain_area = brain_mask.sum()
    if brain_area == 0:
        return 1.0
    return float(cam_area / brain_area)


# ---------------------------------------------------------------------------
# Edge blur (same as cam_constrained_blur_training.py)
# ---------------------------------------------------------------------------

def apply_edge_blur(image, level="light"):
    cfg = {"light": (0.5, 5), "medium": (1.0, 9), "heavy": (1.5, 11)}
    sigma, d = cfg[level]
    out = cv2.bilateralFilter(image.astype(np.uint8), d, 75, 75)
    return cv2.GaussianBlur(out, (3, 3), sigma)


# ---------------------------------------------------------------------------
# Dataset with CAM-guided feature suppression
# ---------------------------------------------------------------------------

class CAMSuppressedDataset(Dataset):
    """Training set with CAM-guided feature suppression.

    Pre-computes GradCAM masks using the baseline model, then stores
    both the original and (with probability `suppress_prob`) the
    CAM-suppressed version of each training image.
    """

    def __init__(self, data_dir, model, device, transform,
                 suppress_prob=0.4, cam_threshold=0.3,
                 batch_size_cam=32):
        self.transform = transform
        self.samples = []       # (img_np, label)
        self.device = device
        self.cam_threshold = cam_threshold

        data_dir = Path(data_dir)
        rng = np.random.RandomState(42)

        model.eval()
        target_layer = model.backbone.layer4[-1]

        # Collect all images first
        all_images = []  # (img_eq, label, path)
        for cls_idx, cls_name in enumerate(CLASS_NAMES):
            cls_dir = data_dir / cls_name
            if not cls_dir.exists():
                continue
            for p in sorted(cls_dir.glob("*.jpg")):
                img = np.array(Image.open(p).convert("L"))
                img = cv2.resize(img, (224, 224))
                img_eq = cv2.equalizeHist(img)
                all_images.append((img_eq, cls_idx))

        print(f"  Loaded {len(all_images)} training images")

        # Pre-compute CAM masks in batches for efficiency
        suppressed_count = 0
        total_suppression_attempts = 0

        for start in tqdm(range(0, len(all_images), batch_size_cam),
                          desc="  Computing CAM masks"):
            batch_imgs = all_images[start:start + batch_size_cam]
            tensors = []
            for img_eq, _ in batch_imgs:
                tensors.append(self._to_tensor(img_eq))
            batch_t = torch.stack(tensors).to(device)

            gradcam = GradCAM(model, target_layer)
            with torch.enable_grad():
                cams, _ = gradcam.generate(batch_t)
            cams_np = cams.detach().cpu().numpy()

            for i, (img_eq, label) in enumerate(batch_imgs):
                # Always keep original
                self.samples.append((img_eq, label))

                # With probability p, add suppressed version
                if rng.random() < suppress_prob:
                    total_suppression_attempts += 1
                    cam_mask = create_cam_mask(cams_np[i], cam_threshold)
                    suppressed = suppress_non_cam_regions(img_eq, cam_mask)
                    self.samples.append((suppressed, label))
                    suppressed_count += 1

        print(f"  CAM suppression: {suppressed_count} suppressed images added "
              f"out of {total_suppression_attempts} attempts")
        print(f"  Total training samples: {len(self.samples)} "
              f"({len(all_images)} original + {suppressed_count} suppressed)")

    def _to_tensor(self, img_np):
        img_rgb = np.stack([img_np] * 3, axis=-1)
        pil = Image.fromarray(img_rgb.astype(np.uint8))
        return self.transform(pil)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_np, label = self.samples[idx]
        return self._to_tensor(img_np), label


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_epoch(model, loader, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = F.cross_entropy(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * labels.size(0)
        correct += logits.argmax(1).eq(labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def evaluate_accuracy(model, data_dir, device, transform, prep_fn=None):
    """Evaluate accuracy on a test directory."""
    model.eval()
    correct, total = 0, 0
    data_dir = Path(data_dir)

    def to_tensor(img_np):
        img_rgb = np.stack([img_np] * 3, axis=-1)
        pil = Image.fromarray(img_rgb.astype(np.uint8))
        return transform(pil).unsqueeze(0).to(device)

    with torch.no_grad():
        for cls_idx, cls_name in enumerate(CLASS_NAMES):
            cls_dir = data_dir / cls_name
            if not cls_dir.exists():
                continue
            for p in cls_dir.glob("*.jpg"):
                img = np.array(Image.open(p).convert("L"))
                img = cv2.resize(img, (224, 224))
                img = cv2.equalizeHist(img)
                if prep_fn is not None:
                    img = prep_fn(img)
                pred = model(to_tensor(img)).argmax(1).item()
                correct += int(pred == cls_idx)
                total += 1
    return correct / total if total > 0 else 0.0


def evaluate_cam_compactness(model, data_dir, device, transform,
                             cam_threshold=0.3, max_samples=200):
    """Compute average CAM compactness across a sample of the test set."""
    model.eval()
    target_layer = model.backbone.layer4[-1]
    data_dir = Path(data_dir)

    def to_tensor(img_np):
        img_rgb = np.stack([img_np] * 3, axis=-1)
        pil = Image.fromarray(img_rgb.astype(np.uint8))
        return transform(pil).unsqueeze(0).to(device)

    compactness_values = []
    samples_seen = 0

    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        cls_dir = data_dir / cls_name
        if not cls_dir.exists():
            continue
        paths = sorted(cls_dir.glob("*.jpg"))
        per_class_limit = max_samples // 4
        for p in paths[:per_class_limit]:
            img = np.array(Image.open(p).convert("L"))
            img = cv2.resize(img, (224, 224))
            img_eq = cv2.equalizeHist(img)

            # GradCAM
            gradcam = GradCAM(model, target_layer)
            tensor = to_tensor(img_eq)
            with torch.enable_grad():
                cam, _ = gradcam.generate(tensor)
            cam_np = cam.detach().cpu().numpy()[0]

            # Brain mask
            brain_mask = extract_brain_mask(img_eq, method="otsu")
            if brain_mask.shape != (224, 224):
                from skimage.transform import resize as sk_resize
                brain_mask = sk_resize(brain_mask, (224, 224)) > 0.5

            c = compute_cam_compactness(cam_np, brain_mask, cam_threshold)
            compactness_values.append(c)
            samples_seen += 1

    return {
        "mean_compactness": float(np.mean(compactness_values)),
        "median_compactness": float(np.median(compactness_values)),
        "std_compactness": float(np.std(compactness_values)),
        "samples": samples_seen,
    }


def evaluate_brain_masking(model, data_dir, device, transform,
                           threshold=0.4, max_samples=200):
    """Brain masking test: skull-only images should have low confidence."""
    model.eval()
    data_dir = Path(data_dir)

    def to_tensor(img_np):
        img_rgb = np.stack([img_np] * 3, axis=-1)
        pil = Image.fromarray(img_rgb.astype(np.uint8))
        return transform(pil).unsqueeze(0).to(device)

    skull_confs = []
    orig_confs = []
    passed = 0
    total = 0

    with torch.no_grad():
        for cls_idx, cls_name in enumerate(CLASS_NAMES):
            cls_dir = data_dir / cls_name
            if not cls_dir.exists():
                continue
            paths = sorted(cls_dir.glob("*.jpg"))
            per_class_limit = max_samples // 4
            for p in paths[:per_class_limit]:
                img = np.array(Image.open(p).convert("L"))
                img = cv2.resize(img, (224, 224))
                img_eq = cv2.equalizeHist(img)

                # Brain mask
                brain_mask = extract_brain_mask(img, method="otsu")
                if brain_mask.shape != (224, 224):
                    from skimage.transform import resize as sk_resize
                    brain_mask = sk_resize(brain_mask, (224, 224)) > 0.5

                # Skull-only: zero out brain region
                skull_only = img_eq.copy()
                skull_only[brain_mask] = 0
                skull_only = cv2.equalizeHist(skull_only)

                # Confidence on original
                logits_orig = model(to_tensor(img_eq))
                probs_orig = F.softmax(logits_orig, dim=1)
                conf_orig = probs_orig.max().item()

                # Confidence on skull-only
                logits_skull = model(to_tensor(skull_only))
                probs_skull = F.softmax(logits_skull, dim=1)
                conf_skull = probs_skull.max().item()

                skull_confs.append(conf_skull)
                orig_confs.append(conf_orig)
                if conf_skull < threshold:
                    passed += 1
                total += 1

    return {
        "pass_rate": passed / total if total > 0 else 0.0,
        "avg_skull_conf": float(np.mean(skull_confs)),
        "avg_orig_conf": float(np.mean(orig_confs)),
        "samples": total,
    }


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def create_comparison_figure(baseline_results, suppressed_results,
                             history, config, output_path):
    """Create a 2x3 comparison figure."""
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))

    # Panel 1: Accuracy comparison (normal + blur levels)
    ax = axes[0, 0]
    tags = ["normal", "blur_light", "blur_medium", "blur_heavy"]
    x = np.arange(len(tags))
    w = 0.35
    b_vals = [baseline_results["accuracy"][t] * 100 for t in tags]
    s_vals = [suppressed_results["accuracy"][t] * 100 for t in tags]
    bars1 = ax.bar(x - w / 2, b_vals, w, label="Baseline", color="steelblue")
    bars2 = ax.bar(x + w / 2, s_vals, w, label="CAM-Suppressed", color="coral")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Accuracy: Baseline vs CAM-Suppressed", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(tags, rotation=15)
    ax.legend()
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3)
    for bar in list(bars1) + list(bars2):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{bar.get_height():.1f}", ha="center", fontsize=8)

    # Panel 2: CAM compactness comparison
    ax = axes[0, 1]
    labels = ["Baseline", "CAM-Suppressed"]
    means = [baseline_results["cam_compactness"]["mean_compactness"],
             suppressed_results["cam_compactness"]["mean_compactness"]]
    stds = [baseline_results["cam_compactness"]["std_compactness"],
            suppressed_results["cam_compactness"]["std_compactness"]]
    colors = ["steelblue", "coral"]
    bars = ax.bar(labels, means, yerr=stds, capsize=5, color=colors)
    ax.set_ylabel("CAM Compactness (lower = more focused)")
    ax.set_title("CAM Compactness", fontweight="bold")
    ax.grid(True, alpha=0.3)
    for bar, m in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{m:.3f}", ha="center", fontsize=10, fontweight="bold")

    # Panel 3: Brain masking test
    ax = axes[0, 2]
    bmt_base = baseline_results["brain_masking"]
    bmt_supp = suppressed_results["brain_masking"]
    metrics = ["pass_rate", "avg_skull_conf"]
    metric_labels = ["Pass Rate", "Avg Skull Conf"]
    x2 = np.arange(len(metrics))
    vals_b = [bmt_base["pass_rate"], bmt_base["avg_skull_conf"]]
    vals_s = [bmt_supp["pass_rate"], bmt_supp["avg_skull_conf"]]
    bars1 = ax.bar(x2 - w / 2, vals_b, w, label="Baseline", color="steelblue")
    bars2 = ax.bar(x2 + w / 2, vals_s, w, label="CAM-Suppressed", color="coral")
    ax.set_xticks(x2)
    ax.set_xticklabels(metric_labels)
    ax.set_title("Brain Masking Test", fontweight="bold")
    ax.legend()
    ax.set_ylim(0, 1.1)
    ax.grid(True, alpha=0.3)
    for bar in list(bars1) + list(bars2):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{bar.get_height():.3f}", ha="center", fontsize=8)

    # Panel 4: Training loss curve
    ax = axes[1, 0]
    epochs_x = range(1, len(history) + 1)
    ax.plot(epochs_x, [h["loss"] for h in history], "b-o", label="Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training Loss", fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax2_twin = ax.twinx()
    ax2_twin.plot(epochs_x, [h["acc"] * 100 for h in history],
                  "r--s", label="Train Acc")
    ax2_twin.set_ylabel("Train Accuracy (%)")
    lines1, lab1 = ax.get_legend_handles_labels()
    lines2, lab2 = ax2_twin.get_legend_handles_labels()
    ax.legend(lines1 + lines2, lab1 + lab2, loc="center right")

    # Panel 5: Edge blur robustness score
    ax = axes[1, 1]
    blur_tags = ["blur_light", "blur_medium", "blur_heavy"]
    base_blur_accs = [baseline_results["accuracy"][t] for t in blur_tags]
    supp_blur_accs = [suppressed_results["accuracy"][t] for t in blur_tags]
    base_avg = np.mean(base_blur_accs) * 100
    supp_avg = np.mean(supp_blur_accs) * 100
    bars = ax.bar(["Baseline", "CAM-Suppressed"], [base_avg, supp_avg],
                  color=["steelblue", "coral"])
    ax.set_ylabel("Avg Blur Accuracy (%)")
    ax.set_title("Edge Blur Robustness\n(avg across 3 levels)", fontweight="bold")
    ax.grid(True, alpha=0.3)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f"{bar.get_height():.1f}", ha="center", fontsize=11,
                fontweight="bold")

    # Panel 6: Summary text
    ax = axes[1, 2]
    ax.axis("off")
    normal_delta = (suppressed_results["accuracy"]["normal"]
                    - baseline_results["accuracy"]["normal"])
    compact_delta = (suppressed_results["cam_compactness"]["mean_compactness"]
                     - baseline_results["cam_compactness"]["mean_compactness"])
    skull_delta = (suppressed_results["brain_masking"]["avg_skull_conf"]
                   - baseline_results["brain_masking"]["avg_skull_conf"])
    blur_delta = supp_avg - base_avg

    txt = (
        "CAM FEATURE SUPPRESSION SUMMARY\n"
        "=" * 36 + "\n\n"
        f"Suppress prob : {config['suppress_prob']}\n"
        f"CAM threshold : {config['cam_threshold']}\n"
        f"Epochs        : {config['epochs']}\n"
        f"Learning rate : {config['lr']}\n\n"
        f"DELTAS (suppressed - baseline):\n"
        f"  Accuracy (normal) : {normal_delta:+.2%}\n"
        f"  Avg blur accuracy : {blur_delta:+.1f} pp\n"
        f"  CAM compactness   : {compact_delta:+.4f}\n"
        f"  Skull confidence  : {skull_delta:+.4f}\n\n"
    )

    # Determine improvement flags
    improvements = []
    if compact_delta < -0.01:
        improvements.append("More compact CAMs")
    if skull_delta < -0.01:
        improvements.append("Lower skull reliance")
    if blur_delta > 0.5:
        improvements.append("Better blur robustness")
    if normal_delta > -0.005:
        improvements.append("Accuracy maintained")

    if improvements:
        txt += "IMPROVEMENTS:\n"
        for imp in improvements:
            txt += f"  + {imp}\n"
    else:
        txt += "No clear improvements.\n"

    ax.text(0.05, 0.95, txt, transform=ax.transAxes, fontsize=10.5,
            va="top", fontfamily="monospace",
            bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.9))

    plt.suptitle("CAM-Guided Feature Suppression Training",
                 fontsize=15, fontweight="bold")
    plt.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Figure saved: {output_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="CAM-Guided Feature Suppression Training")
    parser.add_argument("--suppress-prob", type=float, default=0.4,
                        help="Probability of adding a CAM-suppressed copy")
    parser.add_argument("--cam-threshold", type=float, default=0.3,
                        help="CAM threshold for defining 'important' regions")
    parser.add_argument("--epochs", type=int, default=8,
                        help="Number of fine-tuning epochs")
    parser.add_argument("--lr", type=float, default=1e-5,
                        help="Learning rate")
    parser.add_argument("--batch-size", type=int, default=32,
                        help="Batch size")
    parser.add_argument("--model", type=str, default=None,
                        help="Baseline model checkpoint")
    parser.add_argument("--eval-samples", type=int, default=200,
                        help="Max samples for compactness/masking eval")
    args = parser.parse_args()

    config = {
        "suppress_prob": args.suppress_prob,
        "cam_threshold": args.cam_threshold,
        "epochs": args.epochs,
        "lr": args.lr,
        "batch_size": args.batch_size,
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 70)
    print("CAM-GUIDED FEATURE SUPPRESSION TRAINING")
    print("=" * 70)
    print(f"Device          : {device}")
    print(f"Suppress prob   : {args.suppress_prob}")
    print(f"CAM threshold   : {args.cam_threshold}")
    print(f"Epochs          : {args.epochs}")
    print(f"Learning rate   : {args.lr}")
    print()

    # Load baseline model
    if args.model:
        ckpt_path = Path(args.model)
    else:
        ckpt_path = ROOT / "models" / "autoscanai_diverse_trained.pth"

    model = DiverseModel(4)
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model = model.to(device)
    print(f"Loaded baseline: {ckpt_path}")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])

    test_dir = ROOT / "data" / "Testing"
    train_dir = ROOT / "data" / "Training"

    # ------------------------------------------------------------------
    # 1. Evaluate baseline model
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("STEP 1: EVALUATE BASELINE MODEL")
    print("=" * 70)

    baseline_results = {"accuracy": {}, "cam_compactness": {},
                        "brain_masking": {}}

    # Accuracy (normal + blur)
    preps = [
        ("normal", None),
        ("blur_light", lambda img: apply_edge_blur(img, "light")),
        ("blur_medium", lambda img: apply_edge_blur(img, "medium")),
        ("blur_heavy", lambda img: apply_edge_blur(img, "heavy")),
    ]
    print("\n  Accuracy:")
    for tag, fn in preps:
        acc = evaluate_accuracy(model, test_dir, device, transform, fn)
        baseline_results["accuracy"][tag] = acc
        print(f"    {tag:15s}: {acc:.1%}")

    # CAM compactness
    print("\n  CAM compactness:")
    cc = evaluate_cam_compactness(model, test_dir, device, transform,
                                  args.cam_threshold, args.eval_samples)
    baseline_results["cam_compactness"] = cc
    print(f"    mean={cc['mean_compactness']:.4f}  "
          f"median={cc['median_compactness']:.4f}  "
          f"std={cc['std_compactness']:.4f}")

    # Brain masking test
    print("\n  Brain masking test:")
    bm = evaluate_brain_masking(model, test_dir, device, transform,
                                max_samples=args.eval_samples)
    baseline_results["brain_masking"] = bm
    print(f"    pass_rate={bm['pass_rate']:.1%}  "
          f"skull_conf={bm['avg_skull_conf']:.4f}  "
          f"orig_conf={bm['avg_orig_conf']:.4f}")

    # ------------------------------------------------------------------
    # 2. Build CAM-suppressed dataset & train
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("STEP 2: BUILD CAM-SUPPRESSED DATASET")
    print("=" * 70)

    baseline_frozen = copy.deepcopy(model)
    baseline_frozen.eval()

    dataset = CAMSuppressedDataset(
        train_dir, baseline_frozen, device, transform,
        suppress_prob=args.suppress_prob,
        cam_threshold=args.cam_threshold,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size,
                        shuffle=True, num_workers=0)

    print("\n" + "=" * 70)
    print("STEP 3: FINE-TUNE WITH CAM-SUPPRESSED DATA")
    print("=" * 70)

    finetuned = copy.deepcopy(model).to(device)
    optimizer = torch.optim.Adam(finetuned.parameters(), lr=args.lr)

    history = []
    for epoch in range(args.epochs):
        loss, acc = train_epoch(finetuned, loader, optimizer, device)
        history.append({"loss": loss, "acc": acc})
        print(f"  Epoch {epoch + 1}/{args.epochs}  "
              f"loss={loss:.4f}  train_acc={acc:.1%}")

    # ------------------------------------------------------------------
    # 3. Evaluate CAM-suppressed model
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("STEP 4: EVALUATE CAM-SUPPRESSED MODEL")
    print("=" * 70)

    finetuned.eval()
    suppressed_results = {"accuracy": {}, "cam_compactness": {},
                          "brain_masking": {}}

    print("\n  Accuracy:")
    for tag, fn in preps:
        acc = evaluate_accuracy(finetuned, test_dir, device, transform, fn)
        suppressed_results["accuracy"][tag] = acc
        print(f"    {tag:15s}: {acc:.1%}")

    print("\n  CAM compactness:")
    cc = evaluate_cam_compactness(finetuned, test_dir, device, transform,
                                   args.cam_threshold, args.eval_samples)
    suppressed_results["cam_compactness"] = cc
    print(f"    mean={cc['mean_compactness']:.4f}  "
          f"median={cc['median_compactness']:.4f}  "
          f"std={cc['std_compactness']:.4f}")

    print("\n  Brain masking test:")
    bm = evaluate_brain_masking(finetuned, test_dir, device, transform,
                                max_samples=args.eval_samples)
    suppressed_results["brain_masking"] = bm
    print(f"    pass_rate={bm['pass_rate']:.1%}  "
          f"skull_conf={bm['avg_skull_conf']:.4f}  "
          f"orig_conf={bm['avg_orig_conf']:.4f}")

    # ------------------------------------------------------------------
    # 4. Save model & results
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("STEP 5: SAVE RESULTS")
    print("=" * 70)

    save_path = ROOT / "models" / "autoscanai_cam_feature_suppressed.pth"
    torch.save({
        "model_state_dict": finetuned.state_dict(),
        "config": config,
        "baseline_results": baseline_results,
        "suppressed_results": suppressed_results,
        "history": history,
    }, str(save_path))
    print(f"  Model saved: {save_path}")

    # Save JSON metrics
    metrics_path = ROOT / "baselines" / "v1" / "cam_suppression_comparison.json"
    with open(metrics_path, "w") as f:
        json.dump({
            "config": config,
            "baseline": baseline_results,
            "cam_suppressed": suppressed_results,
        }, f, indent=2)
    print(f"  Metrics saved: {metrics_path}")

    # Create visualization
    fig_path = (ROOT / "docs" / "dicom_pipeline"
                / "cam_feature_suppression_results.png")
    create_comparison_figure(baseline_results, suppressed_results,
                             history, config, fig_path)

    # ------------------------------------------------------------------
    # 5. Summary
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("COMPARISON SUMMARY")
    print("=" * 70)

    def delta_str(cur, base, higher_better=True):
        d = cur - base
        arrow = "+" if d >= 0 else ""
        good = (d >= 0) if higher_better else (d <= 0)
        indicator = "OK" if good else "REGRESSED"
        return f"{arrow}{d:.4f} [{indicator}]"

    print(f"\n  {'Metric':30s} {'Baseline':>10s} {'Suppressed':>10s} {'Delta':>20s}")
    print(f"  {'-' * 75}")

    # Accuracy
    for tag in ["normal", "blur_light", "blur_medium", "blur_heavy"]:
        b = baseline_results["accuracy"][tag]
        s = suppressed_results["accuracy"][tag]
        print(f"  {f'accuracy_{tag}':30s} {b:10.4f} {s:10.4f} "
              f"{delta_str(s, b, True):>20s}")

    # Compactness
    b = baseline_results["cam_compactness"]["mean_compactness"]
    s = suppressed_results["cam_compactness"]["mean_compactness"]
    print(f"  {'cam_compactness':30s} {b:10.4f} {s:10.4f} "
          f"{delta_str(s, b, False):>20s}")

    # Brain masking
    b = baseline_results["brain_masking"]["pass_rate"]
    s = suppressed_results["brain_masking"]["pass_rate"]
    print(f"  {'brain_mask_pass_rate':30s} {b:10.4f} {s:10.4f} "
          f"{delta_str(s, b, True):>20s}")

    b = baseline_results["brain_masking"]["avg_skull_conf"]
    s = suppressed_results["brain_masking"]["avg_skull_conf"]
    print(f"  {'avg_skull_confidence':30s} {b:10.4f} {s:10.4f} "
          f"{delta_str(s, b, False):>20s}")

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)


if __name__ == "__main__":
    main()
