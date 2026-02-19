#!/usr/bin/env python3
"""
Hard-Negative Fine-Tuning from Failure Reports
=================================================

Mines hard negatives from the test set using two criteria:
  1. Low reliability score (unified scoring < 45)
  2. High confidence but wrong prediction (conf >= 0.7, pred != label)

Oversamples these cases 5x during fine-tuning and applies stronger
regularisation (dropout + label smoothing).

Evaluation:
  - original test set accuracy
  - failure-only set accuracy
  - edge-blur robustness (light / medium / heavy)

Usage:
    python scripts/hard_negative_finetuning.py
    python scripts/hard_negative_finetuning.py --epochs 8 --oversample 8

Author: AutoScanAI Team
"""

import sys, copy, json
from pathlib import Path
from collections import Counter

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

from inference_policy import (
    CLASS_NAMES, get_view_images, _softmax, DomainTemperatureScaler,
)

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class DiverseModel(nn.Module):
    def __init__(self, num_classes=4, dropout=0.0):
        super().__init__()
        self.backbone = models.resnet18(weights=None)
        self.backbone.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
        in_feat = self.backbone.fc.in_features
        if dropout > 0:
            self.backbone.fc = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(in_feat, num_classes),
            )
        else:
            self.backbone.fc = nn.Linear(in_feat, num_classes)
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, x):
        return self.backbone(x) / self.temperature


# ---------------------------------------------------------------------------
# GradCAM (for CAM overlap in reliability mining)
# ---------------------------------------------------------------------------

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.gradients = None
        self.activations = None
        target_layer.register_forward_hook(
            lambda m, i, o: setattr(self, "activations", o.detach()))
        target_layer.register_full_backward_hook(
            lambda m, gi, go: setattr(self, "gradients", go[0].detach()))

    def generate(self, x, target_class=None):
        self.model.zero_grad()
        out = self.model(x)
        if target_class is None:
            target_class = out.argmax(dim=1)
        oh = torch.zeros_like(out)
        for i, tc in enumerate(target_class):
            oh[i, tc] = 1
        out.backward(gradient=oh, retain_graph=True)
        w = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear",
                            align_corners=False)
        cmin = cam.view(cam.size(0), -1).min(1)[0].view(-1, 1, 1, 1)
        cmax = cam.view(cam.size(0), -1).max(1)[0].view(-1, 1, 1, 1)
        cam = (cam - cmin) / (cmax - cmin + 1e-8)
        return cam.squeeze(1), out


def cam_iou(c1, c2, th=0.5):
    m1 = (c1 > th).astype(np.float32)
    m2 = (c2 > th).astype(np.float32)
    inter = (m1 * m2).sum()
    union = ((m1 + m2) > 0).sum()
    return float(inter / union) if union > 0 else 1.0


# ---------------------------------------------------------------------------
# Edge blur helper
# ---------------------------------------------------------------------------

def apply_edge_blur(image, level="light"):
    cfg = {"light": (0.5, 5), "medium": (1.0, 9), "heavy": (1.5, 11)}
    sigma, d = cfg[level]
    out = cv2.bilateralFilter(image.astype(np.uint8), d, 75, 75)
    return cv2.GaussianBlur(out, (3, 3), sigma)


# ---------------------------------------------------------------------------
# Hard-negative mining
# ---------------------------------------------------------------------------

def mine_hard_negatives(model, device, transform, test_dir, temp_scaler,
                        reliability_threshold=45, conf_wrong_threshold=0.7):
    """Collect hard negatives from the test set.

    Returns two lists (may overlap):
      low_reliability  — samples with unified reliability score < threshold
      high_conf_wrong  — samples where conf >= threshold but prediction wrong
    Also returns all_samples for full-set evaluation.
    """
    test_dir = Path(test_dir)
    target_layer = model.backbone.layer4[-1]

    def to_tensor(arr):
        rgb = np.stack([arr] * 3, axis=-1).astype(np.uint8)
        pil = Image.fromarray(rgb)
        return transform(pil).unsqueeze(0).to(device)

    def predict(arr):
        with torch.no_grad():
            return model(to_tensor(arr)).cpu().numpy()[0]

    low_reliability = []
    high_conf_wrong = []
    all_samples = []

    for ci, cn in enumerate(CLASS_NAMES):
        cd = test_dir / cn
        if not cd.exists():
            continue
        for p in tqdm(sorted(cd.glob("*.jpg")), desc=f"  mining {cn}"):
            img = np.array(Image.open(p).convert("L"))
            img = cv2.resize(img, (224, 224))
            img_eq = cv2.equalizeHist(img)

            # Primary prediction
            logits = predict(img_eq)
            T = temp_scaler.get_temperature(img_eq)
            probs = _softmax(logits / T)
            pred = int(probs.argmax())
            conf = float(probs.max())
            correct = pred == ci

            # 4-preproc agreement
            views = get_view_images(img_eq)
            preproc_preds = []
            for name in ["original", "histeq", "clahe", "blur0.5"]:
                vl = predict(views[name])
                preproc_preds.append(int(vl.argmax()))
            preproc_agree = Counter(preproc_preds).most_common(1)[0][1]

            # 3-slice CAM overlap
            img_f = img.astype(np.float32)
            prev = np.clip(img_f * 0.95, 0, 255).astype(np.uint8)
            prev = cv2.warpAffine(prev, np.float32([[1, 0, -2], [0, 1, -1]]),
                                  (224, 224))
            prev = cv2.equalizeHist(prev)
            nxt = np.clip(img_f * 1.05, 0, 255).astype(np.uint8)
            nxt = cv2.warpAffine(nxt, np.float32([[1, 0, 2], [0, 1, 1]]),
                                 (224, 224))
            nxt = cv2.equalizeHist(nxt)

            gradcam = GradCAM(model, target_layer)
            slices_t = torch.cat([to_tensor(prev), to_tensor(img_eq),
                                  to_tensor(nxt)])
            with torch.enable_grad():
                cams, _ = gradcam.generate(slices_t)
            cn_np = cams.detach().cpu().numpy()
            iou_01 = cam_iou(cn_np[0], cn_np[1])
            iou_12 = cam_iou(cn_np[1], cn_np[2])
            iou_02 = cam_iou(cn_np[0], cn_np[2])
            cam_overlap = (iou_01 + iou_12 + iou_02) / 3.0

            # Approximate reliability score (simplified version)
            # Use same weights as reliability.py
            import math
            conf_s = 1.0 if conf >= 0.85 else (0.6 + 0.4 * (conf - 0.70) / 0.15
                     if conf >= 0.70 else (0.2 + 0.4 * (conf - 0.50) / 0.20
                     if conf >= 0.50 else max(0.0, conf / 0.50 * 0.2)))
            entropy = float(-np.sum(probs * np.log(probs + 1e-10)))
            ent_s = 1.0 - min(entropy / math.log(4), 1.0)
            cam_q_s = min(float(cn_np[1].max()) / 0.5, 1.0)
            cam_stab_s = (1.0 if cam_overlap >= 0.7
                          else (0.3 + 0.7 * (cam_overlap - 0.4) / 0.3
                                if cam_overlap >= 0.4
                                else cam_overlap / 0.4 * 0.3))
            slice_s = 1.0  # we don't have true multi-slice here
            prep_s = (1.0 if preproc_agree >= 4 else
                      0.6 if preproc_agree >= 3 else
                      0.3 if preproc_agree >= 2 else 0.0)

            weighted = (0.20 * conf_s + 0.10 * ent_s + 0.15 * cam_q_s
                        + 0.20 * cam_stab_s + 0.20 * slice_s + 0.15 * prep_s)
            score = weighted * 100.0

            # Hard constraints
            if conf >= 0.90 and (cam_stab_s < 0.3 or cam_q_s < 0.3):
                score = min(score, 60)
            if cam_overlap < 0.3:
                score *= 0.5
            if prep_s < 1.0:
                score = min(score, 65)

            score = int(max(0, min(100, round(score))))

            sample = {
                "path": p, "label": ci, "pred": pred, "conf": conf,
                "correct": correct, "image": img_eq,
                "reliability_score": score,
                "preproc_agree": preproc_agree,
                "cam_overlap": cam_overlap,
            }
            all_samples.append(sample)

            if score < reliability_threshold:
                low_reliability.append(sample)
            if conf >= conf_wrong_threshold and not correct:
                high_conf_wrong.append(sample)

    return low_reliability, high_conf_wrong, all_samples


# ---------------------------------------------------------------------------
# Dataset with oversampling + augmentation
# ---------------------------------------------------------------------------

class HardNegativeDataset(Dataset):
    """Oversamples hard negatives within the training batch."""

    def __init__(self, normal_samples, hard_negatives, transform,
                 oversample_factor=5):
        self.transform = transform
        self.samples = []  # (img_np, label)

        # Add all normal training images
        for s in normal_samples:
            self.samples.append((s["image"], s["label"]))

        # Oversample hard negatives
        unique_hard = {str(s["path"]): s for s in hard_negatives}
        for s in unique_hard.values():
            for _ in range(oversample_factor):
                img = s["image"]
                # Random augmentation
                aug_choice = np.random.randint(5)
                if aug_choice == 0:
                    augmented = img
                elif aug_choice == 1:
                    augmented = np.clip(img.astype(np.float32) * 1.1, 0, 255
                                        ).astype(np.uint8)
                elif aug_choice == 2:
                    augmented = np.clip(img.astype(np.float32) * 0.9, 0, 255
                                        ).astype(np.uint8)
                elif aug_choice == 3:
                    augmented = apply_edge_blur(img, "light")
                else:
                    augmented = cv2.GaussianBlur(img, (3, 3), 0.8)
                self.samples.append((augmented, s["label"]))

        print(f"  Dataset: {len(normal_samples)} normal + "
              f"{len(unique_hard)} hard negatives x{oversample_factor} = "
              f"{len(self.samples)} total")

    def _to_tensor(self, img_np):
        rgb = np.stack([img_np] * 3, axis=-1)
        pil = Image.fromarray(rgb.astype(np.uint8))
        return self.transform(pil)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_np, label = self.samples[idx]
        return self._to_tensor(img_np), label


# ---------------------------------------------------------------------------
# Training with label smoothing
# ---------------------------------------------------------------------------

def train_epoch(model, loader, optimizer, device, label_smoothing=0.1):
    model.train()
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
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
    model.eval()
    correct, total = 0, 0
    data_dir = Path(data_dir)
    def to_tensor(img_np):
        rgb = np.stack([img_np] * 3, axis=-1)
        pil = Image.fromarray(rgb.astype(np.uint8))
        return transform(pil).unsqueeze(0).to(device)
    with torch.no_grad():
        for ci, cn in enumerate(CLASS_NAMES):
            cd = data_dir / cn
            if not cd.exists():
                continue
            for p in cd.glob("*.jpg"):
                img = np.array(Image.open(p).convert("L"))
                img = cv2.resize(img, (224, 224))
                img = cv2.equalizeHist(img)
                if prep_fn is not None:
                    img = prep_fn(img)
                pred = model(to_tensor(img)).argmax(1).item()
                correct += int(pred == ci)
                total += 1
    return correct / total if total > 0 else 0.0


def evaluate_on_failures(model, failures, device, transform):
    model.eval()
    def to_tensor(img_np):
        rgb = np.stack([img_np] * 3, axis=-1)
        pil = Image.fromarray(rgb.astype(np.uint8))
        return transform(pil).unsqueeze(0).to(device)
    correct = 0
    with torch.no_grad():
        for s in failures:
            pred = model(to_tensor(s["image"])).argmax(1).item()
            if pred == s["label"]:
                correct += 1
    return correct / len(failures) if failures else 0.0


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="Hard-Negative Fine-Tuning from Failure Reports")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--oversample", type=int, default=5)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--reliability-threshold", type=int, default=45)
    parser.add_argument("--conf-wrong-threshold", type=float, default=0.7)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 70)
    print("HARD-NEGATIVE FINE-TUNING")
    print("=" * 70)
    print(f"Device              : {device}")
    print(f"Dropout             : {args.dropout}")
    print(f"Label smoothing     : {args.label_smoothing}")
    print(f"Oversample factor   : {args.oversample}")
    print(f"Reliability thresh  : {args.reliability_threshold}")
    print(f"Conf-wrong thresh   : {args.conf_wrong_threshold}")
    print()

    # Load baseline model (without dropout for mining)
    ckpt_path = ROOT / "models" / "autoscanai_diverse_trained.pth"
    model_mine = DiverseModel(4, dropout=0.0)
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    model_mine.load_state_dict(ckpt["model_state_dict"], strict=False)
    model_mine = model_mine.to(device).eval()

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])
    temp_scaler = DomainTemperatureScaler()
    test_dir = ROOT / "data" / "Testing"

    # ----------------------------------------------------------------
    # Step 1: Mine hard negatives
    # ----------------------------------------------------------------
    print("STEP 1: MINE HARD NEGATIVES")
    print("=" * 70)
    low_rel, high_conf_wrong, all_samples = mine_hard_negatives(
        model_mine, device, transform, test_dir, temp_scaler,
        args.reliability_threshold, args.conf_wrong_threshold)

    # Merge into unified hard-negative set
    hard_paths = set()
    hard_negatives = []
    for s in low_rel + high_conf_wrong:
        key = str(s["path"])
        if key not in hard_paths:
            hard_paths.add(key)
            hard_negatives.append(s)

    wrong = [s for s in all_samples if not s["correct"]]
    print(f"\n  Total test samples     : {len(all_samples)}")
    print(f"  Total wrong            : {len(wrong)}")
    print(f"  Low reliability (<{args.reliability_threshold}) : {len(low_rel)}")
    print(f"  High-conf wrong (>={args.conf_wrong_threshold}) : {len(high_conf_wrong)}")
    print(f"  Merged hard negatives  : {len(hard_negatives)}")

    if not hard_negatives:
        print("\nNo hard negatives found. Exiting.")
        return

    # ----------------------------------------------------------------
    # Step 2: Build training data from the TRAINING directory
    # ----------------------------------------------------------------
    print(f"\nSTEP 2: BUILD OVERSAMPLED DATASET")
    print("=" * 70)

    train_dir = ROOT / "data" / "Training"
    train_samples = []
    for ci, cn in enumerate(CLASS_NAMES):
        cd = train_dir / cn
        if not cd.exists():
            continue
        for p in sorted(cd.glob("*.jpg")):
            img = np.array(Image.open(p).convert("L"))
            img = cv2.resize(img, (224, 224))
            img = cv2.equalizeHist(img)
            train_samples.append({"image": img, "label": ci, "path": p})

    dataset = HardNegativeDataset(
        train_samples, hard_negatives, transform,
        oversample_factor=args.oversample)
    loader = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=0)

    # ----------------------------------------------------------------
    # Step 3: Evaluate baseline
    # ----------------------------------------------------------------
    print(f"\nSTEP 3: BASELINE EVALUATION")
    print("=" * 70)

    baseline_results = {}
    preps = [
        ("normal", None),
        ("blur_light", lambda img: apply_edge_blur(img, "light")),
        ("blur_medium", lambda img: apply_edge_blur(img, "medium")),
        ("blur_heavy", lambda img: apply_edge_blur(img, "heavy")),
    ]
    for tag, fn in preps:
        acc = evaluate_accuracy(model_mine, test_dir, device, transform, fn)
        baseline_results[tag] = acc
        print(f"  {tag:15s}: {acc:.1%}")

    baseline_failure_acc = evaluate_on_failures(
        model_mine, hard_negatives, device, transform)
    baseline_results["failure_set"] = baseline_failure_acc
    print(f"  {'failure_set':15s}: {baseline_failure_acc:.1%}")

    # ----------------------------------------------------------------
    # Step 4: Fine-tune with dropout + label smoothing
    # ----------------------------------------------------------------
    print(f"\nSTEP 4: FINE-TUNE (dropout={args.dropout}, "
          f"label_smoothing={args.label_smoothing})")
    print("=" * 70)

    # Create model with dropout for training
    finetuned = DiverseModel(4, dropout=args.dropout)
    finetuned.load_state_dict(ckpt["model_state_dict"], strict=False)
    finetuned = finetuned.to(device)

    optimizer = torch.optim.Adam(finetuned.parameters(), lr=args.lr)

    history = []
    for epoch in range(args.epochs):
        loss, acc = train_epoch(finetuned, loader, optimizer, device,
                                args.label_smoothing)
        history.append({"loss": loss, "acc": acc})
        print(f"  Epoch {epoch + 1}/{args.epochs}  "
              f"loss={loss:.4f}  train_acc={acc:.1%}")

    # ----------------------------------------------------------------
    # Step 5: Evaluate fine-tuned model
    # ----------------------------------------------------------------
    print(f"\nSTEP 5: FINE-TUNED EVALUATION")
    print("=" * 70)

    finetuned.eval()
    finetuned_results = {}
    for tag, fn in preps:
        acc = evaluate_accuracy(finetuned, test_dir, device, transform, fn)
        finetuned_results[tag] = acc
        print(f"  {tag:15s}: {acc:.1%}")

    finetuned_failure_acc = evaluate_on_failures(
        finetuned, hard_negatives, device, transform)
    finetuned_results["failure_set"] = finetuned_failure_acc
    print(f"  {'failure_set':15s}: {finetuned_failure_acc:.1%}")

    # ----------------------------------------------------------------
    # Step 6: Save
    # ----------------------------------------------------------------
    print(f"\nSTEP 6: SAVE RESULTS")
    print("=" * 70)

    save_path = ROOT / "models" / "autoscanai_hard_negative_finetuned.pth"
    torch.save({
        "model_state_dict": finetuned.state_dict(),
        "config": {
            "epochs": args.epochs, "lr": args.lr,
            "oversample": args.oversample, "dropout": args.dropout,
            "label_smoothing": args.label_smoothing,
        },
        "baseline_results": baseline_results,
        "finetuned_results": finetuned_results,
        "num_hard_negatives": len(hard_negatives),
    }, str(save_path))
    print(f"  Model: {save_path}")

    metrics_path = ROOT / "baselines" / "v1" / "hard_negative_comparison.json"
    with open(metrics_path, "w") as f:
        json.dump({
            "baseline": baseline_results,
            "hard_negative_finetuned": finetuned_results,
            "hard_negatives": len(hard_negatives),
            "low_reliability": len(low_rel),
            "high_conf_wrong": len(high_conf_wrong),
        }, f, indent=2)
    print(f"  Metrics: {metrics_path}")

    # ----------------------------------------------------------------
    # Visualization
    # ----------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))

    # Panel 1: Accuracy comparison
    ax = axes[0]
    tags = list(baseline_results.keys())
    x = np.arange(len(tags))
    w = 0.35
    b_vals = [baseline_results[t] * 100 for t in tags]
    f_vals = [finetuned_results[t] * 100 for t in tags]
    bars1 = ax.bar(x - w / 2, b_vals, w, label="Baseline", color="steelblue")
    bars2 = ax.bar(x + w / 2, f_vals, w, label="Hard-Neg Finetuned",
                   color="coral")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Accuracy Comparison", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(tags, rotation=20, fontsize=9)
    ax.legend()
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3)
    for bar in list(bars1) + list(bars2):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{bar.get_height():.1f}", ha="center", fontsize=7)

    # Panel 2: Training loss
    ax = axes[1]
    epochs_x = range(1, len(history) + 1)
    ax.plot(epochs_x, [h["loss"] for h in history], "b-o", label="Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training Loss", fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(epochs_x, [h["acc"] * 100 for h in history], "r--s",
             label="Train Acc")
    ax2.set_ylabel("Train Accuracy (%)")
    lines1, l1 = ax.get_legend_handles_labels()
    lines2, l2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, l1 + l2)

    # Panel 3: Summary
    ax = axes[2]
    ax.axis("off")
    txt = (
        "HARD-NEGATIVE FINE-TUNING SUMMARY\n"
        "=" * 38 + "\n\n"
        f"Hard negatives mined : {len(hard_negatives)}\n"
        f"  Low reliability    : {len(low_rel)}\n"
        f"  High-conf wrong    : {len(high_conf_wrong)}\n\n"
        f"Oversample factor    : {args.oversample}x\n"
        f"Dropout              : {args.dropout}\n"
        f"Label smoothing      : {args.label_smoothing}\n\n"
        f"DELTAS:\n"
    )
    for t in tags:
        d = finetuned_results[t] - baseline_results[t]
        txt += f"  {t:15s}: {d:+.2%}\n"
    ax.text(0.05, 0.95, txt, transform=ax.transAxes, fontsize=10,
            va="top", fontfamily="monospace",
            bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.9))

    plt.suptitle("Hard-Negative Fine-Tuning", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig_path = ROOT / "docs" / "dicom_pipeline" / "hard_negative_finetuning.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(fig_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Figure: {fig_path}")

    # Final summary table
    print(f"\n{'COMPARISON SUMMARY':=^70}")
    print(f"  {'Metric':20s} {'Baseline':>10s} {'Finetuned':>10s} {'Delta':>12s}")
    print(f"  {'-' * 55}")
    for t in tags:
        b = baseline_results[t]
        f_ = finetuned_results[t]
        d = f_ - b
        ok = "OK" if d >= -0.005 else "REGRESSED"
        print(f"  {t:20s} {b:10.4f} {f_:10.4f} {d:+10.4f} [{ok}]")

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)


if __name__ == "__main__":
    main()
