# src/eval_resnet50_crossdomain.py
"""
Evaluate the calibrated ResNet50-Maxwell model on ANY ImageFolder dataset
(e.g. Abouali clean / blurred / noisy / motion).

Usage examples:

  # 1) Abouali "Original" dataset
  python src/eval_resnet50_crossdomain.py \
    --data_root "/data/users/zaineb/projects/AutoScanAI2/AutoScanAI/data/abouali_brain_tumor/Original Datasets/Original Dataset" \
    --tag "abouali_original"

  # 2) Abouali blurred dataset
  python src/eval_resnet50_crossdomain.py \
    --data_root "/data/users/zaineb/projects/AutoScanAI2/AutoScanAI/data/abouali_brain_tumor/Challenging Datasets/Challenging Datasets/Blurred Dataset" \
    --tag "abouali_blurred"

  # 3) Abouali noisy dataset
  python src/eval_resnet50_crossdomain.py \
    --data_root ".../Noisy Dataset" \
    --tag "abouali_noisy"

Adjust the paths according to how your folders are structured.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.transforms as T
from torchvision.datasets import ImageFolder
from torchvision.models import resnet50

from calibration_utils import compute_ece

# ---------- Paths ----------
ROOT = Path("/data/users/zaineb/projects/AutoScanAI2/AutoScanAI")
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results" / "crossdomain"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CKPT_MAXWELL50_CAL = MODELS_DIR / "autoscanai_resnet50_multidomain_aug_ft_calibrated.pth"
IMG_SIZE = 224
BATCH = 64

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else ("cuda" if torch.cuda.is_available() else "cpu")
)
print("Device:", DEVICE)

CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]


# ---------- Model ----------
def build_resnet50_gray4():
    m = resnet50(weights=None)
    # 1-channel input
    m.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    # 4-class output
    in_feats = m.fc.in_features
    m.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_feats, 4),
    )
    return m


def load_maxwell50_calibrated():
    ckpt = torch.load(CKPT_MAXWELL50_CAL, map_location="cpu")
    state = ckpt["state_dict"]
    T_cal = float(ckpt.get("temperature", 1.0))

    model = build_resnet50_gray4()
    model.load_state_dict(state, strict=True)
    model.to(DEVICE).eval()

    print(f"Loaded Maxwell50 calibrated model from {CKPT_MAXWELL50_CAL}")
    print(f"  Temperature T = {T_cal:.4f}")
    return model, T_cal


# ---------- Data ----------
def build_loader(data_root: Path):
    tfm = T.Compose([
        T.Grayscale(num_output_channels=1),
        T.Resize((IMG_SIZE, IMG_SIZE)),
        T.ToTensor(),
        T.Normalize(mean=[0.485], std=[0.229]),
    ])

    ds = ImageFolder(str(data_root), transform=tfm)
    loader = DataLoader(ds, batch_size=BATCH, shuffle=False, num_workers=0)
    print(f"\nDataset at {data_root}")
    print(f"  #images: {len(ds)}")
    print(f"  classes: {ds.class_to_idx}")
    return ds, loader


# ---------- Main evaluation ----------
@torch.no_grad()
def evaluate_crossdomain(model, T_cal, loader, ds):
    total = len(ds)
    correct = 0

    all_probs = []
    all_labels = []

    # per-class counts
    n_classes = 4
    correct_per_class = np.zeros(n_classes, dtype=int)
    total_per_class = np.zeros(n_classes, dtype=int)

    pbar = tqdm(loader, desc="Evaluating")
    for x, y in pbar:
        x, y = x.to(DEVICE), y.to(DEVICE)
        logits = model(x)
        # calibrated probabilities
        probs = torch.softmax(logits / T_cal, dim=1)  # [B,4]

        preds = probs.argmax(dim=1)

        correct_batch = (preds == y).sum().item()
        correct += correct_batch

        all_probs.append(probs.cpu())
        all_labels.append(y.cpu())

        for t, p in zip(y.cpu().numpy(), preds.cpu().numpy()):
            total_per_class[t] += 1
            if t == p:
                correct_per_class[t] += 1

    all_probs = torch.cat(all_probs, dim=0)   # [N,4]
    all_labels = torch.cat(all_labels, dim=0) # [N]

    acc = correct / total
    ece, ece_detail = compute_ece(all_probs, all_labels, n_bins=15)

    per_class_acc = {}
    for i in range(n_classes):
        if total_per_class[i] > 0:
            per_class_acc[CLASS_NAMES[i]] = correct_per_class[i] / total_per_class[i]
        else:
            per_class_acc[CLASS_NAMES[i]] = None

    return {
        "accuracy": acc,
        "ece": ece,
        "per_class_accuracy": per_class_acc,
        "n_samples": total,
    }, ece_detail


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_root",
        type=str,
        required=True,
        help="Path to ImageFolder-style dataset root (e.g. Abouali blurred folder).",
    )
    parser.add_argument(
        "--tag",
        type=str,
        default="abouali_eval",
        help="Name tag for saving results (e.g. abouali_blurred).",
    )
    args = parser.parse_args()

    data_root = Path(args.data_root)
    tag = args.tag

    model, T_cal = load_maxwell50_calibrated()
    ds, loader = build_loader(data_root)

    metrics, ece_detail = evaluate_crossdomain(model, T_cal, loader, ds)

    # ----- Save JSON -----
    out_dir = RESULTS_DIR / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "metrics.json"

    with open(out_json, "w") as f:
        json.dump(
            {
                "tag": tag,
                "data_root": str(data_root),
                "metrics": metrics,
                "ece_detail": {
                    "bin_conf": ece_detail["bin_conf"].tolist(),
                    "bin_acc": ece_detail["bin_acc"].tolist(),
                    "bin_frac": ece_detail["bin_frac"].tolist(),
                    "bin_edges": ece_detail["bin_edges"].tolist(),
                },
            },
            f,
            indent=2,
        )

    print("\n=== Cross-domain evaluation complete ===")
    print(f"Tag: {tag}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"ECE: {metrics['ece']:.4f}")
    print("Per-class accuracy:")
    for cls, v in metrics["per_class_accuracy"].items():
        print(f"  {cls:10s}: {v if v is not None else 'N/A'}")
    print(f"Results saved to: {out_json}")


if __name__ == "__main__":
    main()
