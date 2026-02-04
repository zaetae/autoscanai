# ============================================
# calibrate_maxwell50_aug_temperature.py
#
# Fit a temperature T for the ResNet50 Maxwell model
# and save a calibrated checkpoint.
# ============================================

from pathlib import Path
import json

import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
import torchvision.transforms as T
from torchvision.models import resnet50
from PIL import Image

from calibration_utils import compute_ece, plot_reliability_diagram

ROOT = Path("/data/users/zaineb/projects/AutoScanAI2/AutoScanAI")
DATA_MAXWELL = ROOT / "data" / "maxwell_brain_tumor" / "multi_class_dataset"
SPLIT_FILE   = ROOT / "data" / "splits" / "maxwell_splits.json"
MODELS_DIR   = ROOT / "models"

CKPT_IN   = MODELS_DIR / "autoscanai_resnet50_maxwell_aug_ft.pth"
CKPT_OUT  = MODELS_DIR / "autoscanai_resnet50_maxwell_aug_ft_calibrated.pth"

RESULTS_DIR = ROOT / "results" / "calibration" / "maxwell50"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = 224
DEVICE = torch.device("cpu")  # calibration is light

CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]


def build_resnet50_gray4():
    m = resnet50(weights=None)
    m.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    in_feats = m.fc.in_features
    m.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_feats, 4),
    )
    return m


preprocess = T.Compose(
    [
        T.Grayscale(num_output_channels=1),
        T.Resize((IMG_SIZE, IMG_SIZE)),
        T.ToTensor(),
        T.Normalize(mean=[0.485], std=[0.229]),
    ]
)


def load_val_list():
    with open(SPLIT_FILE, "r") as f:
        data = json.load(f)
    # Expecting { "train": [...], "val": [...], "test": [...] }
    val_rel_paths = data["val"]
    print(f"Calibration samples: {len(val_rel_paths)}")
    return val_rel_paths


def main():
    print("Building Maxwell validation set for calibration...")
    val_rel_paths = load_val_list()

    # load model
    print(f"\nLoading Maxwell50 model from {CKPT_IN}")
    ckpt = torch.load(CKPT_IN, map_location=DEVICE)
    state = ckpt["state_dict"]

    model = build_resnet50_gray4()
    model.load_state_dict(state, strict=True)
    model.to(DEVICE).eval()

    all_logits = []
    all_labels = []

    for rel in tqdm(val_rel_paths, desc="Collecting logits"):
        full_path = DATA_MAXWELL / rel
        img = Image.open(full_path).convert("L")
        x = preprocess(img).unsqueeze(0).to(DEVICE)

        # label from folder name
        cls_name = full_path.parent.name
        label_idx = CLASS_NAMES.index(cls_name)

        with torch.no_grad():
            logits = model(x)  # [1,4]

        all_logits.append(logits.cpu())
        all_labels.append(label_idx)

    logits_cat = torch.cat(all_logits, dim=0)  # [N,4]
    labels_t   = torch.tensor(all_labels, dtype=torch.long)

    # ---------- ECE BEFORE ----------
    probs_before = torch.softmax(logits_cat, dim=1)
    ece_before, stats_before = compute_ece(probs_before, labels_t, n_bins=15)
    print(f"\nECE before calibration: {ece_before:.4f}")

    # ---------- optimize temperature ----------
    T = torch.ones(1, requires_grad=True)
    optimizer = torch.optim.LBFGS([T], lr=0.1, max_iter=50)

    def _eval():
        optimizer.zero_grad()
        scaled_logits = logits_cat / T
        loss = nn.CrossEntropyLoss()(scaled_logits, labels_t)
        loss.backward()
        return loss

    print("\nOptimizing temperature T...")
    optimizer.step(_eval)
    T_opt = T.detach().item()
    print(f"\nOptimal temperature T = {T_opt:.4f}")

    # ---------- ECE AFTER ----------
    probs_after = torch.softmax(logits_cat / T_opt, dim=1)
    ece_after, stats_after = compute_ece(probs_after, labels_t, n_bins=15)
    print(f"ECE after calibration: {ece_after:.4f}")

    # reliability plots
    plot_reliability_diagram(
        stats_before["bin_conf"],
        stats_before["bin_acc"],
        RESULTS_DIR / "reliability_maxwell50_before.png",
        title=f"Maxwell50 – Before (ECE={ece_before:.4f})",
    )

    plot_reliability_diagram(
        stats_after["bin_conf"],
        stats_after["bin_acc"],
        RESULTS_DIR / "reliability_maxwell50_after.png",
        title=f"Maxwell50 – After (ECE={ece_after:.4f})",
    )

    # save calibrated checkpoint
    ckpt["temperature"] = float(T_opt)
    torch.save(ckpt, CKPT_OUT)
    print(
        f"Saved calibrated model with T={T_opt:.4f} to {CKPT_OUT}"
    )

    summary = {
        "ece_before": float(ece_before),
        "ece_after": float(ece_after),
        "T_opt": float(T_opt),
        "n_val": len(val_rel_paths),
    }
    with open(RESULTS_DIR / "calibration_summary_maxwell50.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\nDone Maxwell50 calibration.")


if __name__ == "__main__":
    main()
