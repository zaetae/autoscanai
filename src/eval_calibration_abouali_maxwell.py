# src/eval_calibration_abouali_maxwell.py

from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.transforms as T
from torchvision.datasets import ImageFolder
from torchvision.models import resnet18

from calibration_utils import compute_ece, plot_reliability_diagram


# ----------------- PATHS -----------------
ROOT = Path("/data/users/zaineb/projects/AutoScanAI2/AutoScanAI")

DATA_ROOT        = ROOT / "data" / "abouali_brain_tumor"
BT_ROOT          = DATA_ROOT / "BT-MRI Dataset" / "BT-MRI Dataset"
CHALLENGE_ROOT   = DATA_ROOT / "Challenging Datasets" / "Challenging Datasets"

PATH_CLEAN_TEST  = BT_ROOT / "Testing"
PATH_NOISY       = CHALLENGE_ROOT / "Noisy Dataset"

MODELS_DIR       = ROOT / "models"
CKPT_MAXWELL_AUG = MODELS_DIR / "autoscanai_resnet18_maxwell_aug_ft.pth"

OUT_DIR          = ROOT / "outputs" / "calibration"


IMG_SIZE = 224
BATCH    = 64

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else ("cuda" if torch.cuda.is_available() else "cpu")
)
print("Device:", DEVICE)


# ----------------- TRANSFORMS -----------------
tfms = T.Compose([
    T.Grayscale(num_output_channels=1),
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=[0.485], std=[0.229]),
])


def make_loader(path):
    ds = ImageFolder(str(path), transform=tfms)
    print(f"  -> {path} | samples={len(ds)} | classes={ds.class_to_idx}")
    loader = DataLoader(ds, batch_size=BATCH, shuffle=False, num_workers=0)
    return loader, ds


# ----------------- MODEL LOADING -----------------
def build_resnet18_gray4():
    m = resnet18(weights=None)
    m.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    in_feats = m.fc.in_features
    m.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_feats, 4),
    )
    return m


def load_maxwell_aug(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    state = ckpt["state_dict"]

    # strip "model." prefix if present
    if any(k.startswith("model.") for k in state.keys()):
        stripped = {}
        for k, v in state.items():
            new_k = k[len("model."):] if k.startswith("model.") else k
            stripped[new_k] = v
        state = stripped

    m = build_resnet18_gray4()
    m.load_state_dict(state, strict=True)
    m.to(DEVICE).eval()
    print(f"Loaded MaxwellAug model from {ckpt_path}")
    return m


# ----------------- EVAL LOOP COLLECTING PROBS -----------------
@torch.no_grad()
def collect_probs_and_labels(model, loader):
    all_probs = []
    all_labels = []
    for x, y in loader:
        x = x.to(DEVICE)
        y = y.to(DEVICE)
        logits = model(x)
        probs = torch.softmax(logits, dim=1)
        all_probs.append(probs)
        all_labels.append(y)
    all_probs = torch.cat(all_probs, dim=0)   # [N,4]
    all_labels = torch.cat(all_labels, dim=0) # [N]
    return all_probs, all_labels


# ----------------- MAIN -----------------
if __name__ == "__main__":
    print("=== Calibration evaluation for MaxwellAug on Abouali ===")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1) Load data (Clean + Noisy)
    print("\nBuilding loaders...")
    clean_loader, clean_ds = make_loader(PATH_CLEAN_TEST)
    noisy_loader, noisy_ds = make_loader(PATH_NOISY)

    # 2) Load model
    model = load_maxwell_aug(CKPT_MAXWELL_AUG)

    # 3) Clean split
    print("\n== Clean test calibration ==")
    probs_clean, labels_clean = collect_probs_and_labels(model, clean_loader)
    ece_clean, bins_clean = compute_ece(probs_clean, labels_clean, n_bins=15)
    print(f"ECE (clean): {ece_clean:.4f}")

    plot_reliability_diagram(
        bins_clean["bin_conf"],
        bins_clean["bin_acc"],
        out_path=OUT_DIR / "reliability_maxwellaug_abouali_clean.png",
        title=f"MaxwellAug on Abouali Clean (ECE={ece_clean:.3f})",
    )
    print(f"Saved clean reliability diagram to {OUT_DIR / 'reliability_maxwellaug_abouali_clean.png'}")

    # 4) Noisy split
    print("\n== Noisy test calibration ==")
    probs_noisy, labels_noisy = collect_probs_and_labels(model, noisy_loader)
    ece_noisy, bins_noisy = compute_ece(probs_noisy, labels_noisy, n_bins=15)
    print(f"ECE (noisy): {ece_noisy:.4f}")

    plot_reliability_diagram(
        bins_noisy["bin_conf"],
        bins_noisy["bin_acc"],
        out_path=OUT_DIR / "reliability_maxwellaug_abouali_noisy.png",
        title=f"MaxwellAug on Abouali Noisy (ECE={ece_noisy:.3f})",
    )
    print(f"Saved noisy reliability diagram to {OUT_DIR / 'reliability_maxwellaug_abouali_noisy.png'}")

    print("\nDone.")
