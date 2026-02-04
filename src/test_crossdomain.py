# /data/users/zaineb/projects/AutoScanAI2/AutoScanAI/src/test_crossdomain.py
import matplotlib.pyplot as plt
import numpy as np

import os
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.transforms as T
from torchvision.datasets import ImageFolder
from torchvision.transforms import InterpolationMode

from model import BrainTumorNet
from dataset_mixed import MixedBrainTumorDataset

# ----------------- PATHS / DEVICE -----------------
ROOT = Path(__file__).resolve().parents[1]

DATA_MIXED   = ROOT / "data" / "mixed_brain_tumor_dataset"
DATA_MRI_TRAIN = ROOT / "data" / "Training"
DATA_MRI_TEST  = ROOT / "data" / "Testing"

MODELS_DIR = ROOT / "models"
CKPT_MIXED = MODELS_DIR / "autoscanai_mixed_resnet18_best.pth"
CKPT_MRI   = MODELS_DIR / "autoscanai_resnet18_best.pth"

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else ("cuda" if torch.cuda.is_available() else "cpu")
)
print("Device:", DEVICE)
print("ROOT:", ROOT)

# ----------------- TRANSFORMS -----------------
IMG_SIZE = 224

test_tfms_gray = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=[0.485], std=[0.229]),
])

test_tfms_mri = T.Compose([
    T.Grayscale(num_output_channels=1),
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=[0.485], std=[0.229]),
])

# ----------------- EVAL FUNCTION -----------------
@torch.no_grad()
def evaluate(model, loader, desc=""):
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total, correct, loss_sum = 0, 0, 0.0
    for x, y in loader:
        x = x.to(DEVICE)
        y = y.to(DEVICE)
        logits = model(x)
        loss = criterion(logits, y)
        loss_sum += loss.item() * x.size(0)
        preds = logits.argmax(1)
        correct += (preds == y).sum().item()
        total += x.size(0)
    avg_loss = loss_sum / total if total > 0 else 0.0
    acc = correct / total if total > 0 else 0.0
    print(f"[{desc}] loss={avg_loss:.4f} | acc={acc*100:.2f}% "
          f"({correct}/{total})")
    return avg_loss, acc
CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]


@torch.no_grad()
def collect_preds_and_labels(model, loader):
    """Return all predictions and true labels as numpy arrays."""
    model.eval()
    all_preds = []
    all_labels = []
    for x, y in loader:
        x = x.to(DEVICE)
        y = y.to(DEVICE)
        logits = model(x)
        preds = logits.argmax(1)
        all_preds.append(preds.cpu().numpy())
        all_labels.append(y.cpu().numpy())
    if not all_preds:
        return np.array([]), np.array([])
    return np.concatenate(all_preds), np.concatenate(all_labels)


def confusion_matrix_4x4(y_true, y_pred, num_classes=4):
    """Simple 4x4 confusion matrix without extra dependencies."""
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def plot_confusion_matrix(cm, classes, title, save_path=None):
    """Plot and optionally save a confusion matrix."""
    fig, ax = plt.subplots(figsize=(5, 5))
    im = ax.imshow(cm, interpolation="nearest")
    ax.set_title(title)
    ax.set_xticks(np.arange(len(classes)))
    ax.set_yticks(np.arange(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_yticklabels(classes)

    # Show numbers inside cells
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, str(cm[i, j]),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    ax.set_ylabel("True label")
    ax.set_xlabel("Predicted label")
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, bbox_inches="tight", dpi=150)
        print(f"Saved confusion matrix to {save_path}")
    plt.close(fig)

# ----------------- LOAD DATASETS -----------------
print("\n=== Mixed dataset (Kaggle) loader ===")
if not DATA_MIXED.is_dir():
    print(f"!! Mixed dataset dir not found: {DATA_MIXED}")
    mixed_loader = None
else:
    mixed_ds = MixedBrainTumorDataset(
        root_dir=str(DATA_MIXED),
        transform=test_tfms_gray,
        use_masks=False,
    )
    mixed_loader = DataLoader(mixed_ds, batch_size=64, shuffle=False, num_workers=0)
    print(f"Mixed dataset samples: {len(mixed_ds)}")

print("\n=== MRI dataset (Training/Testing) loaders ===")
if not DATA_MRI_TEST.is_dir():
    print(f"!! MRI test dir not found: {DATA_MRI_TEST}")
    mri_test_loader = None
else:
    # Use ImageFolder for MRI (same as train_resnet.py)
    mri_test_ds = ImageFolder(str(DATA_MRI_TEST), transform=test_tfms_mri)
    mri_test_loader = DataLoader(mri_test_ds, batch_size=64, shuffle=False, num_workers=0)
    print(f"MRI test samples: {len(mri_test_ds)}")
    print("MRI classes:", mri_test_ds.class_to_idx)

# ----------------- LOAD MODELS -----------------
def load_model_from_ckpt(ckpt_path: Path, desc: str, use_brain_tumor_net=True):
    if not ckpt_path.is_file():
        print(f"!! {desc} checkpoint not found: {ckpt_path}")
        return None, None

    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    state_dict = ckpt["state_dict"]

    # Decide which architecture is needed
    if use_brain_tumor_net:
        # This is for the MIXED DATASET model (wrapped BrainTumorNet)
        num_classes = 4
        model = BrainTumorNet(num_classes=num_classes).to(DEVICE)
        model.load_state_dict(state_dict)
        print(f"Loaded {desc} as BrainTumorNet ✔")
    else:
        # This is for the MRI MODEL (raw ResNet18, no wrapper)
        from torchvision.models import resnet18
        model = resnet18(weights=None)
        model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)

        # Replace final FC to match MRI checkpoint shape
        in_feats = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_feats, 4),
        )

        model = model.to(DEVICE)
        model.load_state_dict(state_dict)
        print(f"Loaded {desc} as RAW ResNet18 ✔")

    class_map = ckpt.get("class_map", None)
    return model, class_map


print("\n=== Loading checkpoints ===")
# MIXED: BrainTumorNet (wrapped)
model_mixed, class_map_mixed = load_model_from_ckpt(
    CKPT_MIXED, "mixed dataset model", use_brain_tumor_net=True
)

# MRI: raw ResNet18 (unwrapped)
model_mri, class_map_mri = load_model_from_ckpt(
    CKPT_MRI, "MRI model", use_brain_tumor_net=False
)

# ----------------- EVALUATIONS -----------------
print("\n=== Evaluations ===")

# 1) Mixed model on mixed dataset (sanity check)
if model_mixed is not None and mixed_loader is not None:
    evaluate(model_mixed, mixed_loader, desc="MixedModel → MixedDataset")

# 2) MRI model on mixed dataset (cross-domain A)
if model_mri is not None and mixed_loader is not None:
    evaluate(model_mri, mixed_loader, desc="MRIModel → MixedDataset")

# 3) Mixed model on MRI test set (cross-domain B)
if model_mixed is not None and mri_test_loader is not None:
    evaluate(model_mixed, mri_test_loader, desc="MixedModel → MRI_Test")

# 4) MRI model on MRI test set (sanity for MRI model)
if model_mri is not None and mri_test_loader is not None:
    evaluate(model_mri, mri_test_loader, desc="MRIModel → MRI_Test")

print("\n=== Confusion matrices ===")

# MixedModel → MRI_Test
if model_mixed is not None and mri_test_loader is not None:
    y_pred, y_true = collect_preds_and_labels(model_mixed, mri_test_loader)
    if y_pred.size > 0:
        cm = confusion_matrix_4x4(y_true, y_pred, num_classes=4)
        plot_confusion_matrix(
            cm,
            CLASS_NAMES,
            title="MixedModel → MRI_Test",
            save_path=str(ROOT / "outputs" / "cm_mixedmodel_mri_test.png"),
        )

# MRIModel → MixedDataset
if model_mri is not None and mixed_loader is not None:
    y_pred, y_true = collect_preds_and_labels(model_mri, mixed_loader)
    if y_pred.size > 0:
        cm = confusion_matrix_4x4(y_true, y_pred, num_classes=4)
        plot_confusion_matrix(
            cm,
            CLASS_NAMES,
            title="MRIModel → MixedDataset",
            save_path=str(ROOT / "outputs" / "cm_mrimodel_mixed.png"),
        )
