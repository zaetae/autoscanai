# src/eval_resnet50_motion_pipeline.py

from pathlib import Path
from collections import defaultdict

import numpy as np
from tqdm import tqdm
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.transforms as T
from torchvision.datasets import ImageFolder
from torchvision.models import resnet50

from calibration_utils import compute_ece
from motion_utils import detect_and_correct_motion


# --------------- PATHS & SETTINGS ---------------
ROOT = Path("/data/users/zaineb/projects/AutoScanAI2/AutoScanAI")

DATA_MOTION = ROOT / "data" / "abouali_brain_tumor" / \
    "Challenging Datasets" / "Challenging Datasets" / \
    "Patient Motion Artifact Dataset"

MODELS_DIR = ROOT / "models"
CKPT_CAL   = MODELS_DIR / "autoscanai_resnet50_maxwell_aug_ft_calibrated.pth"

BATCH_SIZE = 16
IMG_SIZE   = 224

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else ("cuda" if torch.cuda.is_available() else "cpu")
)
print("Device:", DEVICE)


# --------------- MODEL DEFINITION ---------------
def build_resnet50_gray4():
    m = resnet50(weights=None)
    # 1-channel input
    m.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    in_feats = m.fc.in_features
    m.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_feats, 4),
    )
    return m


def load_calibrated_model():
    ckpt = torch.load(CKPT_CAL, map_location="cpu")
    state = ckpt["state_dict"]
    T_val = float(ckpt.get("temperature", 1.0))

    model = build_resnet50_gray4()
    model.load_state_dict(state, strict=True)
    model.to(DEVICE).eval()

    print(f"Loaded Maxwell50 calibrated model from {CKPT_CAL}")
    print(f"  Temperature T = {T_val:.4f}")
    return model, T_val


# --------------- TRANSFORMS ---------------
# This is the *final* preprocessing after motion correction.
preprocess = T.Compose([
    T.Grayscale(),
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=[0.485], std=[0.229]),
])


# Custom dataset that lets us insert motion correction
class MotionCorrectedDataset(ImageFolder):
    """
    ImageFolder but we:
      - open each image with PIL
      - run detect_and_correct_motion
      - then apply preprocess
    """
    def __getitem__(self, index):
        path, target = self.samples[index]
        img = Image.open(path).convert("L")   # original L-mode

        # motion detection + correction (from your motion_utils)
        is_motion, motion_score, img_corr = detect_and_correct_motion(img)

        # choose corrected or original
        img_for_model = img_corr if is_motion else img

        x = preprocess(img_for_model)
        return x, target


# --------------- EVALUATION ---------------
@torch.no_grad()
def evaluate_motion_pipeline():
    model, T_val = load_calibrated_model()

    print(f"\nBuilding motion dataset from: {DATA_MOTION}")
    ds = MotionCorrectedDataset(str(DATA_MOTION), transform=None)
    class_to_idx = ds.class_to_idx
    idx_to_class = {v: k for k, v in class_to_idx.items()}

    print(f"  #images: {len(ds)}")
    print(f"  classes: {class_to_idx}")

    loader = DataLoader(ds, batch_size=BATCH_SIZE,
                        shuffle=False, num_workers=0)

    all_probs = []
    all_labels = []

    total = 0
    correct = 0

    per_class_correct = defaultdict(int)
    per_class_total   = defaultdict(int)

    softmax = nn.Softmax(dim=1)

    print("\nEvaluating motion dataset with motion correction pipeline...")
    for x, y in tqdm(loader, total=len(loader)):
        x = x.to(DEVICE)
        y = y.to(DEVICE)

        logits = model(x)
        # apply temperature scaling
        logits = logits / T_val
        probs  = softmax(logits)

        preds = probs.argmax(dim=1)

        total += y.size(0)
        correct += (preds == y).sum().item()

        for t, p in zip(y.cpu().numpy(), preds.cpu().numpy()):
            per_class_total[int(t)]   += 1
            if t == p:
                per_class_correct[int(t)] += 1

        all_probs.append(probs.cpu())
        all_labels.append(y.cpu())

    all_probs = torch.cat(all_probs, dim=0)
    all_labels = torch.cat(all_labels, dim=0)

    acc = correct / total
    ece, _ = compute_ece(all_probs, all_labels, n_bins=15)

    print("\n=== Motion evaluation *with* motion correction ===")
    print(f"Accuracy: {acc:.4f}")
    print(f"ECE    : {ece:.4f}")

    print("Per-class accuracy:")
    for idx in range(len(idx_to_class)):
        cname = idx_to_class[idx]
        tot = per_class_total[idx]
        if tot > 0:
            pc_acc = per_class_correct[idx] / tot
        else:
            pc_acc = 0.0
        print(f"  {cname:10s}: {pc_acc}")

    print("\nDone motion pipeline evaluation.")


if __name__ == "__main__":
    evaluate_motion_pipeline()
