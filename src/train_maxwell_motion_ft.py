# src/train_maxwell_motion_ft.py
"""
Small motion-aware fine-tuning for Maxwell-Aug model.

- Uses Maxwell dataset (big, clean) + Abouali Motion dataset (small, motion artifacts).
- Starts from autoscanai_resnet18_maxwell_aug_ft.pth.
- Freezes early layers (conv1, layer1, layer2).
- Fine-tunes layer3, layer4, and fc with low LR and few epochs.
"""

from pathlib import Path
import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split, ConcatDataset
import torchvision.transforms as T
from torchvision.datasets import ImageFolder
from torchvision.models import resnet18

# ----------------- PATHS -----------------
ROOT = Path("/data/users/zaineb/projects/AutoScanAI2/AutoScanAI")

# Maxwell dataset root (already downloaded)
MAXWELL_ROOT = ROOT / "data" / "maxwell_brain_tumor" / "multi_class_dataset"

# Abouali Motion dataset root
ABOUALI_ROOT      = ROOT / "data" / "abouali_brain_tumor"
CHALLENGE_ROOT    = ABOUALI_ROOT / "Challenging Datasets" / "Challenging Datasets"
MOTION_ROOT       = CHALLENGE_ROOT / "Patient Motion Artifact Dataset"

MODELS_DIR        = ROOT / "models"
CKPT_START        = MODELS_DIR / "autoscanai_resnet18_maxwell_aug_ft.pth"
CKPT_OUT          = MODELS_DIR / "autoscanai_resnet18_maxwell_motion_ft.pth"

IMG_SIZE   = 224
BATCH      = 32
EPOCHS     = 5          # small fine-tune
LR         = 3e-5       # low LR to avoid overfitting
WEIGHT_DEC = 1e-5
SEED       = 42

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else ("cuda" if torch.cuda.is_available() else "cpu")
)
print("Device:", DEVICE)

torch.manual_seed(SEED)
np.random.seed(SEED)

# ----------------- TRANSFORMS -----------------
train_tfms = T.Compose([
    T.Grayscale(num_output_channels=1),
    T.Resize((IMG_SIZE, IMG_SIZE)),
    # light augmentation here (you already did heavy aug earlier)
    T.RandomRotation(10),
    T.RandomHorizontalFlip(0.5),
    T.ToTensor(),
    T.Normalize(mean=[0.485], std=[0.229]),
])

val_tfms = T.Compose([
    T.Grayscale(num_output_channels=1),
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=[0.485], std=[0.229]),
])

# ----------------- DATASETS -----------------
print("\n=== Building Maxwell dataset ===")
maxwell_full = ImageFolder(str(MAXWELL_ROOT), transform=train_tfms)
print("Maxwell classes:", maxwell_full.class_to_idx)
n_max = len(maxwell_full)
n_max_train = int(0.8 * n_max)
n_max_val   = n_max - n_max_train
maxwell_train, maxwell_val = random_split(
    maxwell_full,
    [n_max_train, n_max_val],
    generator=torch.Generator().manual_seed(SEED),
)
print(f"Maxwell: train={len(maxwell_train)}, val={len(maxwell_val)}")

print("\n=== Building Abouali Motion dataset ===")
motion_full = ImageFolder(str(MOTION_ROOT), transform=train_tfms)
print("Motion classes:", motion_full.class_to_idx)
n_mo = len(motion_full)
n_mo_train = int(0.8 * n_mo)
n_mo_val   = n_mo - n_mo_train
motion_train, motion_val = random_split(
    motion_full,
    [n_mo_train, n_mo_val],
    generator=torch.Generator().manual_seed(SEED),
)
print(f"Motion: train={len(motion_train)}, val={len(motion_val)}")

# Combined training set: Maxwell + Motion
combined_train = ConcatDataset([maxwell_train, motion_train])

train_loader = DataLoader(combined_train, batch_size=BATCH, shuffle=True, num_workers=0)
maxwell_val_loader = DataLoader(maxwell_val, batch_size=BATCH, shuffle=False, num_workers=0)
motion_val_loader  = DataLoader(motion_val,  batch_size=BATCH, shuffle=False, num_workers=0)

# ----------------- MODEL -----------------
def build_resnet18_gray4():
    m = resnet18(weights=None)
    m.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    in_feats = m.fc.in_features
    m.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_feats, 4),
    )
    return m

print("\n=== Loading starting checkpoint ===")
ckpt = torch.load(CKPT_START, map_location=DEVICE)
state = ckpt["state_dict"]

model = build_resnet18_gray4()
model.load_state_dict(state, strict=True)
model.to(DEVICE)
print(f"Loaded base model from {CKPT_START}")

# Freeze early layers to avoid overfitting
for p in model.conv1.parameters():
    p.requires_grad = False
for p in model.layer1.parameters():
    p.requires_grad = False
for p in model.layer2.parameters():
    p.requires_grad = False
# layer3, layer4, fc remain trainable

trainable_params = [p for p in model.parameters() if p.requires_grad]
print(f"Trainable parameters: {sum(p.numel() for p in trainable_params):,}")

criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(trainable_params, lr=LR, weight_decay=WEIGHT_DEC)

# ----------------- EVAL -----------------
@torch.no_grad()
def evaluate(loader, desc="Val"):
    model.eval()
    total, correct, loss_sum = 0, 0, 0.0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        logits = model(x)
        loss = criterion(logits, y)
        loss_sum += loss.item() * x.size(0)
        preds = logits.argmax(1)
        correct += (preds == y).sum().item()
        total += x.size(0)
    return loss_sum / total, correct / total

# ----------------- TRAIN LOOP -----------------
best_metric = None  # we can key on Maxwell val acc
print("\nStarting motion-aware fine-tune...\n")

for epoch in range(1, EPOCHS + 1):
    model.train()
    running_loss = 0.0
    pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}")

    for x, y in pbar:
        x, y = x.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * x.size(0)
        pbar.set_postfix(loss=loss.item())

    train_loss = running_loss / len(combined_train)
    max_val_loss, max_val_acc = evaluate(maxwell_val_loader, desc="Maxwell val")
    mo_val_loss,  mo_val_acc  = evaluate(motion_val_loader,  desc="Motion val")

    print(
        f"\nEpoch {epoch}: "
        f"train_loss={train_loss:.4f} | "
        f"Maxwell_val: loss={max_val_loss:.4f}, acc={max_val_acc*100:.2f}% | "
        f"Motion_val: loss={mo_val_loss:.4f}, acc={mo_val_acc*100:.2f}%"
    )

    # simple selection rule: favor good motion acc while keeping Maxwell high
    metric = (max_val_acc * 0.6) + (mo_val_acc * 0.4)

    if (best_metric is None) or (metric > best_metric):
        best_metric = metric
        torch.save(
            {
                "arch": "resnet18_gray1",
                "state_dict": model.state_dict(),
                "img_size": IMG_SIZE,
                "metric": float(metric),
                "maxwell_val_acc": float(max_val_acc),
                "motion_val_acc": float(mo_val_acc),
                "epoch": epoch,
            },
            CKPT_OUT,
        )
        print(f"  ✅ Saved new best motion-aware model to {CKPT_OUT}")

print("\nDone motion-aware fine-tuning.")
print(f"Best combined metric: {best_metric}")
print(f"Final model saved to: {CKPT_OUT}")
