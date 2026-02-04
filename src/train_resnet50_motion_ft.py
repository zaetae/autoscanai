# src/train_resnet50_motion_ft.py

import random
from pathlib import Path

import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import torchvision.transforms as T
from torchvision.datasets import ImageFolder
from torchvision.models import resnet50


# ----------------- SETTINGS -----------------
ROOT = Path("/data/users/zaineb/projects/AutoScanAI2/AutoScanAI")

DATA_MOTION = ROOT / "data" / "abouali_brain_tumor" / \
    "Challenging Datasets" / "Challenging Datasets" / \
    "Patient Motion Artifact Dataset"

MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

CKPT_START = MODELS_DIR / "autoscanai_resnet50_maxwell_aug_ft.pth"
CKPT_OUT   = MODELS_DIR / "autoscanai_resnet50_maxwell_motion_ft.pth"

IMG_SIZE   = 224
BATCH_TRAIN = 16
BATCH_VAL   = 32
EPOCHS      = 6
LR          = 5e-5    # small LR for fine-tune
WEIGHT_DEC  = 1e-4
PATIENCE    = 2
VAL_SPLIT   = 0.2
SEED        = 42

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else ("cuda" if torch.cuda.is_available() else "cpu")
)
print("Device:", DEVICE)

torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)


# ----------------- TRANSFORMS -----------------
train_tfms = T.Compose([
    T.Grayscale(),
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.RandomRotation(10),
    T.RandomHorizontalFlip(0.5),
    T.RandomApply([T.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0))], p=0.5),
    T.ToTensor(),
    T.Normalize(mean=[0.485], std=[0.229]),
])

val_tfms = T.Compose([
    T.Grayscale(),
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=[0.485], std=[0.229]),
])


# ----------------- DATA -----------------
print("\n=== Building Abouali Motion dataset (for fine-tune) ===")
base_ds = ImageFolder(str(DATA_MOTION), transform=None)
class_to_idx = base_ds.class_to_idx
print("Motion classes:", class_to_idx)

n_total = len(base_ds)
n_val   = int(n_total * VAL_SPLIT)
n_train = n_total - n_val
print(f"Total motion images: {n_total} → train={n_train}, val={n_val}")

train_ds, val_ds = random_split(
    base_ds,
    [n_train, n_val],
    generator=torch.Generator().manual_seed(SEED),
)

# Attach transforms AFTER splitting
train_ds.dataset.transform = train_tfms
val_ds.dataset.transform   = val_tfms

train_loader = DataLoader(train_ds, batch_size=BATCH_TRAIN, shuffle=True,  num_workers=0)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_VAL,   shuffle=False, num_workers=0)


# ----------------- MODEL -----------------
def build_resnet50_gray4():
    m = resnet50(weights=None)
    # adjust first conv to 1 channel
    m.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    in_feats = m.fc.in_features
    m.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_feats, 4),
    )
    return m


print("\nLoading base Maxwell50 checkpoint...")
model = build_resnet50_gray4()
ckpt = torch.load(CKPT_START, map_location="cpu")
state = ckpt["state_dict"]
model.load_state_dict(state, strict=True)
model.to(DEVICE)

criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DEC)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)


# ----------------- EVALUATION -----------------
@torch.no_grad()
def evaluate():
    model.eval()
    total, correct = 0, 0
    loss_sum = 0.0

    for x, y in val_loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        logits = model(x)
        loss = criterion(logits, y)

        loss_sum += loss.item() * x.size(0)
        preds = logits.argmax(1)
        correct += (preds == y).sum().item()
        total += x.size(0)

    val_loss = loss_sum / total
    val_acc  = correct / total
    return val_loss, val_acc


# ----------------- TRAIN LOOP -----------------
best_val = float("inf")
best_acc = 0.0
no_improve = 0

print("\nStarting motion-focused fine-tune (ResNet50)...")

for epoch in range(1, EPOCHS + 1):
    model.train()
    total_correct = 0
    total_seen = 0
    epoch_loss = 0.0

    pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}")

    for x, y in pbar:
        x, y = x.to(DEVICE), y.to(DEVICE)

        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        preds = logits.argmax(1)
        total_correct += (preds == y).sum().item()
        total_seen += x.size(0)
        epoch_loss += loss.item() * x.size(0)

        pbar.set_postfix(loss=loss.item())

    train_loss = epoch_loss / total_seen
    train_acc  = total_correct / total_seen

    val_loss, val_acc = evaluate()
    scheduler.step()

    print(
        f"\nEpoch {epoch}: "
        f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f} | "
        f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f}"
    )

    # track best by val_loss
    if val_loss < best_val:
        best_val = val_loss
        best_acc = val_acc
        no_improve = 0

        torch.save({"state_dict": model.state_dict(), "epoch": epoch},
                   CKPT_OUT)
        print(f"  ✅ Saved new best motion-tuned model to {CKPT_OUT}")
    else:
        no_improve += 1
        print(f"  (no improvement {no_improve}/{PATIENCE})")
        if no_improve >= PATIENCE:
            print("  ⏹ Early stopping on motion fine-tune")
            break

print("\nDone motion fine-tuning.")
print(f"Best motion val loss: {best_val:.4f}, val acc: {best_acc:.4f}")
print(f"Saved to: {CKPT_OUT}")
