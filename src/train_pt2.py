import os
from pathlib import Path
import random
import torchvision.transforms.functional as F

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import torchvision.transforms as T
from torchvision.transforms import InterpolationMode

from dataset_mixed import MixedBrainTumorDataset
from model import BrainTumorNet  # <-- shared ResNet18-based model

class RandomGaussianNoise:
    def __init__(self, p=0.5, std=0.05):
        self.p = p
        self.std = std

    def __call__(self, tensor):
        if random.random() < self.p:
            noise = torch.randn_like(tensor) * self.std
            tensor = tensor + noise
            tensor = torch.clamp(tensor, 0.0, 1.0)
        return tensor

# ----------------- PATHS / SETTINGS -----------------
ROOT       = Path(__file__).resolve().parents[1]
DATA_DIR   = ROOT / "data" / "mixed_brain_tumor_dataset"   
MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE    = 224
BATCH_TRAIN = 32
BATCH_VAL   = 64
EPOCHS      = 20
LR          = 3e-4
WEIGHT_DEC  = 1e-4
PATIENCE    = 5
SEED        = 42

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else ("cuda" if torch.cuda.is_available() else "cpu")
)
print("Device:", DEVICE)

torch.manual_seed(SEED)

# -------------- TRANSFORMS (MATCH TRAIN_RESNET STYLE) ------------
train_tfms = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.RandomRotation(15, interpolation=InterpolationMode.BILINEAR),
    T.RandomHorizontalFlip(0.5),
    T.ToTensor(),
    RandomGaussianNoise(p=0.5, std=0.03),     # 🔊 noise
    T.RandomErasing(p=0.3, scale=(0.02, 0.1), ratio=(0.3, 3.3)),  # occlusion
    T.Normalize(mean=[0.485], std=[0.229]),
])


val_tfms = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=[0.485], std=[0.229]),
])

# -------------- DATASET / LOADERS -------------------------------
# MixedBrainTumorDataset should return (PIL image, label)
full_ds = MixedBrainTumorDataset(
    root_dir=str(DATA_DIR),
    transform=None,
    use_masks=False,
)

# determine number of classes from dataset
num_classes = len(full_ds.class_to_idx)
print(f"Detected {num_classes} classes: {full_ds.class_to_idx}")


# train/val split
val_ratio = 0.2
val_len   = int(len(full_ds) * val_ratio)
train_len = len(full_ds) - val_len

train_ds, val_ds = random_split(full_ds, [train_len, val_len])

# wrap splits with their own transforms using lambda-style wrapper
class TransformWrapper(torch.utils.data.Dataset):
    def __init__(self, base_ds, transform):
        self.base_ds = base_ds
        self.transform = transform

    def __len__(self):
        return len(self.base_ds)

    def __getitem__(self, idx):
        img, label = self.base_ds[idx]
        if self.transform is not None:
            img = self.transform(img)
        return img, label

train_ds = TransformWrapper(train_ds, train_tfms)
val_ds   = TransformWrapper(val_ds,   val_tfms)

train_loader = DataLoader(train_ds, batch_size=BATCH_TRAIN, shuffle=True,  num_workers=0)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_VAL,   shuffle=False, num_workers=0)

print(f"Train samples: {len(train_ds)}, Val samples: {len(val_ds)}")

# -------------- MODEL / LOSS / OPTIM ----------------------------
model = BrainTumorNet(num_classes=num_classes).to(DEVICE)


criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DEC)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

# -------------- EVAL FUNCTION -----------------------------------
@torch.no_grad()
def evaluate(loader):
    model.eval()
    correct, total, loss_sum = 0, 0, 0.0
    for x, y in loader:
        x = x.to(DEVICE)
        y = y.to(DEVICE)
        logits = model(x)
        loss = criterion(logits, y)
        loss_sum += loss.item() * x.size(0)
        preds = logits.argmax(1)
        correct += (preds == y).sum().item()
        total += x.size(0)
    return loss_sum / total, correct / total

# -------------- TRAIN LOOP --------------------------------------
best_val   = float("inf")
best_path  = MODELS_DIR / "autoscanai_mixed_resnet18_best.pth"
no_improve = 0

for epoch in range(1, EPOCHS + 1):
    model.train()
    epoch_loss = 0.0

    for x, y in train_loader:
        x = x.to(DEVICE)
        y = y.to(DEVICE)

        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item() * x.size(0)

    scheduler.step()

    train_loss = epoch_loss / len(train_ds)
    val_loss, val_acc = evaluate(val_loader)

    print(f"Epoch {epoch}/{EPOCHS}: "
          f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | val_acc={val_acc*100:.2f}%")

    # Early stopping
    if val_loss < best_val:
        best_val   = val_loss
        no_improve = 0
        torch.save({
            "arch": "resnet18_gray1_mixed",
            "state_dict": model.state_dict(),
            "img_size": IMG_SIZE,
            "epoch": epoch,
            "val_loss": val_loss,
            "val_acc": val_acc,
        }, best_path)
        print(f"  ✅ Saved best to {best_path}")
    else:
        no_improve += 1
        print(f"  (no improvement {no_improve}/{PATIENCE})")
        if no_improve >= PATIENCE:
            print("  ⏹ Early stopping.")
            break

print("Done training on mixed dataset.")
