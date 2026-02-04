# src/train_resnet50_multidomain.py
"""
Train a 1-channel ResNet50 on ALL domains:
- Maxwell
- Abouali BT-MRI (clean)
- Abouali blurred / noisy / motion

Uses the split in data/splits/multidomain_resnet50.json
and starts from your Maxwell50 weights.
"""

import json
import random
from pathlib import Path

import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from torchvision.models import resnet50
from PIL import Image

ROOT = Path("/data/users/zaineb/projects/AutoScanAI2/AutoScanAI")
SPLIT_FILE = ROOT / "data" / "splits" / "multidomain_resnet50.json"

MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

CKPT_START = MODELS_DIR / "autoscanai_resnet50_maxwell_aug_ft.pth"
CKPT_OUT = MODELS_DIR / "autoscanai_resnet50_multidomain_aug_ft.pth"

IMG_SIZE = 224
BATCH_TRAIN = 32
BATCH_VAL = 64
EPOCHS = 10
LR = 1e-4
WEIGHT_DEC = 1e-4
PATIENCE = 3
SEED = 42

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else ("cuda" if torch.cuda.is_available() else "cpu")
)
print("Device:", DEVICE)

torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

# --------- Transforms ---------
class RandomNoise(object):
    def __init__(self, p=0.7, gauss_std=0.08, sp_amount=0.02, speckle_std=0.10):
        self.p = p
        self.gauss_std = gauss_std
        self.sp_amount = sp_amount
        self.speckle_std = speckle_std

    def __call__(self, x):
        if torch.rand(1).item() > self.p:
            return x

        mode = random.choice(["gauss", "speckle", "sp"])

        if mode == "gauss":
            noise = torch.randn_like(x) * self.gauss_std
            out = x + noise
        elif mode == "speckle":
            noise = torch.randn_like(x) * self.speckle_std
            out = x + x * noise
        else:  # salt & pepper
            prob = self.sp_amount
            rnd = torch.rand_like(x)
            out = x.clone()
            out[rnd < prob / 2] = 0.0
            out[rnd > 1 - prob / 2] = 1.0

        return torch.clamp(out, 0.0, 1.0)


train_tfms = T.Compose(
    [
        T.Grayscale(),
        T.Resize((IMG_SIZE, IMG_SIZE)),
        T.RandomApply([T.ColorJitter(brightness=0.2, contrast=0.2)], p=0.7),
        T.RandomRotation(10),
        T.RandomHorizontalFlip(0.5),
        T.RandomApply([T.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0))], p=0.5),
        T.ToTensor(),
        RandomNoise(p=0.7),
        T.Normalize(mean=[0.485], std=[0.229]),
    ]
)

val_tfms = T.Compose(
    [
        T.Grayscale(),
        T.Resize((IMG_SIZE, IMG_SIZE)),
        T.ToTensor(),
        T.Normalize(mean=[0.485], std=[0.229]),
    ]
)


# --------- Dataset ---------
class MultiDomainDataset(Dataset):
    def __init__(self, items, indices, transform):
        self.items = items
        self.indices = list(indices)
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = self.indices[i]
        rec = self.items[idx]
        img_path = ROOT / rec["path"]
        label = rec["label"]

        img = Image.open(img_path).convert("L")  # grayscale
        img = self.transform(img)
        return img, label


# --------- Model ---------
def build_resnet50_gray4():
    m = resnet50(weights=None)
    m.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    in_feats = m.fc.in_features
    m.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_feats, 4),
    )
    return m


def load_starting_weights():
    model = build_resnet50_gray4()
    if CKPT_START.exists():
        print(f"\nLoading Maxwell50 starting weights from: {CKPT_START}")
        ckpt = torch.load(CKPT_START, map_location="cpu")
        state = ckpt.get("state_dict", ckpt)
        model.load_state_dict(state, strict=True)
    else:
        print("\n[WARN] Maxwell50 checkpoint not found, training from scratch.")

    model.to(DEVICE)
    return model


# --------- Main ---------
def main():
    # Load split file
    with open(SPLIT_FILE, "r") as f:
        data = json.load(f)

    items = data["items"]
    train_idx = data["splits"]["train"]
    val_idx = data["splits"]["val"]

    print(f"\nTotal items: {len(items)}")
    print(f"Train: {len(train_idx)}, Val: {len(val_idx)}")

    train_ds = MultiDomainDataset(items, train_idx, transform=train_tfms)
    val_ds = MultiDomainDataset(items, val_idx, transform=val_tfms)

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_TRAIN, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_VAL, shuffle=False, num_workers=0
    )

    model = load_starting_weights()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DEC)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_val_loss = float("inf")
    no_improve = 0

    print("\nStarting multi-domain ResNet50 training...")

    for epoch in range(1, EPOCHS + 1):
        # ---- Train ----
        model.train()
        total_correct = 0
        total_seen = 0
        epoch_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}")
        for x, y in pbar:
            x = x.to(DEVICE)
            y = y.to(DEVICE)

            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            preds = logits.argmax(dim=1)
            total_correct += (preds == y).sum().item()
            total_seen += x.size(0)
            epoch_loss += loss.item() * x.size(0)

            pbar.set_postfix(loss=loss.item())

        train_loss = epoch_loss / len(train_ds)
        train_acc = total_correct / total_seen

        # ---- Val ----
        model.eval()
        val_loss_sum = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(DEVICE)
                y = y.to(DEVICE)

                logits = model(x)
                loss = criterion(logits, y)

                val_loss_sum += loss.item() * x.size(0)
                preds = logits.argmax(dim=1)
                val_correct += (preds == y).sum().item()
                val_total += x.size(0)

        val_loss = val_loss_sum / val_total
        val_acc = val_correct / val_total

        scheduler.step()

        print(
            f"\nEpoch {epoch}: "
            f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f}"
        )

        # ---- Save best ----
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            no_improve = 0

            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "epoch": epoch,
                },
                CKPT_OUT,
            )
            print(f"  ✅ Saved new best model to {CKPT_OUT}")
        else:
            no_improve += 1
            print(f"  (no improvement {no_improve}/{PATIENCE})")
            if no_improve >= PATIENCE:
                print("  ⏹ Early stopping")
                break

    print("\nDone multi-domain ResNet50 training.")
    print(f"Best val loss: {best_val_loss:.4f}")
    print(f"Saved to: {CKPT_OUT}")


if __name__ == "__main__":
    main()