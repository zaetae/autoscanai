# src/train_resnet50_kaggle.py
"""
Train ResNet-50 on the new Kaggle brain tumor dataset.
Dataset: masoudnickparvar/brain-tumor-mri-dataset + sartajbhuvaji/brain-tumor-classification-mri

Classes: glioma, meningioma, notumor, pituitary
"""

import random
from pathlib import Path

import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.transforms as T
from torchvision.models import resnet50
from torchvision.datasets import ImageFolder

# --------- Config ---------
ROOT = Path(__file__).parent.parent.absolute()
DATA_DIR = ROOT / "data" / "kaggle_downloads"
TRAIN_DIR = DATA_DIR / "Training"
TEST_DIR = DATA_DIR / "Testing"

MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Start from existing multidomain weights (transfer learning)
CKPT_START = MODELS_DIR / "autoscanai_resnet50_multidomain_aug_ft_calibrated.pth"
CKPT_OUT = MODELS_DIR / "autoscanai_resnet50_kaggle_ft.pth"
CKPT_BEST = MODELS_DIR / "autoscanai_resnet50_kaggle_best.pth"

IMG_SIZE = 224
BATCH_TRAIN = 32
BATCH_VAL = 32
EPOCHS = 20
LR = 5e-5  # Lower LR for fine-tuning
WEIGHT_DEC = 1e-4
PATIENCE = 5
SEED = 42

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else ("mps" if torch.backends.mps.is_available() else "cpu")
)
print(f"Device: {DEVICE}")

torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

# Class mapping (must match existing model)
CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]


# --------- Transforms ---------
class RandomNoise:
    def __init__(self, p=0.5, gauss_std=0.06, sp_amount=0.02, speckle_std=0.08):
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


train_tfms = T.Compose([
    T.Grayscale(num_output_channels=1),
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.RandomApply([T.ColorJitter(brightness=0.3, contrast=0.3)], p=0.5),
    T.RandomRotation(15),
    T.RandomHorizontalFlip(0.5),
    T.RandomVerticalFlip(0.1),
    T.RandomApply([T.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0))], p=0.3),
    T.ToTensor(),
    RandomNoise(p=0.5),
    T.Normalize(mean=[0.485], std=[0.229]),
])

val_tfms = T.Compose([
    T.Grayscale(num_output_channels=1),
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=[0.485], std=[0.229]),
])


# --------- Model ---------
def build_resnet50_gray4():
    """Build ResNet-50 for 1-channel grayscale input, 4 classes."""
    m = resnet50(weights=None)
    m.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    in_feats = m.fc.in_features
    m.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_feats, 4),
    )
    return m


def load_starting_weights():
    """Load pretrained weights if available."""
    model = build_resnet50_gray4()

    if CKPT_START.exists():
        print(f"\nLoading starting weights from: {CKPT_START}")
        ckpt = torch.load(CKPT_START, map_location="cpu", weights_only=False)
        state = ckpt.get("state_dict", ckpt.get("model_state_dict", ckpt))

        # Remove 'model.' prefix if present
        if any(k.startswith("model.") for k in state.keys()):
            state = {k.replace("model.", ""): v for k, v in state.items()}

        model.load_state_dict(state, strict=True)
        print("  Weights loaded successfully!")
    else:
        print(f"\n[WARN] Checkpoint not found: {CKPT_START}")
        print("  Training from scratch with ImageNet-initialized backbone")
        # Load ImageNet weights and modify
        m_pretrained = resnet50(weights="IMAGENET1K_V2")
        # Average RGB conv1 weights to grayscale
        with torch.no_grad():
            model.conv1.weight.copy_(m_pretrained.conv1.weight.mean(dim=1, keepdim=True))
        # Copy other layers
        for name, param in m_pretrained.named_parameters():
            if "conv1" not in name and "fc" not in name:
                if name in dict(model.named_parameters()):
                    dict(model.named_parameters())[name].data.copy_(param.data)

    model.to(DEVICE)
    return model


# --------- Main ---------
def main():
    print("\n" + "="*60)
    print("ResNet-50 Training on Kaggle Brain Tumor Dataset")
    print("="*60)

    # Check data directories
    if not TRAIN_DIR.exists():
        print(f"ERROR: Training directory not found: {TRAIN_DIR}")
        return
    if not TEST_DIR.exists():
        print(f"ERROR: Testing directory not found: {TEST_DIR}")
        return

    # Create datasets using ImageFolder
    # ImageFolder expects: root/class_name/images
    train_ds = ImageFolder(TRAIN_DIR, transform=train_tfms)
    val_ds = ImageFolder(TEST_DIR, transform=val_tfms)

    # Verify class ordering matches our expected order
    print(f"\nImageFolder class_to_idx: {train_ds.class_to_idx}")
    print(f"Expected order: {CLASS_NAMES}")

    # Check if class order matches
    folder_classes = list(train_ds.class_to_idx.keys())
    if folder_classes != CLASS_NAMES:
        print(f"\n[WARN] Class order mismatch!")
        print(f"  Folder order: {folder_classes}")
        print(f"  Expected: {CLASS_NAMES}")
        print("  Training will continue but predictions may be misaligned.")

    print(f"\nDataset sizes:")
    print(f"  Training: {len(train_ds)} images")
    print(f"  Validation: {len(val_ds)} images")

    # Count per class
    print("\nClass distribution (Training):")
    for class_name, class_idx in train_ds.class_to_idx.items():
        count = sum(1 for _, label in train_ds.samples if label == class_idx)
        print(f"  {class_name}: {count}")

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_TRAIN, shuffle=True,
        num_workers=4, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=BATCH_VAL, shuffle=False,
        num_workers=4, pin_memory=True
    )

    model = load_starting_weights()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DEC)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_val_acc = 0.0
    best_val_loss = float("inf")
    no_improve = 0

    print(f"\nStarting training...")
    print(f"  Epochs: {EPOCHS}")
    print(f"  Learning rate: {LR}")
    print(f"  Batch size: {BATCH_TRAIN}")
    print(f"  Device: {DEVICE}")
    print()

    for epoch in range(1, EPOCHS + 1):
        # ---- Train ----
        model.train()
        total_correct = 0
        total_seen = 0
        epoch_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS} [Train]")
        for x, y in pbar:
            x = x.to(DEVICE, non_blocking=True)
            y = y.to(DEVICE, non_blocking=True)

            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            preds = logits.argmax(dim=1)
            total_correct += (preds == y).sum().item()
            total_seen += x.size(0)
            epoch_loss += loss.item() * x.size(0)

            pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{total_correct/total_seen:.4f}")

        train_loss = epoch_loss / len(train_ds)
        train_acc = total_correct / total_seen

        # ---- Validation ----
        model.eval()
        val_loss_sum = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for x, y in tqdm(val_loader, desc=f"Epoch {epoch}/{EPOCHS} [Val]", leave=False):
                x = x.to(DEVICE, non_blocking=True)
                y = y.to(DEVICE, non_blocking=True)

                logits = model(x)
                loss = criterion(logits, y)

                val_loss_sum += loss.item() * x.size(0)
                preds = logits.argmax(dim=1)
                val_correct += (preds == y).sum().item()
                val_total += x.size(0)

        val_loss = val_loss_sum / val_total
        val_acc = val_correct / val_total

        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        print(f"\nEpoch {epoch}/{EPOCHS}:")
        print(f"  Train - Loss: {train_loss:.4f}, Acc: {train_acc:.4f}")
        print(f"  Val   - Loss: {val_loss:.4f}, Acc: {val_acc:.4f}")
        print(f"  LR: {current_lr:.2e}")

        # ---- Save checkpoints ----
        # Save latest
        torch.save({
            "state_dict": model.state_dict(),
            "epoch": epoch,
            "val_acc": val_acc,
            "val_loss": val_loss,
            "class_names": CLASS_NAMES,
        }, CKPT_OUT)

        # Save best (by accuracy)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_val_loss = val_loss
            no_improve = 0

            torch.save({
                "state_dict": model.state_dict(),
                "epoch": epoch,
                "val_acc": val_acc,
                "val_loss": val_loss,
                "class_names": CLASS_NAMES,
            }, CKPT_BEST)
            print(f"  -> New best model saved! (val_acc={val_acc:.4f})")
        else:
            no_improve += 1
            print(f"  (no improvement {no_improve}/{PATIENCE})")
            if no_improve >= PATIENCE:
                print("  Early stopping triggered.")
                break

    print("\n" + "="*60)
    print("Training Complete!")
    print("="*60)
    print(f"Best validation accuracy: {best_val_acc:.4f}")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Models saved to:")
    print(f"  Latest: {CKPT_OUT}")
    print(f"  Best:   {CKPT_BEST}")


if __name__ == "__main__":
    main()
