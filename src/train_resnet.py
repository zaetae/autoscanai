
import os, json
from pathlib import Path
import numpy as np
from tqdm import tqdm
import random
import torchvision.transforms.functional as F
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.transforms as T
from torchvision.transforms import InterpolationMode
from torchvision.datasets import ImageFolder
from torchvision.models import resnet18

# Metrics logging
try:
    from metrics_logger import MetricsLogger, create_run_name
    HAS_METRICS_LOGGER = True
except ImportError:
    HAS_METRICS_LOGGER = False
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

# ----------------- SETTINGS -----------------
ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR  = ROOT / "data" / "training"
TEST_DIR   = ROOT / "data" / "testing"
MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE     = 224
BATCH_TRAIN  = 32
BATCH_TEST   = 64
EPOCHS       = 25
LR           = 3e-4
WEIGHT_DEC   = 1e-4
LABEL_SMOOTH = 0.0      # OFF
PATIENCE     = 5        # early stopping
MIXUP_ALPHA  = 0.0      # OFF
SEED         = 42

DEVICE = torch.device("mps" if torch.backends.mps.is_available()
                      else ("cuda" if torch.cuda.is_available()
                            else "cpu"))
print("Device:", DEVICE)

torch.manual_seed(SEED)
np.random.seed(SEED)

# -------------- TRANSFORMS (SAFE + SIMPLE) -------------------
train_tfms = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.RandomRotation(15, interpolation=InterpolationMode.BILINEAR),
    T.RandomHorizontalFlip(0.5),
    T.ToTensor(),
    RandomGaussianNoise(p=0.5, std=0.03),     # 🔊 noise
    T.RandomErasing(p=0.3, scale=(0.02, 0.1), ratio=(0.3, 3.3)),  # occlusion
    T.Normalize(mean=[0.485], std=[0.229]),
])


test_tfms = T.Compose([
    T.Grayscale(num_output_channels=1),
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=[0.485], std=[0.229]),
])

# -------------- DATA -------------------------
train_ds = ImageFolder(str(TRAIN_DIR), transform=train_tfms)
test_ds  = ImageFolder(str(TEST_DIR),  transform=test_tfms)

class_to_idx = train_ds.class_to_idx
idx_to_class = {v: k for k, v in class_to_idx.items()}
print("Classes:", class_to_idx)

train_loader = DataLoader(train_ds, batch_size=BATCH_TRAIN, shuffle=True)
test_loader  = DataLoader(test_ds,  batch_size=BATCH_TEST, shuffle=False)

# -------------- MODEL ------------------------
model = resnet18(weights=None)
model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
model.fc = nn.Sequential(
    nn.Dropout(0.3),
    nn.Linear(model.fc.in_features, 4),
)
model.to(DEVICE)

# -------------- LOSS / OPT -------------------
criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DEC)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

# -------------- EVAL FUNCTION ----------------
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

# -------------- TRAIN LOOP -------------------
best_val = float("inf")
best_path = MODELS_DIR / "autoscanai_resnet18_best.pth"
no_improve = 0

# Initialize metrics logger
metrics_logger = None
if HAS_METRICS_LOGGER:
    run_name = create_run_name(backbone='resnet18', prefix='base')
    metrics_logger = MetricsLogger(run_name=run_name)
    metrics_logger.set_config({
        'backbone': 'resnet18',
        'img_size': IMG_SIZE,
        'batch_size': BATCH_TRAIN,
        'epochs': EPOCHS,
        'lr': LR,
        'weight_decay': WEIGHT_DEC,
        'patience': PATIENCE,
        'seed': SEED,
    })
    print(f"Logging metrics to: {metrics_logger.csv_file}")

for epoch in range(1, EPOCHS + 1):
    model.train()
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

        epoch_loss += loss.item() * x.size(0)
        pbar.set_postfix(loss=loss.item())

    scheduler.step()

    val_loss, val_acc = evaluate(test_loader)
    train_loss = epoch_loss / len(train_ds)
    current_lr = scheduler.get_last_lr()[0] if hasattr(scheduler, 'get_last_lr') else LR

    print(f"\nEpoch {epoch}: train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | val_acc={val_acc*100:.2f}%")

    # Log metrics to CSV
    if metrics_logger is not None:
        # Note: train_acc not computed in basic loop, use placeholder
        metrics_logger.log_epoch(
            epoch=epoch,
            train_loss=train_loss,
            val_loss=val_loss,
            train_acc=0.0,  # Not computed in this script
            val_acc=val_acc,
            lr=current_lr,
        )

    # Early stopping
    if val_loss < best_val:
        best_val = val_loss
        no_improve = 0
        torch.save({
            "arch": "resnet18_gray1",
            "state_dict": model.state_dict(),
            "class_map": {str(v): k for k, v in class_to_idx.items()},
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

# Save final
final_path = MODELS_DIR / "autoscanai_resnet18_last.pth"
torch.save({
    "arch": "resnet18_gray1",
    "state_dict": model.state_dict(),
    "class_map": {str(v): k for k, v in class_to_idx.items()},
    "img_size": IMG_SIZE,
    "epoch": epoch,
}, final_path)
print(f"Saved final to {final_path}")

# Finalize metrics logging
if metrics_logger is not None:
    metrics_logger.finalize(best_metrics={'best_val_loss': best_val})
    print(f"Metrics saved to: {metrics_logger.csv_file}")

print("Done.")