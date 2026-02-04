# ============================================
# train_maxwell50_aug_ft.py
#
# Train a stronger Maxwell model:
#   - Backbone: ResNet50 (1-channel, 4 classes)
#   - Strong augmentation + RandomNoise
#   - Mixup
#   - Label smoothing
#   - TensorBoard logging + confusion matrix
# ============================================

import random
from pathlib import Path
import io
import itertools

import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, random_split
from torch.utils.tensorboard import SummaryWriter

import torchvision.transforms as T
from torchvision.datasets import ImageFolder
from torchvision.models import resnet50

# ----------------- SETTINGS -----------------
ROOT = Path("/data/users/zaineb/projects/AutoScanAI2/AutoScanAI")

DATA_MAXWELL = ROOT / "data" / "maxwell_brain_tumor" / "multi_class_dataset"
MODELS_DIR   = ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True, parents=True)

CKPT_OUT   = MODELS_DIR / "autoscanai_resnet50_maxwell_aug_ft.pth"
RUN_NAME   = "maxwell50_aug_ft"

IMG_SIZE    = 224
BATCH_TRAIN = 32
BATCH_VAL   = 64
EPOCHS      = 8
LR          = 1e-4
WEIGHT_DEC  = 1e-4
PATIENCE    = 3
SEED        = 42

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else ("cuda" if torch.cuda.is_available() else "cpu")
)
print("Device:", DEVICE)

torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

writer = SummaryWriter(log_dir=f"runs/{RUN_NAME}")

# ----------------- MIXUP HELPERS -----------------
def mixup_data(x, y, alpha=0.4):
    """
    Returns mixed inputs, pairs of targets, and lambda.
    If alpha <= 0, no mixup is applied.
    """
    if alpha <= 0.0:
        return x, y, y, 1.0

    lam = np.random.beta(alpha, alpha)
    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)

    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, preds, y_a, y_b, lam):
    """
    Combine loss for mixed labels.
    """
    return lam * criterion(preds, y_a) + (1 - lam) * criterion(preds, y_b)

# ----------------- RANDOM NOISE TRANSFORM -----------------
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

# ----------------- TRANSFORMS -----------------
train_tfms = T.Compose([
    T.Grayscale(num_output_channels=1),
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.RandomApply([T.ColorJitter(brightness=0.2, contrast=0.2)], p=0.7),
    T.RandomRotation(10),
    T.RandomHorizontalFlip(0.5),
    T.RandomApply([T.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0))], p=0.5),
    T.ToTensor(),
    RandomNoise(p=0.7),
    T.Normalize(mean=[0.485], std=[0.229]),
])

val_tfms = T.Compose([
    T.Grayscale(num_output_channels=1),
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=[0.485], std=[0.229]),
])

# ----------------- WRAPPER DATASET -----------------
class SplitDataset(Dataset):
    def __init__(self, base_ds, indices, transform):
        self.base = base_ds
        self.indices = list(indices)
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = self.indices[i]
        path, target = self.base.samples[idx]
        img = self.base.loader(path)
        img = self.transform(img)
        return img, target

# ----------------- DATA -----------------
print("\n=== Building Maxwell dataset (ResNet50, strong augmentation) ===")
base_ds = ImageFolder(str(DATA_MAXWELL))
class_to_idx = base_ds.class_to_idx
idx_to_class = {v: k for k, v in class_to_idx.items()}
print("Maxwell classes:", class_to_idx)

n_total = len(base_ds)
n_val = int(n_total * 0.2)
n_train = n_total - n_val
print(f"Total images: {n_total}  → train={n_train}, val={n_val}")

train_idx, val_idx = random_split(
    range(n_total),
    [n_train, n_val],
    generator=torch.Generator().manual_seed(SEED),
)

train_ds = SplitDataset(base_ds, train_idx.indices, transform=train_tfms)
val_ds   = SplitDataset(base_ds, val_idx.indices,   transform=val_tfms)

print(f"Train samples: {len(train_ds)}, Val samples: {len(val_ds)}")

train_loader = DataLoader(train_ds, batch_size=BATCH_TRAIN, shuffle=True, num_workers=0)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_VAL,   shuffle=False, num_workers=0)

# ----------------- MODEL -----------------
def build_resnet50_gray4():
    m = resnet50(weights=None)   # safe for all torchvision versions
    m.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    in_feats = m.fc.in_features
    m.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_feats, 4),
    )
    return m

model = build_resnet50_gray4().to(DEVICE)

# loss + optimizer
criterion = nn.CrossEntropyLoss(label_smoothing=0.05)  # label smoothing ON
optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DEC)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

# ----------------- TENSORBOARD HELPERS -----------------
def plot_confusion(cm, classes):
    fig = plt.figure(figsize=(4, 4))
    plt.imshow(cm, cmap="Blues")
    plt.title("Confusion matrix")
    plt.colorbar()
    ticks = np.arange(len(classes))
    plt.xticks(ticks, classes, rotation=45)
    plt.yticks(ticks, classes)

    thresh = cm.max() / 2
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(
            j,
            i,
            format(cm[i, j], "d"),
            ha="center",
            va="center",
            color="white" if cm[i, j] > thresh else "black",
        )
    plt.tight_layout()
    return fig


@torch.no_grad()
def evaluate(epoch: int):
    model.eval()
    total, correct = 0, 0
    loss_sum = 0.0
    cm = np.zeros((4, 4), dtype=int)

    for x, y in val_loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        logits = model(x)
        loss = criterion(logits, y)

        loss_sum += loss.item() * x.size(0)
        preds = logits.argmax(1)

        for t, p in zip(y.cpu().numpy(), preds.cpu().numpy()):
            cm[t][p] += 1

        correct += (preds == y).sum().item()
        total += x.size(0)

    val_loss = loss_sum / total
    val_acc = correct / total

    # log confusion matrix
    fig = plot_confusion(cm, list(idx_to_class.values()))
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    buf.seek(0)
    writer.add_image(
        "ConfusionMatrix/val", np.array(Image.open(buf)), epoch, dataformats="HWC"
    )
    plt.close(fig)

    return val_loss, val_acc

# ----------------- TRAIN LOOP -----------------
print("\nStarting robustness-oriented fine-tune with ResNet50...")
best_val = float("inf")
best_acc = 0.0
no_improve = 0

use_mixup = True
mixup_alpha = 0.4

for epoch in range(1, EPOCHS + 1):
    model.train()
    total_correct = 0
    total_seen = 0
    epoch_loss = 0.0

    pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}")

    for x, y in pbar:
        x, y = x.to(DEVICE), y.to(DEVICE)

        optimizer.zero_grad()

        if use_mixup:
            x_mixed, y_a, y_b, lam = mixup_data(x, y, alpha=mixup_alpha)
            logits = model(x_mixed)
            loss = mixup_criterion(criterion, logits, y_a, y_b, lam)
        else:
            logits = model(x)
            loss = criterion(logits, y)

        loss.backward()
        optimizer.step()

        preds = logits.argmax(1)
        total_correct += (preds == y).sum().item()
        total_seen += x.size(0)

        epoch_loss += loss.item() * x.size(0)
        pbar.set_postfix(loss=loss.item())

    train_loss = epoch_loss / len(train_ds)
    train_acc = total_correct / total_seen

    val_loss, val_acc = evaluate(epoch)

    # TensorBoard logs
    writer.add_scalar("Loss/train", train_loss, epoch)
    writer.add_scalar("Loss/val", val_loss, epoch)
    writer.add_scalar("Accuracy/train", train_acc, epoch)
    writer.add_scalar("Accuracy/val", val_acc, epoch)
    writer.add_scalar("LR", scheduler.get_last_lr()[0], epoch)

    print(
        f"\nEpoch {epoch}: "
        f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f} | "
        f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f}"
    )

    # Save best on val_loss
    if val_loss < best_val:
        best_val = val_loss
        best_acc = val_acc
        no_improve = 0

        torch.save(
            {
                "arch": "resnet50_gray1",
                "state_dict": model.state_dict(),
                "class_map": {str(v): k for k, v in class_to_idx.items()},
                "img_size": IMG_SIZE,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "epoch": epoch,
            },
            CKPT_OUT,
        )

        print(f"  ✅ Saved new best model to {CKPT_OUT}")
    else:
        no_improve += 1
        print(f"  (no improvement {no_improve}/{PATIENCE})")
        if no_improve >= PATIENCE:
            print("  ⏹ Early stopping.")
            break

    scheduler.step()

print("\nDone ResNet50 training.")
print(f"Best Maxwell50 val accuracy (augmented): {best_acc*100:.2f}%")
print(f"Best val loss: {best_val:.4f}")
print(f"Saved to: {CKPT_OUT}")

writer.close()
