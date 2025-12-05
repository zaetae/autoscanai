
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import torchvision.transforms as T
from torchvision.datasets import ImageFolder
from torchvision.models import resnet18

# -------- PATHS / SETTINGS --------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR   = ROOT / "data" / "maxwell_brain_tumor" / "multi_class_dataset"
MODELS_DIR = ROOT / "models"

CKPT_BASE = MODELS_DIR / "autoscanai_resnet18_best.pth"           # original MRI model
CKPT_OUT  = MODELS_DIR / "autoscanai_resnet18_maxwell_ft.pth"     # fine-tuned model

IMG_SIZE    = 224
BATCH_TRAIN = 32
BATCH_VAL   = 64
EPOCHS      = 10
LR          = 1e-4     # small LR for fine-tuning
WEIGHT_DEC  = 1e-4
VAL_SPLIT   = 0.2      # 80% train / 20% val
SEED        = 42

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else ("cuda" if torch.cuda.is_available() else "cpu")
)
print("Device:", DEVICE)

torch.manual_seed(SEED)

# -------- TRANSFORMS --------
train_tfms = T.Compose([
    T.Grayscale(num_output_channels=1),
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.RandomRotation(15),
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

# -------- DATASET / SPLIT --------
full_ds = ImageFolder(str(DATA_DIR), transform=train_tfms)
class_to_idx = full_ds.class_to_idx
print("Maxwell dataset classes:", class_to_idx)

n_total = len(full_ds)
n_val   = int(n_total * VAL_SPLIT)
n_train = n_total - n_val

train_ds, val_ds = random_split(
    full_ds,
    [n_train, n_val],
    generator=torch.Generator().manual_seed(SEED),
)

# IMPORTANT: val should not have augmentation transforms
val_ds.dataset.transform = val_tfms

train_loader = DataLoader(train_ds, batch_size=BATCH_TRAIN,
                          shuffle=True, num_workers=0)
val_loader   = DataLoader(val_ds, batch_size=BATCH_VAL,
                          shuffle=False, num_workers=0)

print(f"Train samples: {n_train}, Val samples: {n_val}")

# -------- LOAD BASE MRI MODEL --------
ckpt = torch.load(CKPT_BASE, map_location=DEVICE)
state_dict = ckpt["state_dict"]

model = resnet18(weights=None)
model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)

in_feats = model.fc.in_features
model.fc = nn.Sequential(
    nn.Dropout(0.3),
    nn.Linear(in_feats, 4),
)

model.load_state_dict(state_dict)
model.to(DEVICE)

print(f"Loaded base MRI model from {CKPT_BASE}")

criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DEC)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)


@torch.no_grad()
def evaluate(loader, desc=""):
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
    acc = correct / total
    print(f"[{desc}] loss={loss_sum/total:.4f} | acc={acc*100:.2f}% ({correct}/{total})")
    return acc


print("\nBefore fine-tune on Maxwell dataset:")
evaluate(val_loader, "Base MRI model → Maxwell val")

# -------- FINE-TUNE LOOP --------
best_acc = 0.0

for epoch in range(1, EPOCHS + 1):
    model.train()
    epoch_loss = 0.0

    for x, y in train_loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item() * x.size(0)

    scheduler.step()
    train_loss = epoch_loss / n_train
    print(f"\nEpoch {epoch}/{EPOCHS}: train_loss={train_loss:.4f}")
    val_acc = evaluate(val_loader, f"MRI+Maxwell model → Maxwell val")

    if val_acc > best_acc:
        best_acc = val_acc
        torch.save(
            {
                "state_dict": model.state_dict(),
                "class_map": {v: k for k, v in class_to_idx.items()},
            },
            CKPT_OUT,
        )
        print(f"  ✅ Saved new best fine-tuned model to {CKPT_OUT}")

print("\nDone fine-tuning on Maxwell dataset.")
print(f"Best val accuracy on Maxwell: {best_acc*100:.2f}%")
