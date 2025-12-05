# src/train_ft_mri_with_noise.py

from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import torchvision.transforms as T
from torchvision.datasets import ImageFolder
from torchvision.models import resnet18

from transforms_extra import RandomGaussianNoise  # you already have this

ROOT = Path(__file__).resolve().parents[1]
TRAIN_DIR = ROOT / "data" / "Training"
TEST_DIR  = ROOT / "data" / "Testing"
MODELS_DIR = ROOT / "models"

CKPT_IN  = MODELS_DIR / "autoscanai_resnet18_best.pth"
CKPT_OUT = MODELS_DIR / "autoscanai_resnet18_noise_ft.pth"

IMG_SIZE    = 224
BATCH_TRAIN = 32
BATCH_VAL   = 64
EPOCHS      = 5        # "train the model a little"
LR          = 1e-4     # small LR for fine-tune
WEIGHT_DEC  = 1e-4
SEED        = 42

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else ("cuda" if torch.cuda.is_available() else "cpu")
)
print("Device:", DEVICE)

torch.manual_seed(SEED)

# ------------- transforms -------------
train_tfms = T.Compose([
    T.Grayscale(num_output_channels=1),
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.RandomRotation(15),
    T.RandomHorizontalFlip(0.5),
    T.ToTensor(),
    RandomGaussianNoise(p=0.7, std=0.05),  # <= noise *only* on train
    T.Normalize(mean=[0.485], std=[0.229]),
])

val_tfms = T.Compose([
    T.Grayscale(num_output_channels=1),
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=[0.485], std=[0.229]),
])

# ------------- datasets ----------------
full_train_ds = ImageFolder(str(TRAIN_DIR), transform=train_tfms)
val_ds        = ImageFolder(str(TEST_DIR),  transform=val_tfms)

# (optional) split a small val from train instead of using test
# but using TEST_DIR as "val" here is fine for quick fine-tune
train_loader = DataLoader(full_train_ds, batch_size=BATCH_TRAIN,
                          shuffle=True, num_workers=0)
val_loader   = DataLoader(val_ds, batch_size=BATCH_VAL,
                          shuffle=False, num_workers=0)

print("Train samples:", len(full_train_ds))
print("Val samples (MRI test):", len(val_ds))
print("Classes:", full_train_ds.class_to_idx)

# ------------- load base MRI model -------------
ckpt = torch.load(CKPT_IN, map_location=DEVICE)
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

print(f"Loaded base MRI model from {CKPT_IN}")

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

print("\nBefore fine-tune:")
evaluate(val_loader, "MRIModel (base) → MRI_Test (clean)")

# ------------- fine-tune loop -------------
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
    train_loss = epoch_loss / len(full_train_ds)
    print(f"\nEpoch {epoch}/{EPOCHS}: train_loss={train_loss:.4f}")
    evaluate(val_loader, f"After epoch {epoch} → MRI_Test (clean)")

# ------------- save fine-tuned model -------------
torch.save({"state_dict": model.state_dict()}, CKPT_OUT)
print(f"\nSaved noise-aware MRI model to {CKPT_OUT}")
