from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import torchvision.transforms as T
from torchvision.transforms import InterpolationMode
from torchvision.models import resnet18

from dataset_mixed import MixedBrainTumorDataset

ROOT       = Path(__file__).resolve().parents[1]
DATA_DIR   = ROOT / "data" / "mixed_brain_tumor_dataset"
MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True, parents=True)

IMG_SIZE    = 224
BATCH_TRAIN = 32
BATCH_VAL   = 64
EPOCHS      = 5          # small fine-tune
LR          = 1e-4       # lower LR for fine-tune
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
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.RandomRotation(15, interpolation=InterpolationMode.BILINEAR),
    T.RandomHorizontalFlip(0.5),
    T.ToTensor(),
    T.Normalize(mean=[0.485], std=[0.229]),
])

val_tfms = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=[0.485], std=[0.229]),
])

# ------------- dataset / loaders -------------
full_ds = MixedBrainTumorDataset(
    root_dir=str(DATA_DIR),
    transform=None,
    use_masks=False,
)
num_classes = len(full_ds.class_to_idx)
print("Detected classes:", full_ds.class_to_idx)

val_ratio = 0.2
val_len   = int(len(full_ds) * val_ratio)
train_len = len(full_ds) - val_len
train_base, val_base = random_split(full_ds, [train_len, val_len])

class TransformWrapper(torch.utils.data.Dataset):
    def __init__(self, base, tfm):
        self.base = base
        self.tfm  = tfm
    def __len__(self): return len(self.base)
    def __getitem__(self, i):
        img, label = self.base[i]
        return self.tfm(img), label

train_ds = TransformWrapper(train_base, train_tfms)
val_ds   = TransformWrapper(val_base,   val_tfms)

train_loader = DataLoader(train_ds, batch_size=BATCH_TRAIN, shuffle=True,  num_workers=0)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_VAL,   shuffle=False, num_workers=0)

print(f"Train samples: {len(train_ds)}, Val samples: {len(val_ds)}")

# ------------- load MRI model (raw ResNet18) -------------
mri_ckpt_path = MODELS_DIR / "autoscanai_resnet18_best.pth"
ckpt = torch.load(mri_ckpt_path, map_location=DEVICE)
state_dict = ckpt["state_dict"]

model = resnet18(weights=None)
model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
in_feats = model.fc.in_features
model.fc = nn.Sequential(
    nn.Dropout(0.3),
    nn.Linear(in_feats, num_classes),   # 4 classes
)
model.load_state_dict(state_dict)  # warm start from MRI weights
model.to(DEVICE)
print("Loaded MRI weights into ResNet18 and will fine-tune on Mixed dataset")

criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DEC)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

@torch.no_grad()
def evaluate(loader, desc=""):
    model.eval()
    total, correct, loss_sum = 0, 0, 0.0
    for x, y in loader:
        x = x.to(DEVICE)
        y = y.to(DEVICE)
        logits = model(x)
        loss = criterion(logits, y)
        loss_sum += loss.item() * x.size(0)
        preds = logits.argmax(1)
        correct += (preds == y).sum().item()
        total += x.size(0)
    print(f"[{desc}] loss={loss_sum/total:.4f} | acc={correct/total*100:.2f}% "
          f"({correct}/{total})")

for epoch in range(1, EPOCHS+1):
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
    print(f"Epoch {epoch}/{EPOCHS}: train_loss={train_loss:.4f}")
    evaluate(val_loader, desc=f"Val epoch {epoch}")

# save fine-tuned model
out_path = MODELS_DIR / "autoscanai_resnet18_ft_on_mixed.pth"
torch.save({"state_dict": model.state_dict()}, out_path)
print("Saved fine-tuned MRI model (now adapted to Mixed) to", out_path)
