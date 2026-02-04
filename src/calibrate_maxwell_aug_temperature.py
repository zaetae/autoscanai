# ============================================
# calibrate_maxwell_aug_temperature.py
# Re-calibrate Maxwell-aug model with temperature scaling
# ============================================

import random
from pathlib import Path

import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, random_split
import torchvision.transforms as T
from torchvision.datasets import ImageFolder
from torchvision.models import resnet18

# ----------------- SETTINGS -----------------
ROOT = Path("/data/users/zaineb/projects/AutoScanAI2/AutoScanAI")

DATA_MAXWELL = ROOT / "data" / "maxwell_brain_tumor" / "multi_class_dataset"
MODELS_DIR   = ROOT / "models"
CKPT_IN      = MODELS_DIR / "autoscanai_resnet18_maxwell_aug_ft.pth"
CKPT_OUT     = MODELS_DIR / "autoscanai_resnet18_maxwell_aug_ft_calibrated.pth"

IMG_SIZE  = 224
BATCH_VAL = 64
VAL_SPLIT = 0.2
SEED      = 42

DEVICE = torch.device("cpu")  # calibration is small, CPU is fine

torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

# ----------------- DATA (reuse Maxwell val split) -----------------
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

val_tfms = T.Compose([
    T.Grayscale(num_output_channels=1),
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=[0.485], std=[0.229]),
])

print("Building Maxwell validation set for calibration...")
base_ds = ImageFolder(str(DATA_MAXWELL))
n_total = len(base_ds)
n_val = int(n_total * VAL_SPLIT)
n_train = n_total - n_val

train_idx, val_idx = random_split(
    range(n_total),
    [n_train, n_val],
    generator=torch.Generator().manual_seed(SEED),
)

val_ds = SplitDataset(base_ds, val_idx.indices, transform=val_tfms)
val_loader = DataLoader(val_ds, batch_size=BATCH_VAL, shuffle=False, num_workers=0)
print(f"Calibration samples: {len(val_ds)}")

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

print(f"\nLoading MaxwellAug model from {CKPT_IN}")
ckpt = torch.load(CKPT_IN, map_location="cpu")
state = ckpt["state_dict"]

model = build_resnet18_gray4().to(DEVICE)
model.load_state_dict(state, strict=True)
model.eval()

criterion = nn.CrossEntropyLoss()

# ----------------- Collect logits & labels -----------------
all_logits = []
all_labels = []

with torch.no_grad():
    for x, y in tqdm(val_loader, desc="Collecting logits"):
        x = x.to(DEVICE)
        logits = model(x)  # [B,4]
        all_logits.append(logits.cpu())
        all_labels.append(y)

all_logits = torch.cat(all_logits, dim=0)  # [N,4]
all_labels = torch.cat(all_labels, dim=0)  # [N]
print(f"Collected logits for N={all_logits.size(0)} samples.")

# ----------------- Temperature scaling -----------------
class ModelWithTemperature(nn.Module):
    def __init__(self, logits):
        super().__init__()
        self.logits = logits
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self):
        # logits / T
        return self.logits / self.temperature

def nll_loss_with_T(logits_over_T, labels):
    return criterion(logits_over_T, labels)

temp_model = ModelWithTemperature(all_logits.clone())
optimizer = torch.optim.LBFGS([temp_model.temperature], lr=0.01, max_iter=100)

print("\nOptimizing temperature T...")
def closure():
    optimizer.zero_grad()
    logits_over_T = temp_model()
    loss = nll_loss_with_T(logits_over_T, all_labels)
    loss.backward()
    return loss

optimizer.step(closure)

T_opt = temp_model.temperature.item()
print(f"\nOptimal temperature T = {T_opt:.4f}")

# ----------------- Save calibrated checkpoint -----------------
new_ckpt = {
    "arch": ckpt.get("arch", "resnet18_gray1"),
    "state_dict": state,
    "class_map": ckpt.get("class_map", None),
    "img_size": ckpt.get("img_size", IMG_SIZE),
    "val_loss": ckpt.get("val_loss", None),
    "val_acc": ckpt.get("val_acc", None),
    "epoch": ckpt.get("epoch", None),
    "temperature": float(T_opt),
}

torch.save(new_ckpt, CKPT_OUT)
print(f"Saved calibrated model with T={T_opt:.4f} to {CKPT_OUT}")
