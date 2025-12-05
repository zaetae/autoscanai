from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.transforms as T
from torchvision.datasets import ImageFolder
from torchvision.models import resnet18

from dataset_mixed import MixedBrainTumorDataset
from model import BrainTumorNet
from transforms_extra import RandomGaussianNoise

# ------------ PATHS / DEVICE ------------
ROOT = Path(__file__).resolve().parents[1]
DATA_MIXED     = ROOT / "data" / "mixed_brain_tumor_dataset"
DATA_MRI_TEST  = ROOT / "data" / "Testing"
MODELS_DIR     = ROOT / "models"

CKPT_MIXED = MODELS_DIR / "autoscanai_mixed_resnet18_best.pth"
CKPT_MRI   = MODELS_DIR / "autoscanai_resnet18_noise_ft.pth"

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else ("cuda" if torch.cuda.is_available() else "cpu")
)
print("Device:", DEVICE)
IMG_SIZE = 224

# ------------ TRANSFORMS ------------
# clean MRI test
mri_clean_tfms = T.Compose([
    T.Grayscale(num_output_channels=1),
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=[0.485], std=[0.229]),
])

# noisy MRI test (same, but with Gaussian noise BEFORE Normalize)
mri_noisy_tfms = T.Compose([
    T.Grayscale(num_output_channels=1),
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    RandomGaussianNoise(p=0.7, std=0.05),
    T.Normalize(mean=[0.485], std=[0.229]),
])

# clean Mixed
mixed_clean_tfms = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=[0.485], std=[0.229]),
])

# noisy Mixed
mixed_noisy_tfms = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    RandomGaussianNoise(p=0.7, std=0.05),
    T.Normalize(mean=[0.485], std=[0.229]),
])

# ------------ DATASETS / LOADERS ------------
# MRI clean & noisy
mri_clean_ds = ImageFolder(str(DATA_MRI_TEST), transform=mri_clean_tfms)
mri_noisy_ds = ImageFolder(str(DATA_MRI_TEST), transform=mri_noisy_tfms)

mri_clean_loader = DataLoader(mri_clean_ds, batch_size=64, shuffle=False, num_workers=0)
mri_noisy_loader = DataLoader(mri_noisy_ds, batch_size=64, shuffle=False, num_workers=0)

print("MRI test samples:", len(mri_clean_ds))

# Mixed clean & noisy
mixed_clean_ds = MixedBrainTumorDataset(
    root_dir=str(DATA_MIXED),
    transform=mixed_clean_tfms,
    use_masks=False,
)
mixed_noisy_ds = MixedBrainTumorDataset(
    root_dir=str(DATA_MIXED),
    transform=mixed_noisy_tfms,
    use_masks=False,
)

mixed_clean_loader = DataLoader(mixed_clean_ds, batch_size=64, shuffle=False, num_workers=0)
mixed_noisy_loader = DataLoader(mixed_noisy_ds, batch_size=64, shuffle=False, num_workers=0)

print("Mixed samples:", len(mixed_clean_ds))

# ------------ LOAD MODELS ------------
def load_mrimodel():
    ckpt = torch.load(CKPT_MRI, map_location=DEVICE)
    state_dict = ckpt["state_dict"]

    m = resnet18(weights=None)
    m.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    in_feats = m.fc.in_features
    m.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_feats, 4),
    )
    m.load_state_dict(state_dict)
    m.to(DEVICE)
    return m

def load_mixedmodel():
    ckpt = torch.load(CKPT_MIXED, map_location=DEVICE)
    state_dict = ckpt["state_dict"]

    m = BrainTumorNet(num_classes=4).to(DEVICE)
    m.load_state_dict(state_dict)
    return m

criterion = nn.CrossEntropyLoss()

@torch.no_grad()
def eval_model(model, loader, desc):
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
    acc = correct / total
    print(f"[{desc}] loss={loss_sum/total:.4f} | acc={acc*100:.2f}% ({correct}/{total})")

# ------------ RUN EVALS ------------
mri_model   = load_mrimodel()
mixed_model = load_mixedmodel()

print("\n=== MRIModel robustness ===")
eval_model(mri_model, mri_clean_loader, "MRIModel → MRI_Test (clean)")
eval_model(mri_model, mri_noisy_loader, "MRIModel → MRI_Test (noisy)")

print("\n=== MixedModel robustness ===")
eval_model(mixed_model, mixed_clean_loader, "MixedModel → MixedDataset (clean)")
eval_model(mixed_model, mixed_noisy_loader, "MixedModel → MixedDataset (noisy)")
