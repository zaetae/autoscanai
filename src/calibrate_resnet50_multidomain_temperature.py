# src/calibrate_resnet50_multidomain_temperature.py

import json
from pathlib import Path

import numpy as np
from tqdm import tqdm
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from torchvision.models import resnet50

from calibration_utils import compute_ece

ROOT = Path("/data/users/zaineb/projects/AutoScanAI2/AutoScanAI")
SPLIT_FILE = ROOT / "data" / "splits" / "multidomain_resnet50.json"

MODELS_DIR = ROOT / "models"
CKPT_IN = MODELS_DIR / "autoscanai_resnet50_multidomain_aug_ft.pth"
CKPT_OUT = MODELS_DIR / "autoscanai_resnet50_multidomain_aug_ft_calibrated.pth"

IMG_SIZE = 224
BATCH_VAL = 64

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else ("cuda" if torch.cuda.is_available() else "cpu")
)
print("Device:", DEVICE)


val_tfms = T.Compose(
    [
        T.Grayscale(),
        T.Resize((IMG_SIZE, IMG_SIZE)),
        T.ToTensor(),
        T.Normalize(mean=[0.485], std=[0.229]),
    ]
)


class MultiDomainValDataset(Dataset):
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

        img = Image.open(img_path).convert("L")
        img = self.transform(img)
        return img, label


def build_resnet50_gray4():
    m = resnet50(weights=None)
    m.conv1 = torch.nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    in_feats = m.fc.in_features
    m.fc = torch.nn.Sequential(
        torch.nn.Dropout(0.3),
        torch.nn.Linear(in_feats, 4),
    )
    return m


def main():
    # Load split file
    with open(SPLIT_FILE, "r") as f:
        data = json.load(f)

    items = data["items"]
    val_idx = data["splits"]["val"]

    print(f"Calibration samples: {len(val_idx)}")

    val_ds = MultiDomainValDataset(items, val_idx, transform=val_tfms)
    val_loader = DataLoader(val_ds, batch_size=BATCH_VAL, shuffle=False, num_workers=0)

    # Load model
    print(f"\nLoading multi-domain ResNet50 model from {CKPT_IN}")
    model = build_resnet50_gray4()
    ckpt = torch.load(CKPT_IN, map_location="cpu")
    state = ckpt.get("state_dict", ckpt)
    model.load_state_dict(state, strict=True)
    model.to(DEVICE).eval()

    all_logits = []
    all_labels = []

    with torch.no_grad():
        for x, y in tqdm(val_loader, desc="Collecting logits"):
            x = x.to(DEVICE)
            y = y.to(DEVICE)

            logits = model(x)
            all_logits.append(logits.cpu())
            all_labels.append(y.cpu())

    logits = torch.cat(all_logits, dim=0)  # [N,4]
    labels = torch.cat(all_labels, dim=0)  # [N]

    probs_before = torch.softmax(logits, dim=1)
    ece_before, _ = compute_ece(probs_before, labels, n_bins=15)
    print(f"\nECE before calibration: {ece_before:.4f}")

    # Temperature optimization
    T = torch.nn.Parameter(torch.ones(1, device=DEVICE))
    optimizer = torch.optim.LBFGS([T], lr=0.1, max_iter=50)

    logits_device = logits.to(DEVICE)
    labels_device = labels.to(DEVICE)

    nll_criterion = nn.CrossEntropyLoss()

    def closure():
        optimizer.zero_grad()
        scaled_logits = logits_device / T
        loss = nll_criterion(scaled_logits, labels_device)
        loss.backward()
        return loss

    print("\nOptimizing temperature T...")
    optimizer.step(closure)

    T_opt = T.detach().item()
    print(f"\nOptimal temperature T = {T_opt:.4f}")

    probs_after = torch.softmax(logits_device / T.detach(), dim=1)
    ece_after, _ = compute_ece(probs_after, labels_device, n_bins=15)
    print(f"ECE after calibration: {ece_after:.4f}")

    # Save calibrated checkpoint
    ckpt_out = {
        "state_dict": state,
        "temperature": float(T_opt),
    }
    torch.save(ckpt_out, CKPT_OUT)
    print(f"Saved calibrated model with T={T_opt:.4f} to {CKPT_OUT}")
    print("\nDone multi-domain ResNet50 calibration.")


if __name__ == "__main__":
    main()