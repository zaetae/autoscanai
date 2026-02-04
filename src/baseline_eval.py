# src/baseline_eval.py
from pathlib import Path
import json
import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import ImageFolder
import torchvision.transforms as T
from torchvision.models import resnet18
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    confusion_matrix
)

import matplotlib.pyplot as plt

ROOT = Path("/data/users/zaineb/projects/AutoScanAI2/AutoScanAI")
DATA_MAXWELL = ROOT / "data" / "maxwell_brain_tumor" / "multi_class_dataset"
SPLIT_PATH   = ROOT / "data" / "splits" / "maxwell_splits.json"
CKPT_PATH    = ROOT / "models" / "autoscanai_resnet18_best.pth"
OUT_DIR      = ROOT / "results" / "baseline"
OUT_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = 224
DEVICE = torch.device("cpu")
CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]

# transforms
tfm = T.Compose([
    T.Grayscale(1),
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=[0.485], std=[0.229]),
])

class IndexedDataset(Dataset):
    def __init__(self, base, indices, transform):
        self.base = base
        self.indices = indices
        self.transform = transform

    def __len__(self): return len(self.indices)

    def __getitem__(self, i):
        idx = self.indices[i]
        path, target = self.base.samples[idx]
        img = self.base.loader(path)
        img = self.transform(img)
        return img, target

def build_model():
    m = resnet18(weights=None)
    m.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    in_feats = m.fc.in_features
    m.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_feats, 4),
    )
    return m

if __name__ == "__main__":
    base_ds = ImageFolder(str(DATA_MAXWELL))
    with open(SPLIT_PATH) as f:
        split = json.load(f)

    test_ds = IndexedDataset(base_ds, split["test"], tfm)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0)

    ckpt = torch.load(CKPT_PATH, map_location="cpu")
    state = ckpt["state_dict"]
    model = build_model()
    model.load_state_dict(state, strict=True)
    model.to(DEVICE).eval()

    all_logits = []
    all_labels = []

    with torch.no_grad():
        for x, y in tqdm(test_loader, desc="Eval"):
            x, y = x.to(DEVICE), torch.tensor(y).to(DEVICE)
            logits = model(x)
            all_logits.append(logits.cpu())
            all_labels.append(y.cpu())

    logits = torch.cat(all_logits).numpy()
    labels = torch.cat(all_labels).numpy()
    probs = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
    preds = probs.argmax(axis=1)

    acc = float(accuracy_score(labels, preds))
    cm = confusion_matrix(labels, preds)

    # macro ROC-AUC
    try:
        roc_auc = float(roc_auc_score(labels, probs, multi_class="ovr"))
    except Exception:
        roc_auc = None

    metrics = {
        "accuracy": acc,
        "roc_auc_macro": roc_auc,
        "confusion_matrix": cm.tolist(),
    }

    with open(OUT_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # simple CM plot
    plt.figure(figsize=(4,4))
    plt.imshow(cm, cmap="Blues")
    plt.title("Confusion matrix")
    plt.colorbar()
    plt.xticks(range(4), CLASS_NAMES, rotation=45)
    plt.yticks(range(4), CLASS_NAMES)
    for i in range(4):
        for j in range(4):
            plt.text(j, i, cm[i,j], ha="center", va="center",
                     color="white" if cm[i,j] > cm.max()/2 else "black")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "confusion_matrix.png")
    plt.close()

    print("Saved baseline results to", OUT_DIR)
