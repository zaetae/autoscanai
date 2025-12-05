# src/test_ensemble_crossdomain.py

from pathlib import Path
import random

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
import torchvision.transforms as T
from torchvision.datasets import ImageFolder
from torchvision.models import resnet18

from dataset_mixed import MixedBrainTumorDataset  

# ----------------- SETTINGS -----------------
ROOT = Path(__file__).resolve().parents[1]

DATA_MRI_TEST   = ROOT / "data" / "Testing"
DATA_MIXED_ROOT = ROOT / "data" / "mixed_brain_tumor_dataset"
DATA_MAXWELL    = ROOT / "data" / "maxwell_brain_tumor" / "multi_class_dataset"

MODELS_DIR = ROOT / "models"

CKPT_MRI        = MODELS_DIR / "autoscanai_resnet18_best.pth"
CKPT_MIXED      = MODELS_DIR / "autoscanai_mixed_resnet18_best.pth"
CKPT_MAXWELL_FT = MODELS_DIR / "autoscanai_resnet18_maxwell_ft.pth"

IMG_SIZE      = 224
BATCH         = 64
SAMPLE_PER_DS = None   

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else ("cuda" if torch.cuda.is_available() else "cpu")
)
print("Device:", DEVICE)

# ----------------- TRANSFORMS -----------------
base_tfms = T.Compose([
    T.Grayscale(num_output_channels=1),
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=[0.485], std=[0.229]),
])

mixed_tfms = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=[0.485], std=[0.229]),
])

# ----------------- DATASETS -----------------
print("\n=== Building datasets ===")

# MRI test
mri_ds = ImageFolder(str(DATA_MRI_TEST), transform=base_tfms)
print("MRI_Test samples:", len(mri_ds), "classes:", mri_ds.class_to_idx)

# Mixed dataset
mixed_ds = MixedBrainTumorDataset(
    root_dir=str(DATA_MIXED_ROOT),
    transform=mixed_tfms,
    use_masks=False,
)
print("Mixed samples:", len(mixed_ds))

# Maxwell dataset
maxwell_ds = ImageFolder(str(DATA_MAXWELL), transform=base_tfms)
print("Maxwell samples:", len(maxwell_ds), "classes:", maxwell_ds.class_to_idx)

all_datasets = {
    "MRI_Test": mri_ds,
    "Mixed": mixed_ds,
    "Maxwell": maxwell_ds,
}

def maybe_subset(ds, name):
    if SAMPLE_PER_DS is None or SAMPLE_PER_DS >= len(ds):
        return ds
    idxs = random.sample(range(len(ds)), SAMPLE_PER_DS)
    print(f"  -> Using random subset of {SAMPLE_PER_DS} from {name}")
    return Subset(ds, idxs)

for name in list(all_datasets.keys()):
    all_datasets[name] = maybe_subset(all_datasets[name], name)

loaders = {
    name: DataLoader(ds, batch_size=BATCH, shuffle=False, num_workers=0)
    for name, ds in all_datasets.items()
}

# ----------------- MODEL BUILD / LOAD -----------------
def build_resnet18_gray4():
    m = resnet18(weights=None)
    m.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    in_feats = m.fc.in_features
    m.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_feats, 4),
    )
    return m

def load_model(ckpt_path, label):
    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    state = ckpt["state_dict"]

    # Handle checkpoints saved 
    needs_strip = any(k.startswith("model.") for k in state.keys())
    if needs_strip:
        stripped = {}
        for k, v in state.items():
            if k.startswith("model."):
                new_k = k[len("model."):]  
            else:
                new_k = k
            stripped[new_k] = v
        state = stripped

    m = build_resnet18_gray4()
    m.load_state_dict(state, strict=True)
    m.to(DEVICE).eval()
    print(f"Loaded {label} model from {ckpt_path}")
    return m

models = {
    "MRI":        load_model(CKPT_MRI, "MRI"),
    "Mixed":      load_model(CKPT_MIXED, "Mixed"),
    "MaxwellFT":  load_model(CKPT_MAXWELL_FT, "MaxwellFT"),
}

criterion = nn.CrossEntropyLoss()

# ----------------- SINGLE-MODEL EVAL -----------------
@torch.no_grad()
def evaluate_single(model, loader):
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
    if total == 0:
        return float("nan"), 0.0
    return loss_sum / total, correct / total

# ----------------- ENSEMBLE EVAL -----------------
@torch.no_grad()
def evaluate_ensemble(model_list, loader, weights=None):
    for m in model_list:
        m.eval()

    if weights is None:
        weights = [1.0] * len(model_list)
    weights = torch.tensor(weights, dtype=torch.float32, device=DEVICE)
    weights = weights / weights.sum()

    total, correct, loss_sum = 0, 0, 0.0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)

        probs_list = []
        for m in model_list:
            logits = m(x)
            probs = torch.softmax(logits, dim=1)
            probs_list.append(probs)

        all_probs = torch.stack(probs_list, dim=0)      
        w = weights.view(-1, 1, 1)                       
        ensemble_probs = (all_probs * w).sum(dim=0)      
        ensemble_logits = torch.log(ensemble_probs + 1e-12)

        loss = criterion(ensemble_logits, y)
        loss_sum += loss.item() * x.size(0)

        preds = ensemble_probs.argmax(1)
        correct += (preds == y).sum().item()
        total += x.size(0)

    if total == 0:
        return float("nan"), 0.0
    return loss_sum / total, correct / total

# ----------------- RUN CROSS-DOMAIN TEST -----------------
print("\n=== Single-model results (all models × all datasets) ===")
for model_name, model_obj in models.items():
    for ds_name, loader in loaders.items():
        loss, acc = evaluate_single(model_obj, loader)
        print(f"[{model_name:9s} → {ds_name:8s}] loss={loss:.4f} | acc={acc*100:.2f}%")

print("\n=== Ensemble results (MRI + Mixed + MaxwellFT) ===")
ensemble_models = [models["MRI"], models["Mixed"], models["MaxwellFT"]]

# I can change weights later if needed
for ds_name, loader in loaders.items():
    loss, acc = evaluate_ensemble(ensemble_models, loader, weights=[1.0, 1.0, 3.0])
    print(f"[Ensemble  → {ds_name:8s}] loss={loss:.4f} | acc={acc*100:.2f}%")
