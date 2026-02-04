# src/eval_abouali_ensemble.py

from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.transforms as T
from torchvision.datasets import ImageFolder
from torchvision.models import resnet18
import numpy as np

# ----------------- PATHS -----------------
ROOT = Path("/data/users/zaineb/projects/AutoScanAI2/AutoScanAI")

DATA_ROOT        = ROOT / "data" / "abouali_brain_tumor"
BT_ROOT          = DATA_ROOT / "BT-MRI Dataset" / "BT-MRI Dataset"
CHALLENGE_ROOT   = DATA_ROOT / "Challenging Datasets" / "Challenging Datasets"

PATH_CLEAN_TEST  = BT_ROOT / "Testing"
PATH_BLURRED     = CHALLENGE_ROOT / "Blurred Dataset"
PATH_NOISY       = CHALLENGE_ROOT / "Noisy Dataset"
PATH_MOTION      = CHALLENGE_ROOT / "Patient Motion Artifact Dataset"

MODELS_DIR       = ROOT / "models"
CKPT_MRI         = MODELS_DIR / "autoscanai_resnet18_best.pth"
CKPT_MIXED       = MODELS_DIR / "autoscanai_mixed_resnet18_best.pth"
CKPT_MAXWELL_FT  = MODELS_DIR / "autoscanai_resnet18_maxwell_aug_ft.pth"

IMG_SIZE = 224
BATCH    = 64

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else ("cuda" if torch.cuda.is_available() else "cpu")
)
print("Device:", DEVICE)
print("Clean test path:", PATH_CLEAN_TEST)
print("Blurred path   :", PATH_BLURRED)
print("Noisy path     :", PATH_NOISY)
print("Motion path    :", PATH_MOTION)

# ----------------- TRANSFORMS -----------------
tfms = T.Compose([
    T.Grayscale(num_output_channels=1),
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=[0.485], std=[0.229]),
])

def make_loader(path):
    ds = ImageFolder(str(path), transform=tfms)
    print(f"  -> {path} | samples={len(ds)} | classes={ds.class_to_idx}")
    loader = DataLoader(ds, batch_size=BATCH, shuffle=False, num_workers=0)
    return loader, ds

# ----------------- MODEL LOADING (same style as test_ensemble_crossdomain) -----------------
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

    # handle "model." prefix (mixed model)
    if any(k.startswith("model.") for k in state.keys()):
        stripped = {}
        for k, v in state.items():
            new_k = k[len("model."):] if k.startswith("model.") else k
            stripped[new_k] = v
        state = stripped

    m = build_resnet18_gray4()
    m.load_state_dict(state, strict=True)
    m.to(DEVICE).eval()
    print(f"Loaded {label} model from {ckpt_path}")
    return m

m_mri       = load_model(CKPT_MRI, "MRI")
m_mixed     = load_model(CKPT_MIXED, "Mixed")
m_maxwellft = load_model(CKPT_MAXWELL_FT, "MaxwellFT")

models = {
    "MRI": m_mri,
    "Mixed": m_mixed,
    "MaxwellFT": m_maxwellft,
}

# ----------------- ENSEMBLE EVAL -----------------
criterion = nn.CrossEntropyLoss()

@torch.no_grad()
def eval_single(model, loader):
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
    return loss_sum / total, correct / total

@torch.no_grad()
def eval_ensemble(model_dict, loader, weights=None):
    model_list = list(model_dict.values())
    for m in model_list:
        m.eval()

    if weights is None:
        weights = [1.0] * len(model_list)
    w = torch.tensor(weights, dtype=torch.float32, device=DEVICE)
    w = w / w.sum()

    total, correct, loss_sum = 0, 0, 0.0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)

        probs_list = []
        for m in model_list:
            logits = m(x)
            probs = torch.softmax(logits, dim=1)
            probs_list.append(probs)

        probs_stack = torch.stack(probs_list, dim=0)     
        w_view = w.view(-1, 1, 1)
        ens_probs = (probs_stack * w_view).sum(dim=0)    

        ens_logits = torch.log(ens_probs + 1e-12)
        loss = criterion(ens_logits, y)
        loss_sum += loss.item() * x.size(0)

        preds = ens_probs.argmax(1)
        correct += (preds == y).sum().item()
        total += x.size(0)

    return loss_sum / total, correct / total

# ----------------- RUN EVALS -----------------
def run_on_split(name, path):
    print(f"\n=== Evaluating on {name} ===")
    loader, ds = make_loader(path)

    # single models
    for mdl_name, mdl in models.items():
        loss, acc = eval_single(mdl, loader)
        print(f"[{mdl_name:9s} → {name:8s}] loss={loss:.4f} | acc={acc*100:.2f}%")

    # ensemble (weights 1,1,3 as before)
    loss, acc = eval_ensemble(models, loader, weights=[1.0, 1.0, 3.0])
    print(f"[Ensemble  → {name:8s}] loss={loss:.4f} | acc={acc*100:.2f}% (n={len(ds)})")

print("\nRunning Abouali robustness benchmark...")

run_on_split("CleanTest", PATH_CLEAN_TEST)
run_on_split("Blurred",   PATH_BLURRED)
run_on_split("Noisy",     PATH_NOISY)
run_on_split("Motion",    PATH_MOTION)

print("\nDone.")
