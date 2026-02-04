# src/temperature_scale_maxwell.py

from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.transforms as T
from torchvision.datasets import ImageFolder
from torchvision.models import resnet18

from calibration_utils import compute_ece, plot_reliability_diagram


# ----------------- PATHS -----------------
ROOT = Path("/data/users/zaineb/projects/AutoScanAI2/AutoScanAI")

DATA_ROOT        = ROOT / "data" / "abouali_brain_tumor"
BT_ROOT          = DATA_ROOT / "BT-MRI Dataset" / "BT-MRI Dataset"
CHALLENGE_ROOT   = DATA_ROOT / "Challenging Datasets" / "Challenging Datasets"

PATH_CLEAN_TEST  = BT_ROOT / "Testing"
PATH_NOISY       = CHALLENGE_ROOT / "Noisy Dataset"

MODELS_DIR       = ROOT / "models"
CKPT_MAXWELL_AUG = MODELS_DIR / "autoscanai_resnet18_maxwell_aug_ft.pth"

OUT_DIR          = ROOT / "outputs" / "calibration"

IMG_SIZE = 224
BATCH    = 64

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else ("cuda" if torch.cuda.is_available() else "cpu")
)
print("Device:", DEVICE)


# ----------------- TRANSFORMS & DATA -----------------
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


# ----------------- MODEL LOADING -----------------
def build_resnet18_gray4():
    m = resnet18(weights=None)
    m.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    in_feats = m.fc.in_features
    m.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_feats, 4),
    )
    return m


def load_maxwell_aug(ckpt_path):
    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    state = ckpt["state_dict"]

    # strip "model." prefix if present
    if any(k.startswith("model.") for k in state.keys()):
        stripped = {}
        for k, v in state.items():
            new_k = k[len("model."):] if k.startswith("model.") else k
            stripped[new_k] = v
        state = stripped

    m = build_resnet18_gray4()
    m.load_state_dict(state, strict=True)
    m.to(DEVICE).eval()
    print(f"Loaded MaxwellAug model from {ckpt_path}")
    return m, ckpt


# ----------------- COLLECT LOGITS / LABELS -----------------
@torch.no_grad()
def collect_logits_labels(model, loader):
    all_logits = []
    all_labels = []
    for x, y in loader:
        x = x.to(DEVICE)
        y = y.to(DEVICE)
        logits = model(x)
        all_logits.append(logits)
        all_labels.append(y)
    all_logits = torch.cat(all_logits, dim=0)   # [N,4]
    all_labels = torch.cat(all_labels, dim=0)   # [N]
    return all_logits, all_labels


# ----------------- TEMPERATURE OPTIMIZATION -----------------
def optimize_temperature(logits: torch.Tensor, labels: torch.Tensor):
    """
    Finds optimal temperature T by minimizing NLL on the calibration set.
    We optimize log_T to keep T > 0.
    """
    logits = logits.to(DEVICE)
    labels = labels.to(DEVICE)

    nll_criterion = nn.CrossEntropyLoss().to(DEVICE)

    # Initialize log_T = 0 --> T = 1
    log_T = torch.zeros(1, device=DEVICE, requires_grad=True)

    optimizer = torch.optim.LBFGS([log_T], lr=0.01, max_iter=50)

    def closure():
        optimizer.zero_grad()
        T = torch.exp(log_T)
        scaled_logits = logits / T
        loss = nll_criterion(scaled_logits, labels)
        loss.backward()
        return loss

    print("\nOptimizing temperature...")
    optimizer.step(closure)

    T = torch.exp(log_T).item()
    print(f"Optimal temperature T = {T:.4f}")
    return T


# ----------------- MAIN -----------------
if __name__ == "__main__":
    print("=== Temperature scaling for MaxwellAug on Abouali (clean+noisy) ===")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1) Data
    print("\nBuilding loaders...")
    clean_loader, clean_ds = make_loader(PATH_CLEAN_TEST)
    noisy_loader, noisy_ds = make_loader(PATH_NOISY)

    # 2) Model
    model, ckpt = load_maxwell_aug(CKPT_MAXWELL_AUG)

    # 3) Collect logits/labels for clean + noisy (combined calibration set)
    print("\nCollecting logits/labels on CLEAN set...")
    logits_clean, labels_clean = collect_logits_labels(model, clean_loader)

    print("Collecting logits/labels on NOISY set...")
    logits_noisy, labels_noisy = collect_logits_labels(model, noisy_loader)

    logits_all = torch.cat([logits_clean, logits_noisy], dim=0)
    labels_all = torch.cat([labels_clean, labels_noisy], dim=0)
    print(f"Total calibration samples: {logits_all.size(0)}")

    # 4) ECE BEFORE temperature scaling (on combined set)
    with torch.no_grad():
        probs_before = torch.softmax(logits_all, dim=1)
    ece_before, _ = compute_ece(probs_before, labels_all, n_bins=15)
    print(f"\nECE BEFORE temperature scaling (combined): {ece_before:.4f}")

    # 5) Optimize T
    T_opt = optimize_temperature(logits_all, labels_all)

    # 6) ECE AFTER (combined)
    with torch.no_grad():
        probs_after = torch.softmax(logits_all / T_opt, dim=1)
    ece_after, _ = compute_ece(probs_after, labels_all, n_bins=15)
    print(f"ECE AFTER temperature scaling (combined): {ece_after:.4f}")

    # 7) Also compute reliability diagrams BEFORE/AFTER for CLEAN + NOISY separately
    print("\nComputing reliability diagrams for clean + noisy splits...")

    # Clean split
    with torch.no_grad():
        probs_clean_before = torch.softmax(logits_clean, dim=1)
        probs_clean_after  = torch.softmax(logits_clean / T_opt, dim=1)

    ece_clean_before, bins_clean_before = compute_ece(probs_clean_before, labels_clean, n_bins=15)
    ece_clean_after,  bins_clean_after  = compute_ece(probs_clean_after,  labels_clean, n_bins=15)

    print(f"Clean ECE before: {ece_clean_before:.4f}, after: {ece_clean_after:.4f}")

    plot_reliability_diagram(
        bins_clean_before["bin_conf"],
        bins_clean_before["bin_acc"],
        out_path=OUT_DIR / "reliability_maxwellaug_abouali_clean_before_temp.png",
        title=f"MaxwellAug Clean BEFORE (ECE={ece_clean_before:.3f})",
    )
    plot_reliability_diagram(
        bins_clean_after["bin_conf"],
        bins_clean_after["bin_acc"],
        out_path=OUT_DIR / "reliability_maxwellaug_abouali_clean_after_temp.png",
        title=f"MaxwellAug Clean AFTER (ECE={ece_clean_after:.3f})",
    )

    # Noisy split
    with torch.no_grad():
        probs_noisy_before = torch.softmax(logits_noisy, dim=1)
        probs_noisy_after  = torch.softmax(logits_noisy / T_opt, dim=1)

    ece_noisy_before, bins_noisy_before = compute_ece(probs_noisy_before, labels_noisy, n_bins=15)
    ece_noisy_after,  bins_noisy_after  = compute_ece(probs_noisy_after,  labels_noisy, n_bins=15)

    print(f"Noisy ECE before: {ece_noisy_before:.4f}, after: {ece_noisy_after:.4f}")

    plot_reliability_diagram(
        bins_noisy_before["bin_conf"],
        bins_noisy_before["bin_acc"],
        out_path=OUT_DIR / "reliability_maxwellaug_abouali_noisy_before_temp.png",
        title=f"MaxwellAug Noisy BEFORE (ECE={ece_noisy_before:.3f})",
    )
    plot_reliability_diagram(
        bins_noisy_after["bin_conf"],
        bins_noisy_after["bin_acc"],
        out_path=OUT_DIR / "reliability_maxwellaug_abouali_noisy_after_temp.png",
        title=f"MaxwellAug Noisy AFTER (ECE={ece_noisy_after:.3f})",
    )

    # 8) Save calibrated checkpoint (add 'temperature' key)
    ckpt_calibrated = dict(ckpt)
    ckpt_calibrated["temperature"] = float(T_opt)

    out_ckpt = MODELS_DIR / "autoscanai_resnet18_maxwell_aug_ft_calibrated.pth"
    torch.save(ckpt_calibrated, out_ckpt)
    print(f"\nSaved calibrated checkpoint with T={T_opt:.4f} to {out_ckpt}")

    print("\nDone temperature scaling.")
