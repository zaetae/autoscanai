# src/uncertainty_analysis_maxwell.py

from pathlib import Path
import json
import math

import numpy as np
from tqdm import tqdm
from PIL import Image

import torch
import torch.nn as nn
import torchvision.transforms as T
from torchvision.models import resnet18

from calibration_utils import compute_ece, plot_reliability_diagram


# ----------------- PATHS & SETTINGS -----------------
ROOT = Path("/data/users/zaineb/projects/AutoScanAI2/AutoScanAI")

DATA_MAXWELL = ROOT / "data" / "maxwell_brain_tumor" / "multi_class_dataset"
SPLIT_FILE   = ROOT / "data" / "splits" / "maxwell_splits.json"

CKPT_CAL = ROOT / "models" / "autoscanai_resnet18_maxwell_aug_ft_calibrated.pth"

OUT_DIR = ROOT / "results" / "uncertainty" / "maxwell"
OUT_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = 224
CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else ("cuda" if torch.cuda.is_available() else "cpu")
)
print("Device:", DEVICE)


# ----------------- PREPROCESS -----------------
preprocess = T.Compose([
    T.Grayscale(1),
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=[0.485], std=[0.229]),
])


# ----------------- MODEL BUILD & LOAD -----------------
def build_resnet18_gray4() -> nn.Module:
    m = resnet18(weights=None)
    m.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    in_feats = m.fc.in_features
    m.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_feats, 4),
    )
    return m


def load_calibrated_model():
    ckpt = torch.load(CKPT_CAL, map_location="cpu")
    state = ckpt["state_dict"]
    T_cal = float(ckpt.get("temperature", 1.0))

    model = build_resnet18_gray4()
    model.load_state_dict(state, strict=True)
    model.to(DEVICE).eval()

    print(f"Loaded calibrated Maxwell model with T={T_cal:.4f}")
    return model, T_cal


# ----------------- SPLIT LOADER -----------------
def load_test_list():
    with open(SPLIT_FILE, "r") as f:
        data = json.load(f)

    # We saved plain lists under "train", "val", "test"
    test_rel_paths = data["test"]

    # Sanity check: they should all be strings like "glioma/xxx.png"
    if not all(isinstance(x, str) for x in test_rel_paths):
        raise ValueError(
            "ERROR: Test paths in split file must be strings.\n"
            f"First few entries: {test_rel_paths[:5]}"
        )

    print(f"Loaded {len(test_rel_paths)} test paths from {SPLIT_FILE}")
    return test_rel_paths


# ----------------- UNCERTAINTY HELPERS -----------------
def predictive_entropy(probs: np.ndarray) -> float:
    """
    probs: 1D numpy array of length C, sums to 1.
    """
    p = np.clip(probs, 1e-12, 1.0)
    return float(-(p * np.log(p)).sum())


def confidence_buckets(confidences, correct_flags, bucket_edges):
    """
    confidences: 1D np array of shape [N]
    correct_flags: 1D np bool / int array [N]
    bucket_edges: list/array of edges, e.g. [0.0, 0.5, 0.6, ..., 1.0]
    Returns:
        stats: list of dicts with fields:
            "low", "high", "count", "acc", "mean_conf"
    """
    conf = np.array(confidences)
    corr = np.array(correct_flags).astype(int)

    stats = []
    for i in range(len(bucket_edges) - 1):
        lo, hi = bucket_edges[i], bucket_edges[i + 1]
        mask = (conf >= lo) & (conf < hi)

        if mask.sum() == 0:
            stats.append(
                {
                    "low": lo,
                    "high": hi,
                    "count": 0,
                    "acc": None,
                    "mean_conf": None,
                }
            )
            continue

        bucket_conf = conf[mask]
        bucket_corr = corr[mask]

        acc = bucket_corr.mean()
        mean_conf = bucket_conf.mean()

        stats.append(
            {
                "low": float(lo),
                "high": float(hi),
                "count": int(mask.sum()),
                "acc": float(acc),
                "mean_conf": float(mean_conf),
            }
        )
    return stats


# ----------------- MAIN -----------------
def main():
    model, T_cal = load_calibrated_model()
    test_rel_paths = load_test_list()

    all_probs = []
    all_labels = []
    all_conf = []
    all_entropy = []
    all_correct = []

    for rel_path in tqdm(test_rel_paths, desc="Evaluating test set"):
        rel_path = Path(rel_path)
        full_path = DATA_MAXWELL / rel_path

        # Infer label from folder name (glioma/meningioma/notumor/pituitary)
        class_name = rel_path.parent.name
        try:
            label = CLASS_NAMES.index(class_name)
        except ValueError:
            raise ValueError(f"Unknown class folder '{class_name}' in path {rel_path}")

        img = Image.open(full_path).convert("L")
        x = preprocess(img).unsqueeze(0).to(DEVICE)  # [1,1,224,224]

        with torch.no_grad():
            logits = model(x)  # raw logits
            probs_t = torch.softmax(logits / T_cal, dim=1)[0]  # calibrated probs

        probs = probs_t.cpu().numpy()
        pred = int(probs.argmax())
        conf = float(probs[pred])
        ent = predictive_entropy(probs)

        all_probs.append(probs)
        all_labels.append(label)
        all_conf.append(conf)
        all_entropy.append(ent)
        all_correct.append(int(pred == label))

    all_probs = np.stack(all_probs, axis=0)          # [N,4]
    all_labels_np = np.array(all_labels)             # [N]
    all_conf = np.array(all_conf)                    # [N]
    all_entropy = np.array(all_entropy)              # [N]
    all_correct = np.array(all_correct)              # [N]

    # ----- ECE + reliability diagram -----
    probs_torch = torch.from_numpy(all_probs)
    labels_torch = torch.from_numpy(all_labels_np)

    ece, bin_info = compute_ece(probs_torch, labels_torch, n_bins=15)
    print(f"\nECE (Maxwell, calibrated): {ece:.6f}")

    rel_plot_path = OUT_DIR / "reliability_maxwell_calibrated.png"
    plot_reliability_diagram(
        bin_conf=bin_info["bin_conf"],
        bin_acc=bin_info["bin_acc"],
        out_path=rel_plot_path,
        title="Maxwell (calibrated) – Reliability Diagram",
    )
    print(f"Saved reliability diagram to: {rel_plot_path}")

    # ----- Confidence buckets (e.g. 0.0–0.5, 0.5–0.6, ..., 0.9–1.0) -----
    bucket_edges = [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01]
    bucket_stats = confidence_buckets(all_conf, all_correct, bucket_edges)

    # ----- Save summary JSON -----
    summary = {
        "ece": float(ece),
        "n_samples": int(len(all_probs)),
        "mean_confidence": float(all_conf.mean()),
        "mean_entropy": float(all_entropy.mean()),
        "buckets": bucket_stats,
    }

    out_json = OUT_DIR / "uncertainty_summary_maxwell.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved uncertainty summary to: {out_json}")
    print("\nDone uncertainty analysis for Maxwell.")


if __name__ == "__main__":
    main()
