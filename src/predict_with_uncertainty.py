# src/predict_with_uncertainty_maxwell.py
#
# DEPRECATION NOTICE (2026-01-26):
# This module is superseded by uncertainty_utils.py (for app integration)
# and uncertainty_quantification.py (for advanced uncertainty estimation).
# Kept for backward compatibility. New code should import from:
#   - uncertainty_utils.predictive_entropy (for basic entropy)
#   - uncertainty_quantification.estimate_uncertainty (for full uncertainty)

from __future__ import annotations
import warnings

warnings.warn(
    "predict_with_uncertainty is deprecated. Use uncertainty_utils or "
    "uncertainty_quantification instead.",
    DeprecationWarning,
    stacklevel=2
)
from pathlib import Path
from typing import Union, Dict

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torchvision.transforms as T
from torchvision.models import resnet18

# ------------ Paths & settings ------------
ROOT = Path("/data/users/zaineb/projects/AutoScanAI2/AutoScanAI")
MODELS_DIR = ROOT / "models"
CKPT_CAL = MODELS_DIR / "autoscanai_resnet18_maxwell_aug_ft_calibrated.pth"

IMG_SIZE = 224
DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else ("cuda" if torch.cuda.is_available() else "cpu")
)

CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]


# ------------ Preprocess ------------
_preprocess = T.Compose([
    T.Grayscale(num_output_channels=1),
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=[0.485], std=[0.229]),
])


def preprocess_pil(img: Image.Image) -> torch.Tensor:
    """Convert PIL image -> tensor [1,1,224,224] on DEVICE."""
    x = _preprocess(img).unsqueeze(0)  # [1,1,H,W]
    return x.to(DEVICE)


# ------------ Model definition & loading ------------
def build_resnet18_gray4() -> nn.Module:
    """ResNet-18 with 1 input channel and 4-way output."""
    m = resnet18(weights=None)
    m.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    in_feats = m.fc.in_features
    m.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_feats, 4),
    )
    return m


def load_maxwell_calibrated():
    """Load calibrated Maxwell model + temperature T."""
    ckpt = torch.load(CKPT_CAL, map_location=DEVICE)
    state = ckpt["state_dict"]
    T_cal = float(ckpt.get("temperature", 1.0))

    model = build_resnet18_gray4()
    model.load_state_dict(state, strict=True)
    model.to(DEVICE).eval()

    return model, T_cal


# ------------ Uncertainty metrics ------------
def predictive_entropy(probs: np.ndarray) -> float:
    """
    H(p) = -sum_i p_i log(p_i).
    probs: shape [C]
    """
    eps = 1e-12
    p = np.clip(probs, eps, 1.0)
    return float(-(p * np.log(p)).sum())


# ------------ Main helper ------------
def predict_with_uncertainty(
    image: Union[str, Path, Image.Image],
    model: nn.Module = None,
    T_cal: float = None,
) -> Dict:
    """
    Run Maxwell (calibrated) on one image and return class, prob, entropy.

    Args:
        image: path to image or PIL Image.
        model: optionally pass an already-loaded model to avoid reloading.
        T_cal: corresponding temperature scalar.

    Returns:
        dict with:
          - 'class_idx'
          - 'class_name'
          - 'confidence'  (max calibrated prob)
          - 'entropy'
          - 'probs'       (numpy array [4])
    """
    # 1) Load image if needed
    if isinstance(image, (str, Path)):
        img_pil = Image.open(image).convert("L")
    else:
        img_pil = image.convert("L")

    # 2) Ensure model + T are loaded
    if (model is None) or (T_cal is None):
        model, T_cal = load_maxwell_calibrated()

    # 3) Preprocess
    x = preprocess_pil(img_pil)  # [1,1,224,224]

    # 4) Forward + calibration
    with torch.no_grad():
        logits = model(x)                # [1,4] raw
        logits = logits / T_cal          # temperature scaling
        probs_t = torch.softmax(logits, dim=1)[0]

    probs = probs_t.cpu().numpy()
    pred_idx = int(probs.argmax())
    pred_name = CLASS_NAMES[pred_idx]
    conf = float(probs[pred_idx])
    ent = predictive_entropy(probs)

    return {
        "class_idx": pred_idx,
        "class_name": pred_name,
        "confidence": conf,
        "entropy": ent,
        "probs": probs,
    }


# ------------ CLI test ------------
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python src/predict_with_uncertainty_maxwell.py <image_path>")
        sys.exit(1)

    img_path = Path(sys.argv[1])
    print(f"Running uncertainty prediction on: {img_path}")

    model, T_cal = load_maxwell_calibrated()
    out = predict_with_uncertainty(img_path, model=model, T_cal=T_cal)

    print("\nPrediction with uncertainty (Maxwell, calibrated):")
    print(f"  class      : {out['class_name']} (idx={out['class_idx']})")
    print(f"  confidence : {out['confidence']:.3f}")
    print(f"  entropy    : {out['entropy']:.3f}")
    print(f"  probs      : {np.round(out['probs'], 3)}")
