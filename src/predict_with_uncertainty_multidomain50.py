# src/predict_with_uncertainty_multidomain50.py
"""
CLI: Predict tumor type with calibrated probability + uncertainty
using the multi-domain ResNet50 model.

Usage:
  python src/predict_with_uncertainty_multidomain50.py /path/to/image.jpg
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torchvision.transforms as T
from torchvision.models import resnet50

from uncertainty_utils import predictive_entropy


# ----------------- PATHS & DEVICE -----------------
ROOT = Path("/data/users/zaineb/projects/AutoScanAI2/AutoScanAI")
MODELS_DIR = ROOT / "models"

CKPT_MULTI50_CAL = MODELS_DIR / "autoscanai_resnet50_multidomain_aug_ft_calibrated.pth"

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else ("cuda" if torch.cuda.is_available() else "cpu")
)
print("Device:", DEVICE)

# Class order used everywhere
CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]


# ----------------- MODEL -----------------
def build_resnet50_gray4() -> nn.Module:
    """
    ResNet-50 adapted to 1-channel input and 4-class output.
    """
    m = resnet50(weights=None)
    # change first conv to 1 channel
    m.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    in_feats = m.fc.in_features
    m.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_feats, 4),
    )
    return m


def load_multidomain50_calibrated():
    """
    Load the multi-domain ResNet50 + its temperature from the calibrated checkpoint.
    """
    ckpt = torch.load(CKPT_MULTI50_CAL, map_location="cpu")
    state_dict = ckpt["state_dict"]
    T_cal = float(ckpt.get("temperature", 1.0))

    model = build_resnet50_gray4()
    model.load_state_dict(state_dict, strict=True)
    model.to(DEVICE).eval()

    print(f"Loaded multi-domain ResNet50 from {CKPT_MULTI50_CAL}")
    print(f"  Temperature T = {T_cal:.4f}")
    return model, T_cal


# ----------------- TRANSFORMS -----------------
IMG_SIZE = 224

preprocess = T.Compose(
    [
        T.Grayscale(num_output_channels=1),
        T.Resize((IMG_SIZE, IMG_SIZE)),
        T.ToTensor(),
        T.Normalize(mean=[0.485], std=[0.229]),
    ]
)


# ----------------- PREDICTION FUNCTION -----------------
@torch.no_grad()
def predict_image_with_uncertainty(img_path: Path, model: nn.Module, T_cal: float):
    """
    Runs the calibrated model on one image and returns:
      - predicted_class (str)
      - confidence (float)
      - entropy (float)
      - probs (np.ndarray of shape [4])
    """
    img = Image.open(img_path).convert("L")
    x = preprocess(img).unsqueeze(0).to(DEVICE)  # [1,1,H,W]

    logits = model(x)  # [1,4]
    probs = torch.softmax(logits / T_cal, dim=1)[0]  # [4]

    confidence, pred_idx = probs.max(dim=0)
    confidence = float(confidence.item())
    pred_idx = int(pred_idx.item())
    pred_name = CLASS_NAMES[pred_idx]

    # Uncertainty via predictive entropy (in nats)
    ent = float(predictive_entropy(probs.unsqueeze(0)))

    return pred_name, pred_idx, confidence, ent, probs.cpu().numpy()


# ----------------- MAIN -----------------
def main():
    if len(sys.argv) != 2:
        print("Usage: python src/predict_with_uncertainty_multidomain50.py /path/to/image.jpg")
        sys.exit(1)

    img_path = Path(sys.argv[1])
    if not img_path.exists():
        print(f"[ERROR] Image not found: {img_path}")
        sys.exit(1)

    print(f"\nRunning uncertainty prediction (multi-domain ResNet50) on:\n  {img_path}\n")

    model, T_cal = load_multidomain50_calibrated()

    pred_name, pred_idx, conf, ent, probs = predict_image_with_uncertainty(
        img_path, model, T_cal
    )

    print("Prediction with uncertainty (Multi-domain ResNet50, calibrated):")
    print(f"  class      : {pred_name} (idx={pred_idx})")
    print(f"  confidence : {conf:.3f}")
    print(f"  entropy    : {ent:.3f}")
    print(f"  probs      : {np.round(probs, 3)}\n")


if __name__ == "__main__":
    main()