# src/uncertainty_utils.py

from pathlib import Path
from typing import Dict, Any, Tuple

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torchvision.transforms as T
from torchvision.models import resnet18


# -----------------------------
# Paths & constants
# -----------------------------
ROOT = Path("/data/users/zaineb/projects/AutoScanAI2/AutoScanAI")
MODELS_DIR = ROOT / "models"

CKPT_MAXWELL_CAL = MODELS_DIR / "autoscanai_resnet18_maxwell_aug_ft_calibrated.pth"

IMG_SIZE = 224
CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]


# -----------------------------
# Model builder
# -----------------------------
def build_resnet18_gray4() -> nn.Module:
    """
    ResNet-18 for 1-channel input and 4 output classes.
    Must match your training architecture.
    """
    m = resnet18(weights=None)
    m.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    in_feats = m.fc.in_features
    m.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_feats, 4),
    )
    return m


# -----------------------------
# Preprocessing
# -----------------------------
_preprocess = T.Compose(
    [
        T.Grayscale(1),
        T.Resize((IMG_SIZE, IMG_SIZE)),
        T.ToTensor(),
        T.Normalize(mean=[0.485], std=[0.229]),
    ]
)


def pil_to_tensor(img: Image.Image, device: torch.device) -> torch.Tensor:
    """
    Convert a PIL image to a [1,1,H,W] tensor ready for the model.
    """
    x = _preprocess(img)
    x = x.unsqueeze(0).to(device)  # [1,1,224,224]
    return x


# -----------------------------
# Loading the calibrated model
# -----------------------------
def load_maxwell_calibrated(
    device: torch.device | None = None,
) -> Tuple[nn.Module, float, list[str]]:
    """
    Load the calibrated MaxwellAug model and its temperature.

    Returns:
      model (eval mode, on device),
      T (float),
      class_names (list of str)
    """
    if device is None:
        device = torch.device(
            "mps" if torch.backends.mps.is_available()
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )

    ckpt = torch.load(CKPT_MAXWELL_CAL, map_location=device)
    state = ckpt["state_dict"]
    T_cal = float(ckpt.get("temperature", 1.0))

    model = build_resnet18_gray4()
    model.load_state_dict(state, strict=True)
    model.to(device).eval()

    return model, T_cal, CLASS_NAMES


# -----------------------------
# Uncertainty metrics
# -----------------------------
def predictive_entropy(probs: torch.Tensor) -> float:
    """
    probs: [C] or [1,C] tensor that sums to 1.
    Returns scalar entropy in nats.
    """
    if probs.dim() == 2:
        probs = probs[0]
    probs = probs.clamp(min=1e-12)
    ent = -torch.sum(probs * probs.log())
    return float(ent.item())


# -----------------------------
# Main prediction helper
# -----------------------------
@torch.no_grad()
def predict_with_uncertainty_from_tensor(
    model: nn.Module,
    T_cal: float,
    x: torch.Tensor,
    class_names: list[str] | None = None,
) -> Dict[str, Any]:
    """
    x: [1,1,224,224] tensor on same device as model.
    """
    if class_names is None:
        class_names = CLASS_NAMES

    logits = model(x)  # [1,4]
    probs = torch.softmax(logits / T_cal, dim=1)[0]  # [4]

    pred_idx = int(probs.argmax().item())
    prob = float(probs[pred_idx].item())
    ent = predictive_entropy(probs)

    return {
        "class_idx": pred_idx,
        "class_name": class_names[pred_idx],
        "prob": prob,
        "entropy": ent,
        "probs": probs.cpu().numpy(),
    }


@torch.no_grad()
def predict_with_uncertainty_from_pil(
    img: Image.Image,
    model: nn.Module,
    T_cal: float,
    device: torch.device,
    class_names: list[str] | None = None,
) -> Dict[str, Any]:
    """
    Convenience wrapper: takes a PIL image, runs preprocessing, then prediction.
    """
    if class_names is None:
        class_names = CLASS_NAMES

    x = pil_to_tensor(img, device)
    return predict_with_uncertainty_from_tensor(model, T_cal, x, class_names)
