# src/explainability_maxwell.py
"""
Run Grad-CAM on a single image using the calibrated Maxwell model.

Usage:
  python src/explainability_maxwell.py /path/to/image.jpg

Outputs (in results/explainer/maxwell/):
  - <stem>_resized.png   : input slice, resized to 224x224
  - <stem>_gradcam.png   : Grad-CAM overlay (heatmap on top of image)
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torchvision.transforms as T
from torchvision.datasets.folder import default_loader
from torchvision.models import resnet18

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

# ----------------- Paths & settings -----------------
ROOT = Path("/data/users/zaineb/projects/AutoScanAI2/AutoScanAI")
MODELS_DIR = ROOT / "models"
CKPT_MAXWELL_CAL = MODELS_DIR / "autoscanai_resnet18_maxwell_aug_ft_calibrated.pth"

RESULTS_DIR = ROOT / "results" / "explainer" / "maxwell"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = 224
DEVICE = torch.device("cpu")  # Grad-CAM on CPU is fine

CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]


# ----------------- Transforms -----------------
preprocess = T.Compose(
    [
        T.Grayscale(1),
        T.Resize((IMG_SIZE, IMG_SIZE)),
        T.ToTensor(),
        T.Normalize(mean=[0.485], std=[0.229]),
    ]
)


def pil_to_rgb01(img_L: Image.Image) -> np.ndarray:
    """
    Convert L-mode PIL image to float32 HxWx3 in [0,1] for visualization.
    """
    arr = np.array(img_L).astype(np.float32) / 255.0  # HxW
    return np.stack([arr, arr, arr], axis=-1)  # HxWx3


# ----------------- Model helpers -----------------
def build_resnet18_gray4() -> nn.Module:
    """ResNet-18 modified for 1-channel input and 4-class output."""
    m = resnet18(weights=None)
    m.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    in_feats = m.fc.in_features
    m.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_feats, 4),
    )
    return m


def load_maxwell_model():
    """
    Load the calibrated Maxwell model and its temperature T.
    """
    ckpt = torch.load(CKPT_MAXWELL_CAL, map_location=DEVICE)
    state = ckpt["state_dict"]
    T_cal = float(ckpt.get("temperature", 1.0))

    # Some checkpoints use "model." prefix - strip if needed
    if any(k.startswith("model.") for k in state.keys()):
        stripped = {}
        for k, v in state.items():
            new_k = k[len("model.") :] if k.startswith("model.") else k
            stripped[new_k] = v
        state = stripped

    model = build_resnet18_gray4()
    model.load_state_dict(state, strict=True)
    model.to(DEVICE).eval()

    print(f"Loaded calibrated Maxwell model from {CKPT_MAXWELL_CAL} (T={T_cal:.4f})")
    return model, T_cal


# ----------------- Main Grad-CAM function -----------------
def run_gradcam_on_image(img_path: Path):
    model, T_cal = load_maxwell_model()

    # 1) Load image as L (grayscale)
    img_L = Image.open(img_path).convert("L")
    img_resized = img_L.resize((IMG_SIZE, IMG_SIZE))
    base_rgb01 = pil_to_rgb01(img_resized)  # HxWx3 in [0,1]

    # 2) Preprocess for the model
    x = preprocess(img_L).unsqueeze(0).to(DEVICE)  # [1,1,224,224]

    # 3) Forward pass to get class + calibrated probs
    with torch.no_grad():
        logits = model(x)  # [1,4]
        probs = torch.softmax(logits / T_cal, dim=1)[0]

    probs_np = probs.cpu().numpy()
    pred_idx = int(probs_np.argmax())
    pred_name = CLASS_NAMES[pred_idx]
    conf = float(probs_np[pred_idx])

    print("\nModel prediction (Maxwell, calibrated):")
    print(f"  class      : {pred_name} (idx={pred_idx})")
    print(f"  confidence : {conf:.3f}")
    print(f"  probs      : {np.round(probs_np, 3)}")

    # 4) Grad-CAM on last conv block (layer4[-1])
    target_layers = [model.layer4[-1]]

    # For Grad-CAM we need gradients enabled on the model
    for p in model.parameters():
        p.requires_grad_(True)

    x_for_cam = x.detach().clone().requires_grad_(True)

    # NOTE: newer pytorch-grad-cam versions do NOT take `use_cuda`
    cam = GradCAM(model=model, target_layers=target_layers)

    try:
        grayscale_cam = cam(input_tensor=x_for_cam)[0]  # HxW, float32
    finally:
        # make sure hooks are released even if something goes wrong
        cam.activations_and_grads.release()

    overlay = show_cam_on_image(base_rgb01, grayscale_cam, use_rgb=True)  # uint8 HxWx3

    # 5) Save outputs
    stem = img_path.stem.replace(" ", "_")
    out_img_path = RESULTS_DIR / f"{stem}_resized.png"
    out_cam_path = RESULTS_DIR / f"{stem}_gradcam.png"

    Image.fromarray((base_rgb01 * 255).astype(np.uint8)).save(out_img_path)
    Image.fromarray(overlay).save(out_cam_path)

    print(f"\nSaved resized input to: {out_img_path}")
    print(f"Saved Grad-CAM overlay to: {out_cam_path}")


# ----------------- CLI entry -----------------
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src/explainability_maxwell.py /path/to/image.jpg")
        sys.exit(1)

    img_path = Path(sys.argv[1])
    if not img_path.exists():
        print(f"ERROR: image not found: {img_path}")
        sys.exit(1)

    print(f"Running Grad-CAM on image: {img_path}")
    run_gradcam_on_image(img_path)
