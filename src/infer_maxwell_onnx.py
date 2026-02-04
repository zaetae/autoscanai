# src/infer_maxwell_onnx.py
import sys
from pathlib import Path

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torchvision.transforms as T
from torchvision.models import resnet18

import onnxruntime as ort

# ---------- Paths ----------
ROOT = Path("/data/users/zaineb/projects/AutoScanAI2/AutoScanAI")
MODELS_DIR = ROOT / "models"

CKPT_PATH  = MODELS_DIR / "autoscanai_resnet18_maxwell_aug_ft_calibrated.pth"
ONNX_PATH  = ROOT / "models" / "autoscanai_maxwell_frozen_nodropout.onnx"

IMG_SIZE = 224
DEVICE = torch.device("cpu")

CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]


# ---------- Preprocess ----------
preprocess = T.Compose([
    T.Grayscale(1),
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=[0.485], std=[0.229]),
])

def load_image(path: Path) -> torch.Tensor:
    img = Image.open(path).convert("L")
    x = preprocess(img).unsqueeze(0)   # [1,1,224,224]
    return img, x


# ---------- Build PyTorch model (same arch as training) ----------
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
    if len(sys.argv) < 2:
        print("Usage: python infer_maxwell_onnx.py <image_path>")
        sys.exit(1)

    img_path = Path(sys.argv[1])
    print(f"\nImage: {img_path}")

    # ---- Load PyTorch calibrated model ----
    ckpt = torch.load(CKPT_PATH, map_location="cpu")
    state = ckpt["state_dict"]
    T_cal = float(ckpt["temperature"])
    print(f"Loaded calibrated MaxwellAug from {CKPT_PATH}")
    print(f"  Temperature T = {T_cal:.4f}")

    model_pt = build_model()
    model_pt.load_state_dict(state, strict=True)
    model_pt.eval()

    # ---- Load & preprocess image (shared for both PT & ONNX) ----
    img_pil, x = load_image(img_path)    # x: [1,1,224,224]
    x = x.to(DEVICE)

    # ---- PyTorch inference ----
    with torch.no_grad():
        logits_pt = model_pt(x)                    # raw logits
        probs_pt = torch.softmax(logits_pt / T_cal, dim=1)[0]  # calibrated probs

    probs_pt_np = probs_pt.cpu().numpy()
    pred_idx_pt = int(probs_pt_np.argmax())
    print("\nPyTorch (calibrated) prediction:")
    print(f"  class: {CLASS_NAMES[pred_idx_pt]}")
    print(f"  conf : {probs_pt_np[pred_idx_pt]:.3f}")
    print(f"  probs: {np.round(probs_pt_np, 3)}")

    # ---- ONNX inference ----
    print(f"\nLoading ONNX model: {ONNX_PATH}")
    sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])

    input_name = sess.get_inputs()[0].name
    # Use EXACT same tensor as PyTorch
    x_np = x.cpu().numpy()   # shape (1,1,224,224)

    onnx_logits = sess.run(None, {input_name: x_np})[0]   # [1,4] raw logits
    onnx_logits = onnx_logits / T_cal                     # apply same temperature
    onnx_probs = np.exp(onnx_logits) / np.exp(onnx_logits).sum(axis=1, keepdims=True)
    onnx_probs = onnx_probs[0]

    pred_idx_onnx = int(onnx_probs.argmax())

    print("\nONNX (calibrated) prediction:")
    print(f"  class: {CLASS_NAMES[pred_idx_onnx]}")
    print(f"  conf : {onnx_probs[pred_idx_onnx]:.3f}")
    print(f"  probs: {np.round(onnx_probs, 3)}")

    # ---- Difference ----
    diff = np.abs(probs_pt_np - onnx_probs).max()
    print(f"\nMax abs difference between PyTorch and ONNX probs: {diff:.6f}")
