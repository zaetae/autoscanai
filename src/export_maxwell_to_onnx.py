# src/export_maxwell_to_onnx.py

from pathlib import Path

import torch
import torch.nn as nn
from torchvision.models import resnet18

# -------- Paths --------
ROOT = Path("/data/users/zaineb/projects/AutoScanAI2/AutoScanAI")
MODELS_DIR = ROOT / "models"

CKPT_MAXWELL_CAL = MODELS_DIR / "autoscanai_resnet18_maxwell_aug_ft_calibrated.pth"
ONNX_OUT = MODELS_DIR / "autoscanai_resnet18_maxwell_aug_ft_calibrated.onnx"

IMG_SIZE = 224
DEVICE = torch.device("cpu")   # export on CPU is safest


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


def load_maxwell_calibrated(ckpt_path: Path):
    """Load the calibrated MaxwellAug model and read its temperature."""
    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    state = ckpt["state_dict"]

    # Strip "model." prefix if present
    if any(k.startswith("model.") for k in state.keys()):
        stripped = {}
        for k, v in state.items():
            new_k = k[len("model."):] if k.startswith("model.") else k
            stripped[new_k] = v
        state = stripped

    model = build_resnet18_gray4()
    model.load_state_dict(state, strict=True)
    model.to(DEVICE).eval()

    T = float(ckpt.get("temperature", 1.0))
    print(f"Loaded calibrated MaxwellAug from {ckpt_path}")
    print(f"  Learned temperature T = {T:.4f}")
    return model, T


if __name__ == "__main__":
    print("=== Exporting MaxwellAug calibrated model to ONNX ===")

    model, T = load_maxwell_calibrated(CKPT_MAXWELL_CAL)

    # Dummy input: batch size 1, 1 channel, 224x224
    dummy_input = torch.randn(1, 1, IMG_SIZE, IMG_SIZE, device=DEVICE)

    # Export raw model (logits). Temperature scaling will be applied on the ONNX side.
    print(f"Exporting to {ONNX_OUT} ...")
    torch.onnx.export(
        model,
        dummy_input,
        str(ONNX_OUT),
        export_params=True,
        opset_version=17,        # 13 or 17 both OK, 17 is newer
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "logits": {0: "batch_size"},
        },
    )

    print("Done.")
    print(f"ONNX model saved to: {ONNX_OUT}")
    print(f"Remember: use T = {T:.4f} and apply softmax(logits / T) for calibrated probs.")
