import torch
from torch import nn
from torchvision.models import resnet18
from pathlib import Path

ROOT = Path("/data/users/zaineb/projects/AutoScanAI2/AutoScanAI")
MODELS_DIR = ROOT / "models"

CKPT = MODELS_DIR / "autoscanai_resnet18_maxwell_aug_ft_calibrated.pth"
OUT_ONNX = MODELS_DIR / "autoscanai_resnet18_maxwell_aug_ft_calibrated_op18.onnx"


def build_resnet18_gray4():
    m = resnet18(weights=None)
    m.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    in_feats = m.fc.in_features
    m.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_feats, 4),
    )
    return m



print("Loading trained Maxwell model...")
ckpt = torch.load(CKPT, map_location="cpu")

state = ckpt["state_dict"]
if any(k.startswith("model.") for k in state):
    state = {k.replace("model.", ""): v for k, v in state.items()}

temp = float(ckpt.get("temperature", 1.0))
print(f"Temperature T={temp}")

model = build_resnet18_gray4()
model.load_state_dict(state)
model.eval()

dummy = torch.randn(1, 1, 224, 224)

print("Exporting with legacy ONNX exporter (stable)...")
torch.onnx.export(
    model,
    dummy,
    str(OUT_ONNX),
    opset_version=18,           # ← use opset 18
    do_constant_folding=True,
    input_names=["input"],
    output_names=["logits"],
    dynamic_axes=None,          # ← disable dynamic axes
    export_params=True,
)

print(f"Saved ONNX model to {OUT_ONNX}")
print("Remember: divide logits by T before softmax for calibrated probs.")
