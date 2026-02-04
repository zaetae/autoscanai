# src/export_maxwell_frozen_nodropout.py

import torch
import torch.nn as nn
from torchvision.models import resnet18
from pathlib import Path

# Paths
ROOT = Path("/data/users/zaineb/projects/AutoScanAI2/AutoScanAI")
CKPT = ROOT / "models/autoscanai_resnet18_maxwell_aug_ft_calibrated.pth"
ONNX_OUT = ROOT / "models/autoscanai_maxwell_frozen_nodropout.onnx"

print("\nLoading checkpoint:", CKPT)
ckpt = torch.load(CKPT, map_location="cpu")
state = ckpt["state_dict"]
T = ckpt.get("temperature", 1.0)
print("Temperature T =", T)

# ---- 1) Strip optional 'model.' prefix if present ----
if any(k.startswith("model.") for k in state.keys()):
    print("Stripping 'model.' prefix from state_dict keys...")
    state = {k.replace("model.", "", 1): v for k, v in state.items()}

# ---- 2) Map fc.1.weight / fc.1.bias -> fc.weight / fc.bias (remove Dropout) ----
if "fc.1.weight" in state:
    print("Remapping fc.1 -> fc (removing Dropout layer for export)...")
    new_state = {}
    for k, v in state.items():
        # Drop all original fc.* keys, we will recreate fc.weight / fc.bias
        if k.startswith("fc."):
            continue
        new_state[k] = v

    new_state["fc.weight"] = state["fc.1.weight"]
    new_state["fc.bias"] = state["fc.1.bias"]
    state = new_state
else:
    print("No fc.1.* keys found; using fc.* as-is.")

# ---- 3) Build ResNet18 WITHOUT DROPOUT head ----
def build_resnet18_gray4_nodrop():
    m = resnet18(weights=None)
    # 1-channel conv
    m.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    in_feats = m.fc.in_features
    m.fc = nn.Linear(in_feats, 4)  # <--- no dropout here
    return m

model = build_resnet18_gray4_nodrop()
model.load_state_dict(state, strict=True)
model.eval()

print("Model loaded successfully with no-dropout head.")

# ---- 4) Export to ONNX ----
dummy = torch.randn(1, 1, 224, 224)

print(f"Exporting to ONNX: {ONNX_OUT}")
torch.onnx.export(
    model,
    dummy,
    ONNX_OUT,
    export_params=True,
    opset_version=18,
    input_names=["input"],
    output_names=["logits"],
    dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
)

print("Saved ONNX model to:", ONNX_OUT)
print("IMPORTANT: These logits are RAW. For calibrated probs, apply:")
print("  probs = softmax(logits / T) with T =", T)
