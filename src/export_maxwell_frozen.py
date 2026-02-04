# src/export_maxwell_frozen.py
import torch
from pathlib import Path
from maxwell_export_model import MaxwellExportModel

ROOT = Path("/data/users/zaineb/projects/AutoScanAI2/AutoScanAI")
MODELS = ROOT / "models"

CKPT = MODELS / "autoscanai_resnet18_maxwell_aug_ft_calibrated.pth"
OUT  = MODELS / "autoscanai_maxwell_frozen.onnx"

print(f"Loading checkpoint: {CKPT}")
ckpt = torch.load(CKPT, map_location="cpu")
state = ckpt["state_dict"]
T = ckpt["temperature"]

print(f"Temperature T = {T:.4f}")

model = MaxwellExportModel(state, T).eval()

dummy = torch.randn(1, 1, 224, 224)

print("Exporting with ONNX opset 18...")
torch.onnx.export(
    model,
    dummy,
    OUT,
    export_params=True,
    opset_version=18,
    do_constant_folding=True,
    input_names=["input"],
    output_names=["logits"],
    dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
)

print(f"Saved ONNX model to: {OUT}")
print("Remember: logits are RAW. Apply logits / T then softmax for calibrated probs.")
