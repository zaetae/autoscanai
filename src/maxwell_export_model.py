# src/maxwell_export_model.py
import torch
import torch.nn as nn
from torchvision.models import resnet18

class MaxwellExportModel(nn.Module):
    """
    Wrapper for ONNX export:
    - Same ResNet18 architecture as training (1-channel conv1 + Dropout + Linear)
    - DOES NOT apply temperature scaling inside forward.
    We will apply logits / T outside, in both PyTorch and ONNX inference.
    """
    def __init__(self, state_dict, temperature: float):
        super().__init__()

        self.T = float(temperature)  # Stored but NOT applied here.

        # Build model (same as during training / fine-tuning)
        m = resnet18(weights=None)
        m.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        in_feats = m.fc.in_features
        m.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_feats, 4),
        )

        # Load fine-tuned weights
        m.load_state_dict(state_dict, strict=True)
        self.model = m.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 🔥 Return RAW logits (NO T scaling)
        return self.model(x)
