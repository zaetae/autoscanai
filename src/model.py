import torch
import torch.nn as nn
from torchvision.models import resnet18

class BrainTumorNet(nn.Module):
    """
    ResNet18-based classifier for brain tumor images.

    Matches the architecture used in train_resnet.py:
    - 1 input channel (grayscale)
    - final FC -> 4 classes
    """
    def __init__(self, num_classes: int = 4):
        super().__init__()

        # base ResNet18
        self.model = resnet18(weights=None)

        # change first conv to 1-channel (for grayscale)
        self.model.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=64,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False,
        )

        # replace final FC with dropout + linear
        in_feats = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_feats, num_classes),
        )

    def forward(self, x):
        return self.model(x)

