#!/usr/bin/env python3
"""
Brain Consistency Auxiliary Loss
================================

Lightweight auxiliary head that predicts brain-mask presence from layer4
features. Encourages CAM mass to concentrate inside the brain mask and
penalizes activation outside the brain.

Total loss = cls_loss + lambda * brain_consistency_loss

The auxiliary head is a small 1×1 conv + upsample that predicts a binary
brain mask from layer4 features (512×14×14 → 1×224×224).

brain_consistency_loss = BCE(pred_mask, gt_brain_mask)
                       + alpha * outside_activation_penalty

Where outside_activation_penalty encourages low feature activation
in regions where gt_brain_mask == 0.

Author: AutoScanAI Team
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class BrainMaskHead(nn.Module):
    """Lightweight auxiliary head: layer4 features → brain mask prediction.

    Architecture: 1×1 conv (512→64) → ReLU → 1×1 conv (64→1) → upsample → sigmoid.
    Total params: ~33K (negligible compared to ResNet18's ~11M).
    """

    def __init__(self, in_channels: int = 512, target_size: int = 224):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, kernel_size=1),
        )
        self.target_size = target_size

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            features: (B, 512, 14, 14) from layer4.

        Returns:
            (B, 1, 224, 224) sigmoid probabilities.
        """
        x = self.head(features)  # (B, 1, 14, 14)
        x = F.interpolate(x, size=(self.target_size, self.target_size),
                          mode="bilinear", align_corners=False)
        return torch.sigmoid(x)


class BrainConsistencyLoss(nn.Module):
    """Brain consistency loss combining mask prediction + outside activation penalty.

    Components:
      1. BCE loss between predicted mask and ground-truth brain mask
      2. Outside activation penalty: mean feature activation in non-brain regions

    Args:
        alpha: Weight for the outside activation penalty. Default 0.5.
    """

    def __init__(self, alpha: float = 0.5):
        super().__init__()
        self.alpha = alpha
        self.bce = nn.BCELoss()

    def forward(
        self,
        pred_mask: torch.Tensor,
        gt_mask: torch.Tensor,
        features: torch.Tensor,
    ) -> torch.Tensor:
        """Compute brain consistency loss.

        Args:
            pred_mask: (B, 1, 224, 224) from BrainMaskHead.
            gt_mask: (B, 1, 224, 224) ground-truth brain mask (0/1 float).
            features: (B, 512, 14, 14) from layer4 (for outside penalty).

        Returns:
            Scalar loss.
        """
        # 1. Mask prediction loss
        mask_loss = self.bce(pred_mask, gt_mask)

        # 2. Outside activation penalty
        # Downsample gt_mask to feature resolution
        gt_down = F.interpolate(gt_mask, size=features.shape[2:],
                                mode="nearest")  # (B, 1, 14, 14)
        outside_mask = 1.0 - gt_down  # regions outside brain

        # Mean activation magnitude in outside regions
        feat_magnitude = features.abs().mean(dim=1, keepdim=True)  # (B, 1, 14, 14)
        outside_count = outside_mask.sum() + 1e-8
        outside_penalty = (feat_magnitude * outside_mask).sum() / outside_count

        return mask_loss + self.alpha * outside_penalty


class DiverseModelWithAux(nn.Module):
    """DiverseModel extended with brain mask auxiliary head.

    The auxiliary head branches off layer4 features. During training,
    both classification logits and brain mask prediction are returned.
    During inference, the auxiliary head is ignored.
    """

    def __init__(self, base_model: nn.Module, target_size: int = 224):
        super().__init__()
        self.backbone = base_model.backbone
        self.temperature = base_model.temperature
        self.aux_head = BrainMaskHead(in_channels=512, target_size=target_size)

        # Hook to capture layer4 features
        self._layer4_features = None
        self.backbone.layer4.register_forward_hook(self._hook)

    def _hook(self, module, inp, out):
        self._layer4_features = out

    def forward(self, x: torch.Tensor, return_aux: bool = False):
        """Forward pass.

        Args:
            x: (B, 1, 224, 224) input.
            return_aux: If True, return (logits, pred_mask). Else just logits.

        Returns:
            logits (B, num_classes) if return_aux=False.
            (logits, pred_mask) if return_aux=True, where pred_mask is (B, 1, 224, 224).
        """
        logits = self.backbone(x) / self.temperature

        if return_aux:
            pred_mask = self.aux_head(self._layer4_features)
            return logits, pred_mask

        return logits
