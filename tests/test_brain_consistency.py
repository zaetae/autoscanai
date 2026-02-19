#!/usr/bin/env python3
"""
Tests for Brain Consistency Auxiliary Loss
==========================================

Tests the BrainMaskHead, BrainConsistencyLoss, and DiverseModelWithAux.

Run with:
    pytest tests/test_brain_consistency.py -v
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from torchvision import models

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from brain_consistency_loss import (
    BrainMaskHead,
    BrainConsistencyLoss,
    DiverseModelWithAux,
)


# =========================================================================
# Helper: minimal DiverseModel
# =========================================================================

class MinimalDiverseModel(nn.Module):
    """Minimal DiverseModel for testing (no checkpoint needed)."""
    def __init__(self, num_classes=4):
        super().__init__()
        self.backbone = models.resnet18(weights=None)
        self.backbone.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_classes)
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, x):
        return self.backbone(x) / self.temperature


# =========================================================================
# BrainMaskHead
# =========================================================================

class TestBrainMaskHead:
    """Tests for the auxiliary brain mask prediction head."""

    def test_output_shape(self):
        head = BrainMaskHead(in_channels=512, target_size=224)
        features = torch.randn(2, 512, 14, 14)
        out = head(features)
        assert out.shape == (2, 1, 224, 224)

    def test_output_range_sigmoid(self):
        head = BrainMaskHead(in_channels=512, target_size=224)
        features = torch.randn(2, 512, 14, 14)
        out = head(features)
        assert out.min() >= 0.0
        assert out.max() <= 1.0

    def test_different_target_size(self):
        head = BrainMaskHead(in_channels=512, target_size=112)
        features = torch.randn(1, 512, 14, 14)
        out = head(features)
        assert out.shape == (1, 1, 112, 112)

    def test_param_count_lightweight(self):
        head = BrainMaskHead(in_channels=512, target_size=224)
        n_params = sum(p.numel() for p in head.parameters())
        assert n_params < 50_000  # should be ~33K


# =========================================================================
# BrainConsistencyLoss
# =========================================================================

class TestBrainConsistencyLoss:
    """Tests for the brain consistency loss function."""

    @pytest.fixture
    def loss_fn(self):
        return BrainConsistencyLoss(alpha=0.5)

    def test_returns_scalar(self, loss_fn):
        pred_mask = torch.rand(2, 1, 224, 224)
        gt_mask = torch.ones(2, 1, 224, 224)
        features = torch.randn(2, 512, 14, 14)
        loss = loss_fn(pred_mask, gt_mask, features)
        assert loss.dim() == 0

    def test_perfect_prediction_low_loss(self, loss_fn):
        gt_mask = torch.ones(2, 1, 224, 224)  # all brain
        pred_mask = torch.ones(2, 1, 224, 224) * 0.99
        features = torch.randn(2, 512, 14, 14) * 0.01  # low activation
        loss = loss_fn(pred_mask, gt_mask, features)
        assert loss.item() < 0.5

    def test_outside_penalty_increases_with_activation(self):
        """Higher activation outside brain → higher loss."""
        loss_fn = BrainConsistencyLoss(alpha=1.0)
        gt_mask = torch.zeros(1, 1, 224, 224)  # no brain (all outside)
        pred_mask = torch.ones(1, 1, 224, 224) * 0.5  # mediocre prediction
        features_low = torch.ones(1, 512, 14, 14) * 0.1
        features_high = torch.ones(1, 512, 14, 14) * 10.0

        loss_low = loss_fn(pred_mask, gt_mask, features_low)
        loss_high = loss_fn(pred_mask, gt_mask, features_high)
        assert loss_high > loss_low

    def test_zero_alpha_ignores_outside_penalty(self):
        loss_fn_no_alpha = BrainConsistencyLoss(alpha=0.0)
        loss_fn_alpha = BrainConsistencyLoss(alpha=1.0)

        gt_mask = torch.zeros(1, 1, 224, 224)
        pred_mask = torch.ones(1, 1, 224, 224) * 0.5
        features = torch.ones(1, 512, 14, 14) * 5.0

        loss_no = loss_fn_no_alpha(pred_mask, gt_mask, features)
        loss_yes = loss_fn_alpha(pred_mask, gt_mask, features)
        assert loss_yes > loss_no

    def test_gradients_flow(self, loss_fn):
        pred_mask = torch.rand(1, 1, 224, 224, requires_grad=True)
        gt_mask = torch.ones(1, 1, 224, 224)
        features = torch.randn(1, 512, 14, 14, requires_grad=True)
        loss = loss_fn(pred_mask, gt_mask, features)
        loss.backward()
        assert pred_mask.grad is not None
        assert features.grad is not None


# =========================================================================
# DiverseModelWithAux
# =========================================================================

class TestDiverseModelWithAux:
    """Tests for the DiverseModel wrapper with auxiliary head."""

    @pytest.fixture
    def model(self):
        base = MinimalDiverseModel(num_classes=4)
        return DiverseModelWithAux(base, target_size=224)

    def test_forward_without_aux(self, model):
        x = torch.randn(2, 1, 224, 224)
        logits = model(x, return_aux=False)
        assert logits.shape == (2, 4)

    def test_forward_with_aux(self, model):
        x = torch.randn(2, 1, 224, 224)
        logits, pred_mask = model(x, return_aux=True)
        assert logits.shape == (2, 4)
        assert pred_mask.shape == (2, 1, 224, 224)

    def test_default_no_aux(self, model):
        x = torch.randn(1, 1, 224, 224)
        result = model(x)
        assert isinstance(result, torch.Tensor)
        assert result.shape == (1, 4)

    def test_layer4_features_captured(self, model):
        x = torch.randn(1, 1, 224, 224)
        model(x, return_aux=True)
        assert model._layer4_features is not None
        assert model._layer4_features.shape == (1, 512, 7, 7)

    def test_temperature_preserved(self, model):
        assert hasattr(model, "temperature")
        assert model.temperature.shape == (1,)

    def test_end_to_end_training_step(self, model):
        """Verify a full forward-backward step works."""
        x = torch.randn(2, 1, 224, 224)
        labels = torch.tensor([0, 2])
        gt_mask = torch.ones(2, 1, 224, 224)

        logits, pred_mask = model(x, return_aux=True)

        cls_loss = nn.CrossEntropyLoss()(logits, labels)
        bc_loss = BrainConsistencyLoss()(pred_mask, gt_mask, model._layer4_features)
        total = cls_loss + 0.3 * bc_loss

        total.backward()

        # Check gradients exist on backbone and aux head
        has_backbone_grad = any(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in model.backbone.parameters()
        )
        has_aux_grad = any(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in model.aux_head.parameters()
        )
        assert has_backbone_grad
        assert has_aux_grad


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
