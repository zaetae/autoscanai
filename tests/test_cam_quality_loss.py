#!/usr/bin/env python3
"""
Tests for CAM Quality Regularization Loss
============================================

Tests:
  - differentiable_cam
  - cam_entropy_loss
  - cam_edge_activation_loss
  - cam_compactness_loss
  - compute_cam_quality_loss

Run with:
    pytest tests/test_cam_quality_loss.py -v

Author: AutoScanAI Team
"""

import sys
from pathlib import Path
import numpy as np
import torch
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cam_quality_loss import (
    differentiable_cam,
    cam_entropy_loss,
    cam_edge_activation_loss,
    cam_compactness_loss,
    compute_cam_quality_loss,
)


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def device():
    return torch.device("cpu")


@pytest.fixture
def brain_mask_tensor(device):
    """Elliptical brain mask on 224x224 as a float tensor."""
    size = 224
    y, x = np.ogrid[:size, :size]
    c = size // 2
    mask = ((x - c) ** 2 / 80 ** 2 + (y - c) ** 2 / 90 ** 2) < 1.0
    return torch.from_numpy(mask.astype(np.float32)).unsqueeze(0).to(device)


@pytest.fixture
def focused_cam(device):
    """A single tight Gaussian blob in the center (low entropy, compact)."""
    size = 224
    y, x = np.ogrid[:size, :size]
    c = size // 2
    cam = np.exp(-((x - c) ** 2 + (y - c) ** 2) / (2 * 15 ** 2))
    cam = cam / cam.max()
    return torch.from_numpy(cam.astype(np.float32)).unsqueeze(0).to(device)


@pytest.fixture
def diffuse_cam(device):
    """Uniform-ish activation everywhere (high entropy, not compact)."""
    cam = torch.ones(1, 224, 224, device=device) * 0.5
    # Add slight variation to avoid perfect uniformity
    cam += torch.randn_like(cam) * 0.05
    cam = cam.clamp(0, 1)
    return cam


@pytest.fixture
def edge_cam(device):
    """CAM activation concentrated at image edges."""
    cam = torch.zeros(1, 224, 224, device=device)
    cam[:, :20, :] = 0.8   # top edge
    cam[:, -20:, :] = 0.8  # bottom edge
    cam[:, :, :20] = 0.8   # left edge
    cam[:, :, -20:] = 0.8  # right edge
    return cam


@pytest.fixture
def corner_cam(device):
    """CAM in the corner, outside any brain mask."""
    size = 224
    y, x = np.ogrid[:size, :size]
    cam = np.exp(-((x - 10) ** 2 + (y - 10) ** 2) / (2 * 12 ** 2))
    cam = cam / cam.max()
    return torch.from_numpy(cam.astype(np.float32)).unsqueeze(0).to(device)


# =============================================================================
# Tests: differentiable_cam
# =============================================================================

class TestDifferentiableCAM:
    def test_output_shape(self, device):
        B, C, h, w = 4, 512, 7, 7
        activations = torch.randn(B, C, h, w, device=device)
        fc_weights = torch.randn(4, C, device=device)
        targets = torch.tensor([0, 1, 2, 3], device=device)
        cam = differentiable_cam(activations, fc_weights, targets)
        assert cam.shape == (B, 224, 224)

    def test_output_range(self, device):
        B, C, h, w = 2, 512, 7, 7
        activations = torch.randn(B, C, h, w, device=device)
        fc_weights = torch.randn(4, C, device=device)
        targets = torch.tensor([0, 1], device=device)
        cam = differentiable_cam(activations, fc_weights, targets)
        assert cam.min() >= -1e-6
        assert cam.max() <= 1.0 + 1e-6

    def test_differentiable(self, device):
        """CAM should allow gradient flow."""
        B, C, h, w = 2, 512, 7, 7
        activations = torch.randn(B, C, h, w, device=device, requires_grad=True)
        fc_weights = torch.randn(4, C, device=device, requires_grad=True)
        targets = torch.tensor([0, 1], device=device)
        cam = differentiable_cam(activations, fc_weights, targets)
        loss = cam.sum()
        loss.backward()
        assert activations.grad is not None
        assert fc_weights.grad is not None

    def test_different_classes_different_cams(self, device):
        B, C, h, w = 2, 512, 7, 7
        activations = torch.randn(B, C, h, w, device=device)
        fc_weights = torch.randn(4, C, device=device)
        cam_0 = differentiable_cam(activations, fc_weights,
                                    torch.tensor([0, 0], device=device))
        cam_1 = differentiable_cam(activations, fc_weights,
                                    torch.tensor([1, 1], device=device))
        # Different class weights → different CAMs
        assert not torch.allclose(cam_0, cam_1, atol=1e-4)

    def test_custom_input_size(self, device):
        B, C, h, w = 2, 512, 7, 7
        activations = torch.randn(B, C, h, w, device=device)
        fc_weights = torch.randn(4, C, device=device)
        targets = torch.tensor([0, 1], device=device)
        cam = differentiable_cam(activations, fc_weights, targets,
                                  input_size=(128, 128))
        assert cam.shape == (2, 128, 128)


# =============================================================================
# Tests: cam_entropy_loss
# =============================================================================

class TestCamEntropyLoss:
    def test_focused_low_entropy(self, focused_cam):
        loss = cam_entropy_loss(focused_cam)
        assert loss.item() < 0.85  # focused → lower than uniform

    def test_diffuse_high_entropy(self, diffuse_cam):
        loss = cam_entropy_loss(diffuse_cam)
        assert loss.item() > 0.7  # nearly uniform → high entropy

    def test_focused_less_than_diffuse(self, focused_cam, diffuse_cam):
        l_focused = cam_entropy_loss(focused_cam)
        l_diffuse = cam_entropy_loss(diffuse_cam)
        assert l_focused < l_diffuse

    def test_output_range(self, focused_cam):
        loss = cam_entropy_loss(focused_cam)
        assert 0.0 <= loss.item() <= 1.0 + 1e-6

    def test_zero_cam(self, device):
        cam = torch.zeros(1, 224, 224, device=device)
        loss = cam_entropy_loss(cam)
        assert loss.item() >= 0.0  # should not crash

    def test_differentiable(self, device):
        cam = torch.randn(2, 224, 224, device=device, requires_grad=True).sigmoid()
        cam.retain_grad()
        loss = cam_entropy_loss(cam)
        loss.backward()
        assert cam.grad is not None

    def test_batch_mean(self, focused_cam, diffuse_cam):
        """Batch of mixed CAMs: loss is mean over batch."""
        batch = torch.cat([focused_cam, diffuse_cam], dim=0)
        l_batch = cam_entropy_loss(batch)
        l_focused = cam_entropy_loss(focused_cam)
        l_diffuse = cam_entropy_loss(diffuse_cam)
        expected = (l_focused + l_diffuse) / 2
        assert abs(l_batch.item() - expected.item()) < 0.01


# =============================================================================
# Tests: cam_edge_activation_loss
# =============================================================================

class TestCamEdgeActivationLoss:
    def test_center_cam_low_edge_loss(self, focused_cam):
        loss = cam_edge_activation_loss(focused_cam, edge_width=15)
        assert loss.item() < 0.1  # center blob → minimal edge activation

    def test_edge_cam_high_loss(self, edge_cam):
        loss = cam_edge_activation_loss(edge_cam, edge_width=20)
        assert loss.item() > 0.5  # edge blob → high edge activation

    def test_with_brain_mask(self, focused_cam, brain_mask_tensor):
        loss = cam_edge_activation_loss(focused_cam, brain_mask_tensor)
        assert loss.item() < 0.2  # center cam inside brain → low skull overlap

    def test_corner_cam_with_brain_mask(self, corner_cam, brain_mask_tensor):
        loss = cam_edge_activation_loss(corner_cam, brain_mask_tensor)
        # Corner cam is outside brain, skull zone is around brain boundary
        # May or may not overlap much with skull zone
        assert loss.item() >= 0.0

    def test_no_brain_mask_uses_border(self, edge_cam):
        loss = cam_edge_activation_loss(edge_cam, brain_mask=None, edge_width=20)
        assert loss.item() > 0.3

    def test_output_range(self, focused_cam, brain_mask_tensor):
        loss = cam_edge_activation_loss(focused_cam, brain_mask_tensor)
        assert 0.0 <= loss.item() <= 1.0 + 1e-6

    def test_differentiable(self, device):
        cam = torch.randn(2, 224, 224, device=device, requires_grad=True).sigmoid()
        cam.retain_grad()
        mask = torch.ones(2, 224, 224, device=device)
        loss = cam_edge_activation_loss(cam, mask)
        loss.backward()
        assert cam.grad is not None


# =============================================================================
# Tests: cam_compactness_loss
# =============================================================================

class TestCamCompactnessLoss:
    def test_focused_compact(self, focused_cam, brain_mask_tensor):
        loss = cam_compactness_loss(focused_cam, brain_mask_tensor)
        assert loss.item() < 0.5  # compact blob inside brain

    def test_diffuse_not_compact(self, diffuse_cam, brain_mask_tensor):
        loss = cam_compactness_loss(diffuse_cam, brain_mask_tensor)
        # Diffuse activation has high spatial variance + outside brain
        assert loss.item() > 0.3

    def test_focused_less_than_diffuse(self, focused_cam, diffuse_cam,
                                        brain_mask_tensor):
        l_focused = cam_compactness_loss(focused_cam, brain_mask_tensor)
        l_diffuse = cam_compactness_loss(diffuse_cam, brain_mask_tensor)
        assert l_focused < l_diffuse

    def test_corner_cam_outside_brain(self, corner_cam, brain_mask_tensor):
        loss = cam_compactness_loss(corner_cam, brain_mask_tensor)
        # Corner is outside brain → containment penalty
        assert loss.item() > 0.3

    def test_no_brain_mask_spatial_only(self, focused_cam):
        loss = cam_compactness_loss(focused_cam, brain_mask=None)
        # Without brain mask, only spatial compactness
        assert loss.item() >= 0.0
        assert loss.item() < 0.5  # focused should still be compact

    def test_differentiable(self, device):
        cam = torch.randn(2, 224, 224, device=device, requires_grad=True).sigmoid()
        cam.retain_grad()
        mask = torch.ones(2, 224, 224, device=device)
        loss = cam_compactness_loss(cam, mask)
        loss.backward()
        assert cam.grad is not None


# =============================================================================
# Tests: compute_cam_quality_loss
# =============================================================================

class TestComputeCamQualityLoss:
    def test_returns_tuple(self, focused_cam, brain_mask_tensor):
        total, components = compute_cam_quality_loss(
            focused_cam, brain_mask_tensor)
        assert isinstance(total, torch.Tensor)
        assert isinstance(components, dict)

    def test_component_keys(self, focused_cam, brain_mask_tensor):
        _, components = compute_cam_quality_loss(
            focused_cam, brain_mask_tensor)
        assert "entropy" in components
        assert "edge" in components
        assert "compactness" in components
        assert "total" in components

    def test_focused_low_total(self, focused_cam, brain_mask_tensor):
        total, _ = compute_cam_quality_loss(focused_cam, brain_mask_tensor)
        assert total.item() < 1.5  # focused, inside brain → low combined loss

    def test_edge_cam_high_total(self, edge_cam, brain_mask_tensor):
        total, _ = compute_cam_quality_loss(edge_cam, brain_mask_tensor)
        assert total.item() > 1.0  # edge activation → higher loss

    def test_weights_scale_components(self, focused_cam, brain_mask_tensor):
        t1, _ = compute_cam_quality_loss(
            focused_cam, brain_mask_tensor,
            w_entropy=1.0, w_edge=1.0, w_compactness=1.0)
        t2, _ = compute_cam_quality_loss(
            focused_cam, brain_mask_tensor,
            w_entropy=0.0, w_edge=0.0, w_compactness=0.0)
        assert t2.item() < 1e-6  # all weights zero → zero loss

    def test_differentiable(self, device):
        cam = torch.randn(2, 224, 224, device=device, requires_grad=True).sigmoid()
        cam.retain_grad()
        mask = torch.ones(2, 224, 224, device=device)
        total, _ = compute_cam_quality_loss(cam, mask)
        total.backward()
        assert cam.grad is not None

    def test_no_brain_mask(self, focused_cam):
        total, components = compute_cam_quality_loss(focused_cam, brain_mask=None)
        assert total.item() >= 0.0
        assert components["edge"] >= 0.0

    def test_total_equals_weighted_sum(self, focused_cam, brain_mask_tensor):
        total, c = compute_cam_quality_loss(
            focused_cam, brain_mask_tensor,
            w_entropy=2.0, w_edge=3.0, w_compactness=0.5)
        expected = 2.0 * c["entropy"] + 3.0 * c["edge"] + 0.5 * c["compactness"]
        assert abs(total.item() - expected) < 1e-4
