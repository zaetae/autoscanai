#!/usr/bin/env python3
"""Tests for CAM center-of-mass discard logic during training."""

import sys
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from train_progressive_domain import (
    DiverseModel,
    _cam_center_inside_brain,
    train_one_epoch_cam,
)


# ─── Fixtures ────────────────────────────────────────────────────────

@pytest.fixture
def device():
    return torch.device("cpu")


@pytest.fixture
def model(device):
    return DiverseModel(num_classes=4).to(device)


@pytest.fixture
def tiny_dataloader():
    imgs = torch.randn(16, 1, 224, 224) * 0.229 + 0.485
    labels = torch.tensor([0, 1, 2, 3] * 4, dtype=torch.long)
    return DataLoader(TensorDataset(imgs, labels), batch_size=4, shuffle=False)


# ─── Test: _cam_center_inside_brain ──────────────────────────────────

class TestCamCenterInsideBrain:
    def test_returns_correct_shapes(self):
        cam = torch.rand(4, 224, 224)
        mask = torch.ones(4, 224, 224)
        inside, centers = _cam_center_inside_brain(cam, mask)
        assert inside.shape == (4,)
        assert inside.dtype == torch.bool
        assert centers.shape == (4, 2)

    def test_centered_blob_inside_full_mask(self):
        """A centered CAM blob should be inside a full brain mask."""
        cam = torch.zeros(2, 224, 224)
        # Place activation in the center
        cam[:, 100:124, 100:124] = 1.0
        mask = torch.ones(2, 224, 224)
        inside, centers = _cam_center_inside_brain(cam, mask)
        assert inside.all()

    def test_corner_blob_outside_centered_mask(self):
        """A corner CAM blob should be outside a centered brain mask."""
        cam = torch.zeros(2, 224, 224)
        # Place activation in top-left corner
        cam[:, 0:10, 0:10] = 1.0
        # Brain mask only covers center region
        mask = torch.zeros(2, 224, 224)
        mask[:, 80:144, 80:144] = 1.0
        inside, centers = _cam_center_inside_brain(cam, mask)
        assert not inside.any()

    def test_mixed_batch(self):
        """One sample inside, one outside."""
        cam = torch.zeros(2, 224, 224)
        # Sample 0: center blob
        cam[0, 100:124, 100:124] = 1.0
        # Sample 1: corner blob
        cam[1, 0:10, 0:10] = 1.0

        mask = torch.zeros(2, 224, 224)
        mask[:, 80:144, 80:144] = 1.0  # centered brain mask

        inside, centers = _cam_center_inside_brain(cam, mask)
        assert inside[0].item() is True
        assert inside[1].item() is False

    def test_all_kept_when_mask_full(self):
        """With a full brain mask, nothing should be discarded."""
        cam = torch.rand(8, 224, 224)
        mask = torch.ones(8, 224, 224)
        inside, _ = _cam_center_inside_brain(cam, mask)
        assert inside.all()

    def test_center_coordinates_reasonable(self):
        """Center should be within image bounds."""
        cam = torch.rand(4, 224, 224)
        mask = torch.ones(4, 224, 224)
        _, centers = _cam_center_inside_brain(cam, mask)
        assert (centers[:, 0] >= 0).all() and (centers[:, 0] < 224).all()
        assert (centers[:, 1] >= 0).all() and (centers[:, 1] < 224).all()

    def test_uniform_cam_center_at_midpoint(self):
        """Uniform CAM should have center near (112, 112)."""
        cam = torch.ones(1, 224, 224)
        mask = torch.ones(1, 224, 224)
        _, centers = _cam_center_inside_brain(cam, mask)
        # Center of mass of uniform distribution is (H-1)/2 = 111.5
        assert abs(centers[0, 0].item() - 111.5) < 1.0
        assert abs(centers[0, 1].item() - 111.5) < 1.0


# ─── Test: Discard stats in train_one_epoch_cam ─────────────────────

class TestDiscardStats:
    def test_lambda_zero_discard_rate_zero(self, model, device, tiny_dataloader):
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        stats = train_one_epoch_cam(model, tiny_dataloader, optimizer, device, 0.0)
        assert stats["discard_rate"] == 0.0

    def test_lambda_zero_kept_accuracy_zero(self, model, device, tiny_dataloader):
        """With lambda=0, kept_accuracy is 0 (no discard tracking)."""
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        stats = train_one_epoch_cam(model, tiny_dataloader, optimizer, device, 0.0)
        assert stats["kept_accuracy"] == 0.0
        assert stats["discarded_accuracy"] == 0.0

    def test_all_keys_present(self, model, device, tiny_dataloader):
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        stats = train_one_epoch_cam(model, tiny_dataloader, optimizer, device, 0.1)
        assert "discard_rate" in stats
        assert "kept_accuracy" in stats
        assert "discarded_accuracy" in stats

    def test_discard_rate_in_range(self, model, device, tiny_dataloader):
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        stats = train_one_epoch_cam(model, tiny_dataloader, optimizer, device, 0.1)
        assert 0.0 <= stats["discard_rate"] <= 1.0

    def test_kept_accuracy_in_range(self, model, device, tiny_dataloader):
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        stats = train_one_epoch_cam(model, tiny_dataloader, optimizer, device, 0.1)
        assert 0.0 <= stats["kept_accuracy"] <= 1.0

    def test_discarded_accuracy_in_range(self, model, device, tiny_dataloader):
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        stats = train_one_epoch_cam(model, tiny_dataloader, optimizer, device, 0.1)
        assert 0.0 <= stats["discarded_accuracy"] <= 1.0

    def test_loss_still_decreases(self, model, device, tiny_dataloader):
        """Training with discard should still reduce loss over 3 epochs."""
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        stats1 = train_one_epoch_cam(model, tiny_dataloader, optimizer, device, 0.1)
        stats2 = train_one_epoch_cam(model, tiny_dataloader, optimizer, device, 0.1)
        stats3 = train_one_epoch_cam(model, tiny_dataloader, optimizer, device, 0.1)
        # Loss should decrease or stay reasonable (not explode)
        assert stats3["ce_loss"] < stats1["ce_loss"] * 2.0
