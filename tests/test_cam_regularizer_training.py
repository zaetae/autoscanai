#!/usr/bin/env python3
"""Tests for CAM-compactness regularizer integration in progressive domain training."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from train_progressive_domain import (
    DiverseModel,
    _compute_brain_masks_from_batch,
    _get_fc_layer,
    train_one_epoch_cam,
)
from cam_quality_loss import differentiable_cam, compute_cam_quality_loss


# ─── Fixtures ────────────────────────────────────────────────────────

@pytest.fixture
def device():
    return torch.device("cpu")


@pytest.fixture
def model(device):
    m = DiverseModel(num_classes=4).to(device)
    return m


@pytest.fixture
def tiny_dataloader():
    """16 synthetic (1, 224, 224) images with labels 0-3."""
    imgs = torch.randn(16, 1, 224, 224) * 0.229 + 0.485  # match normalization range
    labels = torch.tensor([0, 1, 2, 3] * 4, dtype=torch.long)
    ds = TensorDataset(imgs, labels)
    return DataLoader(ds, batch_size=4, shuffle=False)


# ─── Test: FC Layer Extraction ───────────────────────────────────────

class TestFCLayerExtraction:
    def test_returns_linear(self, model):
        fc = _get_fc_layer(model)
        assert isinstance(fc, nn.Linear)

    def test_correct_shape(self, model):
        fc = _get_fc_layer(model)
        assert fc.weight.shape == (4, 512)

    def test_sequential_fc(self, device):
        """Works if FC is wrapped in nn.Sequential."""
        m = DiverseModel(num_classes=4).to(device)
        m.backbone.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(512, 4))
        fc = _get_fc_layer(m)
        assert isinstance(fc, nn.Linear)
        assert fc.weight.shape == (4, 512)


# ─── Test: Brain Mask From Batch ─────────────────────────────────────

class TestBrainMaskFromBatch:
    def test_output_shape(self, device):
        imgs = torch.randn(4, 1, 224, 224) * 0.229 + 0.485
        masks = _compute_brain_masks_from_batch(imgs, device)
        assert masks.shape == (4, 224, 224)

    def test_output_values_binary(self, device):
        imgs = torch.randn(4, 1, 224, 224) * 0.229 + 0.485
        masks = _compute_brain_masks_from_batch(imgs, device)
        unique = torch.unique(masks)
        assert all(v in [0.0, 1.0] for v in unique.tolist())

    def test_output_device(self, device):
        imgs = torch.randn(2, 1, 224, 224)
        masks = _compute_brain_masks_from_batch(imgs, device)
        assert masks.device == device

    def test_output_dtype(self, device):
        imgs = torch.randn(2, 1, 224, 224)
        masks = _compute_brain_masks_from_batch(imgs, device)
        assert masks.dtype == torch.float32


# ─── Test: Hook Captures Activations ─────────────────────────────────

class TestHookCaptures:
    def test_layer4_activations_shape(self, model, device):
        store = {}

        def hook_fn(module, inp, out):
            store["layer4"] = out

        hook = model.backbone.layer4.register_forward_hook(hook_fn)
        x = torch.randn(2, 1, 224, 224, device=device)
        _ = model(x)
        hook.remove()

        assert "layer4" in store
        assert store["layer4"].shape == (2, 512, 7, 7)

    def test_hook_removed_cleanly(self, model, device):
        store = {}

        def hook_fn(module, inp, out):
            store["layer4"] = out

        hook = model.backbone.layer4.register_forward_hook(hook_fn)
        hook.remove()

        x = torch.randn(2, 1, 224, 224, device=device)
        _ = model(x)
        assert "layer4" not in store


# ─── Test: CAM Loss Differentiable ───────────────────────────────────

class TestCAMLossDifferentiable:
    def test_backward_succeeds(self, model, device):
        store = {}

        def hook_fn(module, inp, out):
            store["layer4"] = out

        hook = model.backbone.layer4.register_forward_hook(hook_fn)

        imgs = torch.randn(4, 1, 224, 224, device=device)
        labels = torch.tensor([0, 1, 2, 3], device=device)

        logits = model(imgs)
        ce_loss = nn.functional.cross_entropy(logits, labels)

        layer4_act = store["layer4"]
        fc = _get_fc_layer(model)
        cam = differentiable_cam(layer4_act, fc.weight, labels)
        cam_loss, components = compute_cam_quality_loss(cam, brain_mask=None)

        total_loss = ce_loss + 0.1 * cam_loss
        total_loss.backward()
        hook.remove()

        # Model parameters should have gradients
        has_grad = any(p.grad is not None and p.grad.abs().sum() > 0
                       for p in model.parameters())
        assert has_grad

    def test_cam_loss_positive(self, model, device):
        store = {}

        def hook_fn(module, inp, out):
            store["layer4"] = out

        hook = model.backbone.layer4.register_forward_hook(hook_fn)

        imgs = torch.randn(4, 1, 224, 224, device=device)
        labels = torch.tensor([0, 1, 2, 3], device=device)
        _ = model(imgs)

        layer4_act = store["layer4"]
        fc = _get_fc_layer(model)
        cam = differentiable_cam(layer4_act, fc.weight, labels)
        cam_loss, components = compute_cam_quality_loss(cam, brain_mask=None)

        hook.remove()
        assert cam_loss.item() > 0
        assert components["entropy"] > 0


# ─── Test: train_one_epoch_cam ────────────────────────────────────────

class TestTrainOneEpochCam:
    def test_lambda_zero_returns_correct_keys(self, model, device, tiny_dataloader):
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        stats = train_one_epoch_cam(model, tiny_dataloader, optimizer, device, 0.0)

        expected_keys = {"loss", "ce_loss", "cam_loss", "accuracy",
                         "cam_entropy", "cam_edge", "cam_compactness",
                         "discard_rate", "kept_accuracy", "discarded_accuracy"}
        assert set(stats.keys()) == expected_keys

    def test_lambda_zero_cam_fields_zero(self, model, device, tiny_dataloader):
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        stats = train_one_epoch_cam(model, tiny_dataloader, optimizer, device, 0.0)

        assert stats["cam_loss"] == 0.0
        assert stats["cam_entropy"] == 0.0
        assert stats["cam_edge"] == 0.0
        assert stats["cam_compactness"] == 0.0

    def test_lambda_zero_loss_equals_ce(self, model, device, tiny_dataloader):
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        stats = train_one_epoch_cam(model, tiny_dataloader, optimizer, device, 0.0)

        assert abs(stats["loss"] - stats["ce_loss"]) < 1e-6

    def test_lambda_positive_cam_fields_nonzero(self, model, device, tiny_dataloader):
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        stats = train_one_epoch_cam(model, tiny_dataloader, optimizer, device, 0.1)

        assert stats["cam_loss"] > 0
        assert stats["cam_entropy"] > 0

    def test_lambda_positive_loss_greater_than_ce(self, model, device, tiny_dataloader):
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        stats = train_one_epoch_cam(model, tiny_dataloader, optimizer, device, 0.1)

        assert stats["loss"] > stats["ce_loss"]

    def test_accuracy_in_range(self, model, device, tiny_dataloader):
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        stats = train_one_epoch_cam(model, tiny_dataloader, optimizer, device, 0.1)

        assert 0.0 <= stats["accuracy"] <= 1.0

    def test_model_weights_updated(self, model, device, tiny_dataloader):
        """Verify model weights actually change during training."""
        fc_before = model.backbone.fc.weight.data.clone()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        train_one_epoch_cam(model, tiny_dataloader, optimizer, device, 0.1)
        fc_after = model.backbone.fc.weight.data

        assert not torch.allclose(fc_before, fc_after)
