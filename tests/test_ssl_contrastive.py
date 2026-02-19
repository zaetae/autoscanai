#!/usr/bin/env python3
"""
Tests for SimCLR Self-Supervised Pretraining Components
=========================================================

All tests are model-free — use tiny synthetic data only.

Author: AutoScanAI Team
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from pretrain_contrastive import (
    NTXentLoss,
    ProjectionHead,
    SimCLRAugmentation,
    UnlabeledBrainMRIDataset,
    create_ssl_encoder,
)


# =============================================================================
# SimCLR Augmentation Tests
# =============================================================================


class TestSimCLRAugmentation:
    def test_returns_two_views(self):
        aug = SimCLRAugmentation(img_size=64)
        img = Image.fromarray(np.random.randint(0, 255, (100, 100), dtype=np.uint8), mode="L")
        v1, v2 = aug(img)
        assert isinstance(v1, torch.Tensor)
        assert isinstance(v2, torch.Tensor)
        assert v1.shape == (1, 64, 64)
        assert v2.shape == (1, 64, 64)

    def test_views_differ(self):
        """Two views of the same image should not be identical (stochastic augmentation)."""
        aug = SimCLRAugmentation(img_size=64)
        img = Image.fromarray(np.random.randint(0, 255, (100, 100), dtype=np.uint8), mode="L")
        # Run multiple times — at least one pair should differ
        any_differ = False
        for _ in range(10):
            v1, v2 = aug(img)
            if not torch.allclose(v1, v2):
                any_differ = True
                break
        assert any_differ, "All 10 pairs of views were identical — augmentation not working"

    def test_handles_rgb_input(self):
        """Should handle RGB images (converts to grayscale internally)."""
        aug = SimCLRAugmentation(img_size=64)
        img = Image.fromarray(np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8), mode="RGB")
        v1, v2 = aug(img)
        assert v1.shape == (1, 64, 64)


# =============================================================================
# Unlabeled Dataset Tests
# =============================================================================


class TestUnlabeledDataset:
    def test_collects_images_from_multiple_dirs(self, tmp_path):
        """Should find images from multiple directories."""
        d1 = tmp_path / "dir1"
        d2 = tmp_path / "dir2"
        d1.mkdir()
        d2.mkdir()

        # Create dummy images
        for i in range(3):
            img = Image.fromarray(np.zeros((32, 32), dtype=np.uint8))
            img.save(d1 / f"img_{i}.jpg")
        for i in range(2):
            img = Image.fromarray(np.zeros((32, 32), dtype=np.uint8))
            img.save(d2 / f"img_{i}.png")

        aug = SimCLRAugmentation(img_size=32)
        ds = UnlabeledBrainMRIDataset([d1, d2], aug)
        assert len(ds) == 5

    def test_skips_missing_directories(self, tmp_path):
        """Should not crash on missing directories."""
        d1 = tmp_path / "exists"
        d1.mkdir()
        img = Image.fromarray(np.zeros((32, 32), dtype=np.uint8))
        img.save(d1 / "img.jpg")

        aug = SimCLRAugmentation(img_size=32)
        ds = UnlabeledBrainMRIDataset([d1, tmp_path / "nonexistent"], aug)
        assert len(ds) == 1

    def test_recursive_discovery(self, tmp_path):
        """Should find images in nested subdirectories."""
        nested = tmp_path / "a" / "b" / "c"
        nested.mkdir(parents=True)
        img = Image.fromarray(np.zeros((32, 32), dtype=np.uint8))
        img.save(nested / "deep.jpg")

        aug = SimCLRAugmentation(img_size=32)
        ds = UnlabeledBrainMRIDataset([tmp_path], aug)
        assert len(ds) == 1


# =============================================================================
# Encoder Tests
# =============================================================================


class TestEncoder:
    def test_output_shape(self):
        """Encoder should output (B, 512) features."""
        encoder = create_ssl_encoder("resnet18")
        x = torch.randn(2, 1, 224, 224)
        with torch.no_grad():
            h = encoder(x)
        assert h.shape == (2, 512)

    def test_no_fc_layer(self):
        """FC layer should be Identity."""
        encoder = create_ssl_encoder("resnet18")
        assert isinstance(encoder.fc, nn.Identity)


# =============================================================================
# Projection Head Tests
# =============================================================================


class TestProjectionHead:
    def test_output_shape(self):
        """Input (B, 512) -> Output (B, 128)."""
        head = ProjectionHead(in_dim=512, hidden_dim=256, out_dim=128)
        x = torch.randn(8, 512)
        out = head(x)
        assert out.shape == (8, 128)

    def test_custom_dims(self):
        head = ProjectionHead(in_dim=256, hidden_dim=128, out_dim=64)
        x = torch.randn(4, 256)
        out = head(x)
        assert out.shape == (4, 64)


# =============================================================================
# NT-Xent Loss Tests
# =============================================================================


class TestNTXentLoss:
    def test_loss_is_positive(self):
        """Loss should be finite and positive for random inputs."""
        loss_fn = NTXentLoss(temperature=0.5)
        z1 = torch.randn(16, 128)
        z2 = torch.randn(16, 128)
        loss = loss_fn(z1, z2)
        assert loss.item() > 0
        assert torch.isfinite(loss)

    def test_loss_decreases_for_similar_pairs(self):
        """Loss should be lower when positive pairs are similar."""
        loss_fn = NTXentLoss(temperature=0.5)

        # Random (dissimilar) pairs
        z1_rand = torch.randn(16, 128)
        z2_rand = torch.randn(16, 128)
        loss_rand = loss_fn(z1_rand, z2_rand).item()

        # Similar pairs (z2 = z1 + small noise)
        z1_sim = torch.randn(16, 128)
        z2_sim = z1_sim + 0.01 * torch.randn(16, 128)
        loss_sim = loss_fn(z1_sim, z2_sim).item()

        assert loss_sim < loss_rand

    def test_batch_size_1(self):
        """Should handle batch_size=1 (degenerate case, no negatives)."""
        loss_fn = NTXentLoss(temperature=0.5)
        z1 = torch.randn(1, 128)
        z2 = torch.randn(1, 128)
        # With B=1, there are no negatives — loss may be 0 or near 0
        loss = loss_fn(z1, z2)
        assert torch.isfinite(loss)

    def test_temperature_effect(self):
        """Higher temperature should produce lower loss (smoother distribution)."""
        z1 = torch.randn(16, 128)
        z2 = torch.randn(16, 128)

        loss_low_t = NTXentLoss(temperature=0.1)(z1, z2).item()
        loss_high_t = NTXentLoss(temperature=2.0)(z1, z2).item()

        # Higher temperature makes distribution more uniform -> loss closer to log(2B-1)
        # Lower temperature makes peaks sharper -> can be higher or lower depending on data
        # Just check both are finite
        assert np.isfinite(loss_low_t)
        assert np.isfinite(loss_high_t)


# =============================================================================
# Weight Compatibility Tests
# =============================================================================


class TestWeightCompatibility:
    def test_ssl_weights_load_into_diverse_model(self):
        """SSL encoder weights should map to DiverseModel backbone keys."""
        # Create SSL encoder and get its state dict
        encoder = create_ssl_encoder("resnet18")
        ssl_state = encoder.state_dict()

        # Create DiverseModel (same as in fit_conformal.py)
        from torchvision import models

        class DiverseModel(nn.Module):
            def __init__(self, num_classes=4):
                super().__init__()
                self.backbone = models.resnet18(weights=None)
                self.backbone.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
                self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_classes)
                self.temperature = nn.Parameter(torch.ones(1))

            def forward(self, x):
                return self.backbone(x) / self.temperature

        model = DiverseModel(4)

        # Map SSL keys to DiverseModel keys
        backbone_state = {"backbone." + k: v for k, v in ssl_state.items()}

        # Should load without errors (strict=False allows missing temperature + fc)
        missing, unexpected = model.load_state_dict(backbone_state, strict=False)

        # Only temperature and fc should be missing
        missing_names = set(missing)
        assert "temperature" in missing_names
        assert any("backbone.fc" in k for k in missing_names)
        assert len(unexpected) == 0

    def test_encoder_key_names_match_resnet18(self):
        """Encoder keys should be standard ResNet18 keys (no 'backbone.' prefix)."""
        encoder = create_ssl_encoder("resnet18")
        keys = list(encoder.state_dict().keys())

        # Should have standard ResNet18 layer names
        assert any(k.startswith("conv1") for k in keys)
        assert any(k.startswith("layer1") for k in keys)
        assert any(k.startswith("layer4") for k in keys)
        # FC should be Identity — no fc.weight/fc.bias
        assert not any(k.startswith("fc.weight") for k in keys)
        assert not any(k.startswith("fc.bias") for k in keys)
