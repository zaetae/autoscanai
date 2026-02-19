#!/usr/bin/env python3
"""
Tests for 5th Invalid Class Feature
====================================

Tests FC layer extension, invalid image generation helpers, and
non-diagnostic result handling.

Run with:
    pytest tests/test_invalid_class.py -v
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


# =========================================================================
# FC Layer Extension
# =========================================================================

class TestFCLayerExtension:
    """Tests for extend_fc_layer() in train_5class_invalid.py."""

    @pytest.fixture(autouse=True)
    def setup(self):
        from train_5class_invalid import extend_fc_layer
        self.extend_fc_layer = extend_fc_layer
        # Build a mock 4-class state dict
        self.sd_4class = {
            "backbone.conv1.weight": torch.randn(64, 1, 7, 7),
            "backbone.fc.weight": torch.randn(4, 512),
            "backbone.fc.bias": torch.randn(4),
            "temperature": torch.tensor([0.99]),
        }

    def test_extended_weight_shape(self):
        sd5 = self.extend_fc_layer(self.sd_4class)
        assert sd5["backbone.fc.weight"].shape == (5, 512)

    def test_extended_bias_shape(self):
        sd5 = self.extend_fc_layer(self.sd_4class)
        assert sd5["backbone.fc.bias"].shape == (5,)

    def test_first_four_rows_preserved(self):
        sd5 = self.extend_fc_layer(self.sd_4class)
        torch.testing.assert_close(
            sd5["backbone.fc.weight"][:4],
            self.sd_4class["backbone.fc.weight"],
        )

    def test_first_four_bias_preserved(self):
        sd5 = self.extend_fc_layer(self.sd_4class)
        torch.testing.assert_close(
            sd5["backbone.fc.bias"][:4],
            self.sd_4class["backbone.fc.bias"],
        )

    def test_fifth_row_is_zero(self):
        sd5 = self.extend_fc_layer(self.sd_4class)
        assert torch.all(sd5["backbone.fc.weight"][4] == 0)

    def test_fifth_bias_is_positive(self):
        sd5 = self.extend_fc_layer(self.sd_4class)
        assert sd5["backbone.fc.bias"][4].item() > 0

    def test_non_fc_keys_unchanged(self):
        sd5 = self.extend_fc_layer(self.sd_4class)
        torch.testing.assert_close(
            sd5["backbone.conv1.weight"],
            self.sd_4class["backbone.conv1.weight"],
        )
        torch.testing.assert_close(
            sd5["temperature"],
            self.sd_4class["temperature"],
        )


# =========================================================================
# Invalid Image Generation
# =========================================================================

class TestInvalidImageGeneration:
    """Tests for generate_invalid_dataset.py helpers."""

    @pytest.fixture(autouse=True)
    def setup(self):
        from generate_invalid_dataset import (
            generate_random_noise,
            generate_blank_images,
        )
        self.generate_random_noise = generate_random_noise
        self.generate_blank_images = generate_blank_images

    def test_noise_correct_shape(self, tmp_path):
        import random
        rng = random.Random(42)
        count = self.generate_random_noise(5, tmp_path, rng)
        assert count == 5
        import cv2
        for p in tmp_path.glob("noise_*.jpg"):
            img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            assert img.shape == (224, 224)

    def test_blank_near_zero(self, tmp_path):
        import random
        import cv2
        rng = random.Random(42)
        count = self.generate_blank_images(10, tmp_path, rng)
        assert count == 10
        for p in tmp_path.glob("blank_*.jpg"):
            img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            assert img.shape == (224, 224)
            assert img.max() < 15  # near-zero after JPEG compression

    def test_noise_produces_files(self, tmp_path):
        import random
        rng = random.Random(0)
        self.generate_random_noise(3, tmp_path, rng)
        files = list(tmp_path.glob("noise_*.jpg"))
        assert len(files) == 3


# =========================================================================
# Non-Diagnostic Result Handling
# =========================================================================

class TestNonDiagnosticResult:
    """Tests for is_non_diagnostic field in InferencePolicyResult."""

    @pytest.fixture(autouse=True)
    def setup(self):
        from inference_policy import (
            InferencePolicyResult, BADGE_LOW, BADGE_HIGH,
            INVALID_CLASS_INDEX, CLASS_NAMES,
        )
        self.InferencePolicyResult = InferencePolicyResult
        self.BADGE_LOW = BADGE_LOW
        self.BADGE_HIGH = BADGE_HIGH
        self.INVALID_CLASS_INDEX = INVALID_CLASS_INDEX
        self.CLASS_NAMES = CLASS_NAMES

    def _make_result(self, **overrides):
        defaults = dict(
            primary_pred=0, primary_pred_name="glioma",
            primary_conf=0.92, primary_margin=0.40,
            view_preds=[0, 0, 0, 0], view_pred_names=["glioma"] * 4,
            agreement_count=4, agreement_pred=0, agreement_pred_name="glioma",
            final_pred=0, final_pred_name="glioma",
            was_overridden=False, override_reason=None,
            reliability_badge=self.BADGE_HIGH,
            needs_review=False, suppress_3d=False, show_warning=False,
            domain_temperature=0.29,
        )
        defaults.update(overrides)
        return self.InferencePolicyResult(**defaults)

    def test_invalid_pred_is_non_diagnostic(self):
        r = self._make_result(
            primary_pred=self.INVALID_CLASS_INDEX,
            primary_pred_name="invalid",
            is_non_diagnostic=True,
            non_diagnostic_message="Non-diagnostic input detected: scan quality issue",
        )
        assert r.is_non_diagnostic is True
        assert "scan quality" in r.non_diagnostic_message

    def test_to_dict_includes_message(self):
        r = self._make_result(
            is_non_diagnostic=True,
            non_diagnostic_message="Non-diagnostic input detected: scan quality issue",
        )
        d = r.to_dict()
        assert d["is_non_diagnostic"] is True
        assert "scan quality" in d["non_diagnostic_message"]

    def test_normal_pred_not_non_diagnostic(self):
        r = self._make_result()
        assert r.is_non_diagnostic is False
        d = r.to_dict()
        assert "is_non_diagnostic" not in d

    def test_invalid_class_index_value(self):
        assert self.INVALID_CLASS_INDEX == 4

    def test_class_names_include_invalid(self):
        assert "invalid" in self.CLASS_NAMES
        assert self.CLASS_NAMES[self.INVALID_CLASS_INDEX] == "invalid"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
