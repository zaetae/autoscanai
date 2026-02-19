#!/usr/bin/env python3
"""
Tests for CAM-Guided Feature Suppression
==========================================

Tests the core pure functions used by the CAM feature suppression
training script:
  - create_cam_mask
  - suppress_non_cam_regions
  - compute_cam_compactness

Run with:
    pytest tests/test_cam_feature_suppression.py -v

Author: AutoScanAI Team
"""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from cam_feature_suppression import (
    create_cam_mask,
    suppress_non_cam_regions,
    compute_cam_compactness,
)


# =============================================================================
# TESTS: create_cam_mask
# =============================================================================

class TestCreateCamMask:
    """Tests for create_cam_mask()."""

    def test_above_threshold_is_true(self):
        cam = np.array([[0.5, 0.1], [0.8, 0.0]], dtype=np.float32)
        mask = create_cam_mask(cam, threshold=0.3)
        assert mask[0, 0] is np.True_
        assert mask[1, 0] is np.True_

    def test_below_threshold_is_false(self):
        cam = np.array([[0.5, 0.1], [0.8, 0.0]], dtype=np.float32)
        mask = create_cam_mask(cam, threshold=0.3)
        assert mask[0, 1] is np.False_
        assert mask[1, 1] is np.False_

    def test_all_zeros_cam(self):
        cam = np.zeros((10, 10), dtype=np.float32)
        mask = create_cam_mask(cam, threshold=0.3)
        assert mask.sum() == 0

    def test_all_ones_cam(self):
        cam = np.ones((10, 10), dtype=np.float32)
        mask = create_cam_mask(cam, threshold=0.3)
        assert mask.all()

    def test_custom_threshold(self):
        cam = np.array([[0.6, 0.4, 0.2]], dtype=np.float32)
        assert create_cam_mask(cam, threshold=0.5).sum() == 1
        assert create_cam_mask(cam, threshold=0.3).sum() == 2
        assert create_cam_mask(cam, threshold=0.1).sum() == 3

    def test_output_is_boolean(self):
        cam = np.random.rand(5, 5).astype(np.float32)
        mask = create_cam_mask(cam, threshold=0.5)
        assert mask.dtype == np.bool_

    def test_exact_threshold_is_excluded(self):
        """Pixels exactly at the threshold should NOT be included."""
        cam = np.array([[0.3]], dtype=np.float32)
        mask = create_cam_mask(cam, threshold=0.3)
        assert mask[0, 0] is np.False_


# =============================================================================
# TESTS: suppress_non_cam_regions
# =============================================================================

class TestSuppressNonCamRegions:
    """Tests for suppress_non_cam_regions()."""

    def test_keeps_cam_pixels(self):
        img = np.array([[100, 200], [50, 150]], dtype=np.uint8)
        mask = np.array([[True, False], [True, False]])
        result = suppress_non_cam_regions(img, mask, fill_value=0)
        assert result[0, 0] == 100
        assert result[1, 0] == 50

    def test_suppresses_non_cam_pixels(self):
        img = np.array([[100, 200], [50, 150]], dtype=np.uint8)
        mask = np.array([[True, False], [True, False]])
        result = suppress_non_cam_regions(img, mask, fill_value=0)
        assert result[0, 1] == 0
        assert result[1, 1] == 0

    def test_custom_fill_value(self):
        img = np.array([[100, 200], [50, 150]], dtype=np.uint8)
        mask = np.array([[True, False], [False, False]])
        result = suppress_non_cam_regions(img, mask, fill_value=128)
        assert result[0, 0] == 100
        assert result[0, 1] == 128
        assert result[1, 0] == 128
        assert result[1, 1] == 128

    def test_default_fill_is_mean(self):
        img = np.array([[0, 100, 200, 100]], dtype=np.uint8)
        mask = np.array([[True, False, False, False]])
        result = suppress_non_cam_regions(img, mask)
        # mean of [0, 100, 200, 100] = 100
        assert result[0, 1] == 100
        assert result[0, 2] == 100
        assert result[0, 3] == 100
        assert result[0, 0] == 0  # kept pixel

    def test_all_masked_returns_original(self):
        img = np.array([[42, 84], [21, 63]], dtype=np.uint8)
        mask = np.ones((2, 2), dtype=bool)
        result = suppress_non_cam_regions(img, mask, fill_value=0)
        np.testing.assert_array_equal(result, img)

    def test_none_masked_returns_fill(self):
        img = np.array([[42, 84], [21, 63]], dtype=np.uint8)
        mask = np.zeros((2, 2), dtype=bool)
        result = suppress_non_cam_regions(img, mask, fill_value=99)
        assert (result == 99).all()

    def test_output_dtype_matches_input(self):
        img = np.random.randint(0, 256, (10, 10), dtype=np.uint8)
        mask = np.random.rand(10, 10) > 0.5
        result = suppress_non_cam_regions(img, mask, fill_value=0)
        assert result.dtype == np.uint8

    def test_output_shape_matches_input(self):
        img = np.zeros((32, 32), dtype=np.uint8)
        mask = np.ones((32, 32), dtype=bool)
        result = suppress_non_cam_regions(img, mask)
        assert result.shape == (32, 32)


# =============================================================================
# TESTS: compute_cam_compactness
# =============================================================================

class TestComputeCamCompactness:
    """Tests for compute_cam_compactness()."""

    def test_compact_cam_in_brain(self):
        """Small CAM inside large brain → low compactness (good)."""
        cam = np.zeros((100, 100), dtype=np.float32)
        cam[40:60, 40:60] = 0.8  # 20x20 = 400 pixels active
        brain_mask = np.ones((100, 100), dtype=bool)  # 10000 pixels brain
        c = compute_cam_compactness(cam, brain_mask, cam_threshold=0.3)
        assert c == pytest.approx(400 / 10000, abs=1e-4)

    def test_diffuse_cam(self):
        """Large CAM covering entire brain → high compactness (bad)."""
        cam = np.ones((100, 100), dtype=np.float32)
        brain_mask = np.ones((100, 100), dtype=bool)
        c = compute_cam_compactness(cam, brain_mask, cam_threshold=0.3)
        assert c == pytest.approx(1.0, abs=1e-4)

    def test_no_cam_activation(self):
        """Zero CAM → compactness is 0."""
        cam = np.zeros((50, 50), dtype=np.float32)
        brain_mask = np.ones((50, 50), dtype=bool)
        c = compute_cam_compactness(cam, brain_mask, cam_threshold=0.3)
        assert c == pytest.approx(0.0)

    def test_no_brain_returns_one(self):
        """Empty brain mask → compactness defaults to 1.0."""
        cam = np.ones((50, 50), dtype=np.float32) * 0.5
        brain_mask = np.zeros((50, 50), dtype=bool)
        c = compute_cam_compactness(cam, brain_mask, cam_threshold=0.3)
        assert c == 1.0

    def test_cam_threshold_affects_result(self):
        """Higher threshold → fewer active pixels → lower compactness."""
        cam = np.random.rand(50, 50).astype(np.float32)
        brain_mask = np.ones((50, 50), dtype=bool)
        c_low = compute_cam_compactness(cam, brain_mask, cam_threshold=0.2)
        c_high = compute_cam_compactness(cam, brain_mask, cam_threshold=0.8)
        assert c_low > c_high

    def test_compactness_range(self):
        """Compactness should be in [0, 1] when CAM is within brain."""
        for _ in range(10):
            size = 50
            cam = np.random.rand(size, size).astype(np.float32)
            brain_mask = np.ones((size, size), dtype=bool)
            c = compute_cam_compactness(cam, brain_mask, cam_threshold=0.3)
            assert 0.0 <= c <= 1.0


# =============================================================================
# TESTS: Integration - suppression pipeline
# =============================================================================

class TestSuppressionPipeline:
    """Integration tests for the full suppression pipeline."""

    def test_roundtrip_cam_to_suppression(self):
        """CAM → mask → suppressed image: diagnostically relevant pixels kept."""
        np.random.seed(42)
        img = np.random.randint(0, 256, (224, 224), dtype=np.uint8)

        # Simulate CAM with hot spot in center
        cam = np.zeros((224, 224), dtype=np.float32)
        cam[90:130, 90:130] = 0.9

        cam_mask = create_cam_mask(cam, threshold=0.3)
        suppressed = suppress_non_cam_regions(img, cam_mask, fill_value=0)

        # Pixels inside hot spot should be preserved
        np.testing.assert_array_equal(
            suppressed[90:130, 90:130], img[90:130, 90:130])
        # Pixels outside should be zero
        assert suppressed[0, 0] == 0
        assert suppressed[223, 223] == 0

    def test_suppression_reduces_information(self):
        """Suppressed image should have less variance than original."""
        np.random.seed(42)
        img = np.random.randint(50, 200, (224, 224), dtype=np.uint8)

        cam = np.zeros((224, 224), dtype=np.float32)
        cam[100:120, 100:120] = 0.8

        cam_mask = create_cam_mask(cam, threshold=0.3)
        suppressed = suppress_non_cam_regions(img, cam_mask, fill_value=0)

        # Variance should be lower (most pixels are now 0)
        assert np.std(suppressed.astype(float)) < np.std(img.astype(float))

    def test_compactness_decreases_with_focused_training(self):
        """Simulate more focused CAM: compactness should drop."""
        brain_mask = np.ones((224, 224), dtype=bool)

        # Diffuse CAM
        cam_diffuse = np.random.rand(224, 224).astype(np.float32) * 0.6
        c_diffuse = compute_cam_compactness(cam_diffuse, brain_mask, 0.3)

        # Focused CAM
        cam_focused = np.zeros((224, 224), dtype=np.float32)
        cam_focused[80:140, 80:140] = 0.9
        c_focused = compute_cam_compactness(cam_focused, brain_mask, 0.3)

        assert c_focused < c_diffuse
