#!/usr/bin/env python3
"""
Tests for Preprocessing Selector
=================================

Tests the 4 preprocessing pipelines, scoring criteria, and selector logic.

Run with:
    pytest tests/test_preprocess_selector.py -v
"""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from preprocess_selector import (
    _preprocess_none,
    _preprocess_histeq,
    _preprocess_clahe,
    _preprocess_percentile,
    PIPELINES,
    score_brain_mask_confidence,
    score_skull_edge_activation,
    score_cam_stability,
    PreprocessSelector,
    PreprocessResult,
)


# =========================================================================
# Preprocessing pipelines
# =========================================================================

class TestPipelines:
    """Tests for the 4 preprocessing functions."""

    @pytest.fixture
    def sample_image(self):
        rng = np.random.RandomState(42)
        img = rng.randint(20, 200, (224, 224), dtype=np.uint8)
        return img

    def test_none_returns_copy(self, sample_image):
        result = _preprocess_none(sample_image)
        np.testing.assert_array_equal(result, sample_image)
        assert result is not sample_image  # must be a copy

    def test_histeq_shape(self, sample_image):
        result = _preprocess_histeq(sample_image)
        assert result.shape == (224, 224)
        assert result.dtype == np.uint8

    def test_histeq_full_range(self, sample_image):
        result = _preprocess_histeq(sample_image)
        # Histogram equalization should spread pixel values
        assert result.max() >= 200
        assert result.min() <= 50

    def test_clahe_shape(self, sample_image):
        result = _preprocess_clahe(sample_image)
        assert result.shape == (224, 224)
        assert result.dtype == np.uint8

    def test_percentile_shape(self, sample_image):
        result = _preprocess_percentile(sample_image)
        assert result.shape == (224, 224)
        assert result.dtype == np.uint8

    def test_percentile_range(self, sample_image):
        result = _preprocess_percentile(sample_image)
        assert result.max() <= 255
        assert result.min() >= 0

    def test_percentile_constant_image(self):
        """Constant image should not crash."""
        img = np.full((224, 224), 100, dtype=np.uint8)
        result = _preprocess_percentile(img)
        assert result.shape == (224, 224)

    def test_all_four_pipelines_registered(self):
        assert set(PIPELINES.keys()) == {"none", "histEq", "CLAHE", "percentile"}


# =========================================================================
# Scoring criteria
# =========================================================================

class TestBrainMaskConfidence:
    """Tests for brain mask confidence scoring."""

    def test_score_in_range(self):
        img = np.random.RandomState(42).randint(0, 256, (224, 224), dtype=np.uint8)
        score = score_brain_mask_confidence(img)
        assert 0.0 <= score <= 1.0

    def test_blank_image_low_score(self):
        img = np.zeros((224, 224), dtype=np.uint8)
        score = score_brain_mask_confidence(img)
        assert score < 0.3

    def test_all_white_low_score(self):
        img = np.full((224, 224), 255, dtype=np.uint8)
        score = score_brain_mask_confidence(img)
        assert score < 0.3


class TestSkullEdgeActivation:
    """Tests for skull-edge activation scoring."""

    def test_score_in_range(self):
        img = np.random.RandomState(42).randint(0, 256, (224, 224), dtype=np.uint8)
        score = score_skull_edge_activation(img)
        assert 0.0 <= score <= 1.0

    def test_blank_image_returns_score(self):
        img = np.zeros((224, 224), dtype=np.uint8)
        score = score_skull_edge_activation(img)
        assert 0.0 <= score <= 1.0


class TestCAMStability:
    """Tests for CAM stability scoring."""

    def test_score_in_range(self):
        img = np.random.RandomState(42).randint(0, 256, (224, 224), dtype=np.uint8)
        score = score_cam_stability(img)
        assert 0.0 <= score <= 1.0

    def test_constant_image_high_stability(self):
        """Constant image has stable saliency (no edges)."""
        img = np.full((224, 224), 128, dtype=np.uint8)
        score = score_cam_stability(img)
        assert score >= 0.8

    def test_noisy_image_still_stable(self):
        """Even noisy images should have reasonable stability with small perturbations."""
        rng = np.random.RandomState(0)
        img = rng.randint(0, 256, (224, 224), dtype=np.uint8)
        score = score_cam_stability(img)
        assert score > 0.5


# =========================================================================
# PreprocessSelector
# =========================================================================

class TestPreprocessSelector:
    """Tests for the preprocessing selector."""

    @pytest.fixture
    def selector(self):
        return PreprocessSelector()

    @pytest.fixture
    def sample_image(self):
        rng = np.random.RandomState(42)
        img = np.zeros((224, 224), dtype=np.uint8)
        # Add a bright circular region (simulate brain)
        cv2 = __import__("cv2")
        cv2.circle(img, (112, 112), 80, 180, -1)
        # Add noise
        noise = rng.randint(0, 20, (224, 224), dtype=np.uint8)
        img = np.clip(img.astype(int) + noise.astype(int), 0, 255).astype(np.uint8)
        return img

    def test_returns_preprocess_result(self, selector, sample_image):
        result = selector.select(sample_image)
        assert isinstance(result, PreprocessResult)

    def test_selected_method_in_pipelines(self, selector, sample_image):
        result = selector.select(sample_image)
        assert result.selected_method in PIPELINES

    def test_selected_image_correct_shape(self, selector, sample_image):
        result = selector.select(sample_image)
        assert result.selected_image.shape == (224, 224)

    def test_all_images_populated(self, selector, sample_image):
        result = selector.select(sample_image)
        assert len(result.all_images) == 4
        for name in PIPELINES:
            assert name in result.all_images

    def test_scores_all_methods(self, selector, sample_image):
        result = selector.select(sample_image)
        assert len(result.scores) == 4
        for name in PIPELINES:
            assert name in result.scores
            s = result.scores[name]
            assert "brain_mask_confidence" in s
            assert "skull_edge_activation" in s
            assert "cam_stability" in s

    def test_composite_scores_all_methods(self, selector, sample_image):
        result = selector.select(sample_image)
        assert len(result.composite_scores) == 4
        for name in PIPELINES:
            assert name in result.composite_scores

    def test_best_has_highest_composite(self, selector, sample_image):
        result = selector.select(sample_image)
        best = result.selected_method
        best_score = result.composite_scores[best]
        for name, score in result.composite_scores.items():
            assert best_score >= score

    def test_to_dict(self, selector, sample_image):
        result = selector.select(sample_image)
        d = result.to_dict()
        assert "selected_method" in d
        assert "scores" in d
        assert "composite_scores" in d

    def test_custom_weights(self, sample_image):
        """Different weights should potentially select different methods."""
        s1 = PreprocessSelector(w_brain_mask=1.0, w_skull_edge=0.0, w_stability=0.0)
        s2 = PreprocessSelector(w_brain_mask=0.0, w_skull_edge=1.0, w_stability=0.0)
        r1 = s1.select(sample_image)
        r2 = s2.select(sample_image)
        # Both should return valid results
        assert r1.selected_method in PIPELINES
        assert r2.selected_method in PIPELINES


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
