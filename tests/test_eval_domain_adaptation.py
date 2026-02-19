#!/usr/bin/env python3
"""
Tests for Domain Adaptation Analysis
======================================

Unit tests for the stratified evaluation metrics:
- GradCAM computation on DiverseModel
- Tumor size, CAM compactness, blur level, slice position metrics
- Quantile-based binning
- Aggregation

Author: AutoScanAI Team
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_domain_adaptation import (
    DiverseModel,
    NumpyEncoder,
    compute_blur_level,
    compute_cam_compactness,
    compute_ece,
    compute_gradcam,
    compute_slice_position,
    compute_tumor_size,
    bin_values_quantile,
    aggregate_by_axis,
    load_progressive_model,
    NUM_CLASSES,
    CLASS_NAMES,
)


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def model():
    """A fresh DiverseModel on CPU."""
    m = DiverseModel(num_classes=NUM_CLASSES)
    m.eval()
    return m


@pytest.fixture
def dummy_tensor():
    """A dummy (1, 1, 224, 224) tensor."""
    return torch.randn(1, 1, 224, 224)


@pytest.fixture
def sample_heatmap():
    """A synthetic GradCAM-like heatmap with a concentrated blob."""
    hm = np.zeros((224, 224), dtype=np.float32)
    # Central blob
    y, x = np.ogrid[:224, :224]
    dist = ((x - 112) ** 2 + (y - 112) ** 2) ** 0.5
    hm[dist < 40] = 1.0
    hm[(dist >= 40) & (dist < 60)] = 0.5
    return hm


@pytest.fixture
def scattered_heatmap():
    """A synthetic scattered heatmap with several small blobs."""
    hm = np.zeros((224, 224), dtype=np.float32)
    for cx, cy in [(50, 50), (180, 50), (50, 180), (180, 180)]:
        y, x = np.ogrid[:224, :224]
        dist = ((x - cx) ** 2 + (y - cy) ** 2) ** 0.5
        hm[dist < 10] = 0.8
    return hm


# =============================================================================
# TestGradCAM
# =============================================================================

class TestGradCAM:
    def test_output_shape(self, model, dummy_tensor):
        target_layer = model.backbone.layer4[-1]
        heatmap = compute_gradcam(model, dummy_tensor, 0, target_layer)
        assert heatmap.shape == (224, 224)

    def test_output_range(self, model, dummy_tensor):
        target_layer = model.backbone.layer4[-1]
        heatmap = compute_gradcam(model, dummy_tensor, 0, target_layer)
        assert heatmap.min() >= 0.0
        assert heatmap.max() <= 1.0

    def test_not_all_zeros(self, model, dummy_tensor):
        target_layer = model.backbone.layer4[-1]
        heatmap = compute_gradcam(model, dummy_tensor, 0, target_layer)
        assert heatmap.sum() > 0, "GradCAM should have some non-zero activations"

    def test_different_classes_differ(self, model, dummy_tensor):
        target_layer = model.backbone.layer4[-1]
        hm0 = compute_gradcam(model, dummy_tensor, 0, target_layer)
        hm1 = compute_gradcam(model, dummy_tensor, 1, target_layer)
        # They should generally differ (not guaranteed for random weights,
        # but very unlikely to be identical)
        assert not np.allclose(hm0, hm1, atol=1e-4)


# =============================================================================
# TestTumorSize
# =============================================================================

class TestTumorSize:
    def test_notumor_returns_zero(self, sample_heatmap):
        assert compute_tumor_size(sample_heatmap, 0.3, is_notumor=True) == 0.0

    def test_range(self, sample_heatmap):
        ts = compute_tumor_size(sample_heatmap, 0.3, is_notumor=False)
        assert 0.0 <= ts <= 1.0

    def test_higher_threshold_smaller_size(self, sample_heatmap):
        ts_low = compute_tumor_size(sample_heatmap, 0.1)
        ts_high = compute_tumor_size(sample_heatmap, 0.8)
        assert ts_low >= ts_high

    def test_zero_heatmap(self):
        hm = np.zeros((224, 224), dtype=np.float32)
        assert compute_tumor_size(hm, 0.3) == 0.0


# =============================================================================
# TestCAMCompactness
# =============================================================================

class TestCAMCompactness:
    def test_concentrated_high_compactness(self, sample_heatmap):
        c = compute_cam_compactness(sample_heatmap, threshold=0.3)
        assert c > 0.5, f"Concentrated blob should be compact, got {c}"

    def test_scattered_lower_compactness(self, scattered_heatmap):
        c = compute_cam_compactness(scattered_heatmap, threshold=0.3)
        assert c < 0.3, f"Scattered blobs should be less compact, got {c}"

    def test_range(self, sample_heatmap):
        c = compute_cam_compactness(sample_heatmap, threshold=0.3)
        assert 0.0 <= c <= 1.0

    def test_zero_heatmap_returns_zero(self):
        hm = np.zeros((224, 224), dtype=np.float32)
        assert compute_cam_compactness(hm, 0.3) == 0.0

    def test_full_image_activation(self):
        """If entire image is activated, compactness should be ~1.0."""
        hm = np.ones((224, 224), dtype=np.float32)
        c = compute_cam_compactness(hm, 0.3)
        assert abs(c - 1.0) < 0.01


# =============================================================================
# TestBlurLevel
# =============================================================================

class TestBlurLevel:
    def test_sharp_vs_blurry(self):
        """Sharp image should have higher Laplacian variance than blurred."""
        # Sharp: random noise (high frequency content)
        sharp = np.random.randint(0, 255, (128, 128), dtype=np.uint8)
        # Blurry: heavily smoothed
        import cv2
        blurry = cv2.GaussianBlur(sharp, (31, 31), 10)

        blur_sharp = compute_blur_level(sharp)
        blur_blurry = compute_blur_level(blurry)
        assert blur_sharp > blur_blurry

    def test_returns_float(self):
        img = np.random.randint(0, 255, (64, 64), dtype=np.uint8)
        result = compute_blur_level(img)
        assert isinstance(result, float)
        assert result >= 0.0

    def test_handles_float_input(self):
        img = np.random.rand(64, 64).astype(np.float32)
        result = compute_blur_level(img)
        assert isinstance(result, float)


# =============================================================================
# TestSlicePosition
# =============================================================================

class TestSlicePosition:
    def test_returns_float_in_range(self):
        img = np.random.randint(0, 255, (128, 128), dtype=np.uint8)
        sp = compute_slice_position(img)
        assert isinstance(sp, float)
        assert 0.0 <= sp <= 1.0

    @pytest.mark.skipif(
        not (ROOT / "data" / "Training" / "glioma").exists(),
        reason="Training data not available",
    )
    def test_real_image(self):
        """Slice position on a real training image."""
        cls_dir = ROOT / "data" / "Training" / "glioma"
        jpg = sorted(cls_dir.glob("*.jpg"))[0]
        img = np.array(Image.open(jpg).convert("L"))
        sp = compute_slice_position(img)
        assert 0.0 < sp < 1.0


# =============================================================================
# TestBinning
# =============================================================================

class TestBinning:
    def test_balanced_bins(self):
        values = list(range(90))
        labels, bounds = bin_values_quantile(values, 3, ["a", "b", "c"])
        counts = {n: labels.count(n) for n in ["a", "b", "c"]}
        assert counts["a"] == 30
        assert counts["b"] == 30
        assert counts["c"] == 30

    def test_all_values_assigned(self):
        np.random.seed(42)
        values = np.random.rand(100).tolist()
        labels, bounds = bin_values_quantile(values, 3, ["lo", "mid", "hi"])
        assert len(labels) == 100
        assert all(l in ("lo", "mid", "hi") for l in labels)

    def test_boundary_dict(self):
        values = [1, 2, 3, 4, 5, 6, 7, 8, 9]
        labels, bounds = bin_values_quantile(values, 3, ["a", "b", "c"])
        assert "a" in bounds and "b" in bounds and "c" in bounds
        for name in ("a", "b", "c"):
            lo, hi = bounds[name]
            assert lo <= hi

    def test_constant_values(self):
        """If all values are the same, all should go in one bin."""
        values = [5.0] * 100
        labels, bounds = bin_values_quantile(values, 3, ["a", "b", "c"])
        assert len(labels) == 100
        # All should be in the same bin (first, since <= boundary)
        assert len(set(labels)) == 1


# =============================================================================
# TestAggregation
# =============================================================================

class TestAggregation:
    def test_aggregate_keys(self):
        data = [
            {"true_class": 0, "pred_class": 0, "probs": [0.9, 0.05, 0.03, 0.02], "bin": "a"},
            {"true_class": 1, "pred_class": 1, "probs": [0.1, 0.8, 0.05, 0.05], "bin": "a"},
            {"true_class": 0, "pred_class": 1, "probs": [0.3, 0.5, 0.1, 0.1], "bin": "b"},
            {"true_class": 2, "pred_class": 2, "probs": [0.05, 0.05, 0.85, 0.05], "bin": "b"},
        ]
        result = aggregate_by_axis(data, "bin")
        assert "a" in result and "b" in result
        for bin_name in ("a", "b"):
            assert "accuracy" in result[bin_name]
            assert "n_samples" in result[bin_name]
            assert "ece" in result[bin_name]
            assert "per_class" in result[bin_name]

    def test_accuracy_correct(self):
        data = [
            {"true_class": 0, "pred_class": 0, "probs": [0.9, 0.05, 0.03, 0.02], "bin": "x"},
            {"true_class": 1, "pred_class": 0, "probs": [0.6, 0.3, 0.05, 0.05], "bin": "x"},
        ]
        result = aggregate_by_axis(data, "bin")
        assert result["x"]["accuracy"] == 0.5  # 1 correct out of 2
        assert result["x"]["n_samples"] == 2


# =============================================================================
# TestECE
# =============================================================================

class TestECE:
    def test_perfect_calibration(self):
        n = 200
        probs = np.zeros((n, NUM_CLASSES))
        labels = np.random.randint(0, NUM_CLASSES, n)
        for i in range(n):
            probs[i, labels[i]] = 0.95
            for j in range(NUM_CLASSES):
                if j != labels[i]:
                    probs[i, j] = 0.05 / (NUM_CLASSES - 1)
        ece = compute_ece(probs, labels)
        assert ece < 0.1

    def test_ece_range(self):
        probs = np.random.dirichlet(np.ones(NUM_CLASSES), 100)
        labels = np.random.randint(0, NUM_CLASSES, 100)
        ece = compute_ece(probs, labels)
        assert 0.0 <= ece <= 1.0


# =============================================================================
# TestModelLoading
# =============================================================================

class TestModelLoading:
    @pytest.mark.skipif(
        not (ROOT / "models" / "progressive_stage3.pth").exists(),
        reason="Progressive stage 3 checkpoint not found",
    )
    def test_model_loads(self):
        model, ckpt = load_progressive_model(
            ROOT / "models" / "progressive_stage3.pth", "cpu"
        )
        assert isinstance(model, DiverseModel)
        # Forward pass works
        x = torch.randn(1, 1, 224, 224)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (1, NUM_CLASSES)

    @pytest.mark.skipif(
        not (ROOT / "models" / "progressive_stage3.pth").exists(),
        reason="Progressive stage 3 checkpoint not found",
    )
    def test_temperature_loaded(self):
        model, ckpt = load_progressive_model(
            ROOT / "models" / "progressive_stage3.pth", "cpu"
        )
        # Temperature should be the calibrated value (not default 1.0)
        T = model.temperature.item()
        assert T != 1.0, f"Temperature should be calibrated, got {T}"


# =============================================================================
# TestNumpyEncoder
# =============================================================================

class TestNumpyEncoder:
    def test_int(self):
        assert "42" in json.dumps({"v": np.int64(42)}, cls=NumpyEncoder)

    def test_float(self):
        assert "3.14" in json.dumps({"v": np.float32(3.14)}, cls=NumpyEncoder)

    def test_array(self):
        assert "[1, 2]" in json.dumps({"v": np.array([1, 2])}, cls=NumpyEncoder)
