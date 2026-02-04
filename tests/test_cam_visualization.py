#!/usr/bin/env python3
"""
Tests for CAM Visualization Module
===================================

Tests the CAM visualization with configurable UI controls.

Run with:
    pytest tests/test_cam_visualization.py -v

Author: AutoScanAI Team
Date: January 2025
"""

import sys
from pathlib import Path
import pytest
import numpy as np
import json

# Add src to path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cam_visualization import (
    VisualizationConfig,
    BoundingBox,
    VisualizationResult,
    CAMVisualizer,
    visualize_cam,
    compute_cam_stats,
    save_cam_debug,
    CAMDebugResult,
)


# =============================================================================
# FIXTURES
# =============================================================================

@pytest.fixture
def synthetic_mri():
    """Create synthetic MRI image."""
    size = 224
    mri = np.zeros((size, size), dtype=np.float32)
    y, x = np.ogrid[:size, :size]
    center = size // 2
    brain = ((x - center) ** 2 / (0.4 * size) ** 2 +
             (y - center) ** 2 / (0.45 * size) ** 2) < 1
    np.random.seed(42)
    mri[brain] = 0.5 + np.random.rand(brain.sum()) * 0.3
    mri += np.random.rand(size, size) * 0.1
    return mri


@pytest.fixture
def synthetic_cam():
    """Create synthetic CAM with known regions."""
    size = 224
    cam = np.zeros((size, size), dtype=np.float32)
    y, x = np.ogrid[:size, :size]
    center = size // 2

    # Large activation
    large = ((x - center - 20) ** 2 + (y - center + 10) ** 2) < 900
    cam[large] = 0.8

    # Small activation
    small = ((x - center + 50) ** 2 + (y - center - 40) ** 2) < 200
    cam[small] = 0.6

    return cam


@pytest.fixture
def default_config():
    """Default visualization config."""
    return VisualizationConfig()


# =============================================================================
# CONFIG TESTS
# =============================================================================

class TestVisualizationConfig:
    """Test VisualizationConfig class."""

    def test_default_values(self):
        """Config should have sensible defaults."""
        config = VisualizationConfig()
        assert config.opacity == 0.5
        assert config.threshold == 0.5
        assert config.blur_sigma == 1.0
        assert config.colormap == "jet"

    def test_custom_values(self):
        """Config should accept custom values."""
        config = VisualizationConfig(opacity=0.8, threshold=0.3, blur_sigma=2.5)
        assert config.opacity == 0.8
        assert config.threshold == 0.3
        assert config.blur_sigma == 2.5

    def test_to_dict(self):
        """Config should serialize to dict."""
        config = VisualizationConfig(opacity=0.7)
        d = config.to_dict()
        assert isinstance(d, dict)
        assert d['opacity'] == 0.7

    def test_from_dict(self):
        """Config should deserialize from dict."""
        d = {'opacity': 0.6, 'threshold': 0.4}
        config = VisualizationConfig.from_dict(d)
        assert config.opacity == 0.6
        assert config.threshold == 0.4


# =============================================================================
# VISUALIZER TESTS
# =============================================================================

class TestCAMVisualizer:
    """Test CAMVisualizer class."""

    def test_preprocess_mri_normalizes(self, synthetic_mri):
        """MRI preprocessing should normalize to 0-1."""
        viz = CAMVisualizer()
        mri_proc = viz.preprocess_mri(synthetic_mri)

        assert mri_proc.min() >= 0
        assert mri_proc.max() <= 1
        assert mri_proc.dtype == np.float32

    def test_preprocess_cam_normalizes(self, synthetic_cam):
        """CAM preprocessing should normalize to 0-1."""
        viz = CAMVisualizer()
        cam_proc = viz.preprocess_cam(synthetic_cam)

        assert cam_proc.min() >= 0
        assert cam_proc.max() <= 1

    def test_preprocess_cam_applies_blur(self, synthetic_cam):
        """CAM preprocessing should apply blur when sigma > 0."""
        config = VisualizationConfig(blur_sigma=3.0)
        viz = CAMVisualizer(config)
        cam_proc = viz.preprocess_cam(synthetic_cam)

        # Blurred CAM should be smoother (lower variance in gradients)
        config_no_blur = VisualizationConfig(blur_sigma=0)
        viz_no_blur = CAMVisualizer(config_no_blur)
        cam_no_blur = viz_no_blur.preprocess_cam(synthetic_cam)

        # Check that values differ
        assert not np.allclose(cam_proc, cam_no_blur)

    def test_create_overlay_rgb(self, synthetic_mri, synthetic_cam):
        """Overlay should produce RGB image."""
        viz = CAMVisualizer()
        mri = viz.preprocess_mri(synthetic_mri)
        cam = viz.preprocess_cam(synthetic_cam, mri.shape)
        overlay = viz.create_overlay(mri, cam)

        assert overlay.ndim == 3
        assert overlay.shape[2] == 3
        assert overlay.min() >= 0
        assert overlay.max() <= 1

    def test_create_binary_mask_threshold(self, synthetic_cam):
        """Binary mask should respect threshold."""
        config_low = VisualizationConfig(threshold=0.3)
        config_high = VisualizationConfig(threshold=0.7)

        viz_low = CAMVisualizer(config_low)
        viz_high = CAMVisualizer(config_high)

        cam = viz_low.preprocess_cam(synthetic_cam)
        mask_low = viz_low.create_binary_mask(cam)
        mask_high = viz_high.create_binary_mask(cam)

        # Lower threshold = more pixels
        assert mask_low.sum() >= mask_high.sum()

    def test_extract_bounding_boxes(self, synthetic_cam):
        """Should extract bounding boxes from mask."""
        viz = CAMVisualizer(VisualizationConfig(threshold=0.3, min_bbox_area=50))
        cam = viz.preprocess_cam(synthetic_cam)
        mask = viz.create_binary_mask(cam)
        boxes = viz.extract_bounding_boxes(mask, cam)

        assert len(boxes) > 0
        for box in boxes:
            assert isinstance(box, BoundingBox)
            assert box.width > 0
            assert box.height > 0
            assert box.area > 0
            assert 0 <= box.confidence <= 1

    def test_bounding_boxes_sorted_by_confidence(self, synthetic_cam):
        """Bounding boxes should be sorted by confidence descending."""
        viz = CAMVisualizer(VisualizationConfig(threshold=0.3, min_bbox_area=10))
        cam = viz.preprocess_cam(synthetic_cam)
        mask = viz.create_binary_mask(cam)
        boxes = viz.extract_bounding_boxes(mask, cam)

        if len(boxes) > 1:
            for i in range(len(boxes) - 1):
                assert boxes[i].confidence >= boxes[i + 1].confidence


# =============================================================================
# RENDER TESTS
# =============================================================================

class TestRendering:
    """Test rendering functions."""

    def test_render_mri(self, synthetic_mri, tmp_path):
        """render_mri should produce image."""
        viz = CAMVisualizer()
        output_path = tmp_path / "mri.png"

        img = viz.render_mri(synthetic_mri, output_path)

        assert img.ndim == 3
        assert output_path.exists()

    def test_render_mri_cam(self, synthetic_mri, synthetic_cam, tmp_path):
        """render_mri_cam should produce overlay image."""
        viz = CAMVisualizer()
        output_path = tmp_path / "overlay.png"

        img = viz.render_mri_cam(synthetic_mri, synthetic_cam, output_path)

        assert img.ndim == 3
        assert output_path.exists()

    def test_render_binary_mask(self, synthetic_cam, tmp_path):
        """render_binary_mask should produce mask image."""
        viz = CAMVisualizer()
        output_path = tmp_path / "mask.png"

        img, mask = viz.render_binary_mask(synthetic_cam, output_path=output_path)

        assert img.ndim == 3
        assert mask.dtype == bool
        assert output_path.exists()

    def test_render_bbox_overlay(self, synthetic_mri, synthetic_cam, tmp_path):
        """render_bbox_overlay should produce image with boxes."""
        viz = CAMVisualizer(VisualizationConfig(threshold=0.3))
        output_path = tmp_path / "bbox.png"

        img, boxes = viz.render_bbox_overlay(
            synthetic_mri, synthetic_cam, output_path=output_path
        )

        assert img.ndim == 3
        assert isinstance(boxes, list)
        assert output_path.exists()

    def test_render_combined(self, synthetic_mri, synthetic_cam, tmp_path):
        """render_combined should produce 2x2 grid."""
        viz = CAMVisualizer()
        output_path = tmp_path / "combined.png"

        img = viz.render_combined(synthetic_mri, synthetic_cam, output_path=output_path)

        assert img.ndim == 3
        assert output_path.exists()

    def test_render_all_creates_all_files(self, synthetic_mri, synthetic_cam, tmp_path):
        """render_all should create all output files."""
        viz = CAMVisualizer()
        result = viz.render_all(synthetic_mri, synthetic_cam, tmp_path, prefix="test")

        assert result.mri_path.exists()
        assert result.mri_cam_path.exists()
        assert result.binary_mask_path.exists()
        assert result.bbox_overlay_path.exists()
        assert result.combined_path.exists()
        assert (tmp_path / "test_metadata.json").exists()

    def test_render_all_result_structure(self, synthetic_mri, synthetic_cam, tmp_path):
        """render_all should return proper VisualizationResult."""
        viz = CAMVisualizer()
        result = viz.render_all(synthetic_mri, synthetic_cam, tmp_path)

        assert isinstance(result, VisualizationResult)
        assert result.config is not None
        assert isinstance(result.bounding_boxes, list)

    def test_render_all_with_keep_arrays(self, synthetic_mri, synthetic_cam, tmp_path):
        """render_all should keep arrays when requested."""
        viz = CAMVisualizer()
        result = viz.render_all(synthetic_mri, synthetic_cam, tmp_path, keep_arrays=True)

        assert result.mri_array is not None
        assert result.cam_array is not None
        assert result.overlay_array is not None
        assert result.mask_array is not None


# =============================================================================
# CONVENIENCE FUNCTION TESTS
# =============================================================================

class TestConvenienceFunctions:
    """Test convenience functions."""

    def test_visualize_cam(self, synthetic_mri, synthetic_cam, tmp_path):
        """visualize_cam should work with custom parameters."""
        result = visualize_cam(
            synthetic_mri, synthetic_cam,
            output_dir=tmp_path,
            opacity=0.7,
            threshold=0.4,
            blur_sigma=1.5,
        )

        assert result.config.opacity == 0.7
        assert result.config.threshold == 0.4
        assert result.config.blur_sigma == 1.5
        assert result.mri_path.exists()


# =============================================================================
# UI CONTROL EFFECT TESTS
# =============================================================================

class TestUIControls:
    """Test that UI controls have expected effects."""

    def test_opacity_affects_overlay(self, synthetic_mri, synthetic_cam):
        """Different opacity values should produce different overlays."""
        viz_low = CAMVisualizer(VisualizationConfig(opacity=0.2))
        viz_high = CAMVisualizer(VisualizationConfig(opacity=0.8))

        mri = viz_low.preprocess_mri(synthetic_mri)
        cam = viz_low.preprocess_cam(synthetic_cam, mri.shape)

        overlay_low = viz_low.create_overlay(mri, cam)
        overlay_high = viz_high.create_overlay(mri, cam)

        # High opacity should show more CAM color
        assert not np.allclose(overlay_low, overlay_high)

    def test_threshold_affects_mask_area(self, synthetic_cam):
        """Higher threshold should produce smaller mask."""
        thresholds = [0.2, 0.5, 0.8]
        areas = []

        for th in thresholds:
            viz = CAMVisualizer(VisualizationConfig(threshold=th))
            cam = viz.preprocess_cam(synthetic_cam)
            mask = viz.create_binary_mask(cam)
            areas.append(mask.sum())

        # Areas should decrease with increasing threshold
        assert areas[0] >= areas[1] >= areas[2]

    def test_blur_sigma_affects_smoothness(self, synthetic_cam):
        """Higher blur sigma should produce smoother CAM."""
        viz_no_blur = CAMVisualizer(VisualizationConfig(blur_sigma=0))
        viz_blur = CAMVisualizer(VisualizationConfig(blur_sigma=5.0))

        cam_no_blur = viz_no_blur.preprocess_cam(synthetic_cam)
        cam_blur = viz_blur.preprocess_cam(synthetic_cam)

        # Blurred version should have lower variance
        var_no_blur = np.var(cam_no_blur)
        var_blur = np.var(cam_blur)

        assert var_blur < var_no_blur


# =============================================================================
# METADATA TESTS
# =============================================================================

class TestMetadata:
    """Test metadata saving."""

    def test_metadata_json_valid(self, synthetic_mri, synthetic_cam, tmp_path):
        """Saved metadata should be valid JSON."""
        viz = CAMVisualizer()
        viz.render_all(synthetic_mri, synthetic_cam, tmp_path, prefix="test")

        metadata_path = tmp_path / "test_metadata.json"
        with open(metadata_path) as f:
            data = json.load(f)

        assert 'config' in data
        assert 'bounding_boxes' in data
        assert data['config']['opacity'] == 0.5

    def test_result_to_dict(self, synthetic_mri, synthetic_cam, tmp_path):
        """VisualizationResult.to_dict should be JSON-serializable."""
        viz = CAMVisualizer()
        result = viz.render_all(synthetic_mri, synthetic_cam, tmp_path)

        d = result.to_dict()
        json_str = json.dumps(d)  # Should not raise

        assert 'bounding_boxes' in d
        assert 'config' in d


# =============================================================================
# EDGE CASE TESTS FOR compute_cam_stats
# =============================================================================

class TestComputeCamStatsEdgeCases:
    """Test edge cases for compute_cam_stats function.

    Tests the following invariants:
    - If mask_sum == 0: component_count=0, largest_component_area=0, coverage_percent=0
    - If total_pixels == 0: coverage_percent=None
    - Connected components only computed when mask_sum > 0
    """

    def test_empty_mask_returns_zero_components(self):
        """Empty binary mask should return zero components."""
        raw_cam = np.zeros((64, 64), dtype=np.float32)
        normalized_cam = np.zeros((64, 64), dtype=np.float32)
        binary_mask = np.zeros((64, 64), dtype=np.uint8)

        stats = compute_cam_stats(raw_cam, normalized_cam, binary_mask, threshold=0.5)

        # INVARIANT: If mask_sum == 0, component_count=0, largest_component_area=0
        assert stats['component_count'] == 0
        assert stats['largest_component_area'] == 0
        assert stats['coverage_percent'] == 0.0
        assert stats['positive_pixels'] == 0

    def test_nonempty_mask_computes_components(self):
        """Non-empty binary mask should compute connected components."""
        raw_cam = np.random.rand(64, 64).astype(np.float32)
        normalized_cam = raw_cam / raw_cam.max()

        # Create mask with two separate components
        binary_mask = np.zeros((64, 64), dtype=np.uint8)
        binary_mask[10:20, 10:20] = 1  # Component 1: 100 pixels
        binary_mask[40:55, 40:55] = 1  # Component 2: 225 pixels

        stats = compute_cam_stats(raw_cam, normalized_cam, binary_mask, threshold=0.5)

        # INVARIANT: Components computed because mask_sum > 0
        assert stats['component_count'] == 2
        assert stats['largest_component_area'] == 225  # Larger component
        assert stats['positive_pixels'] == 100 + 225

    def test_single_component_mask(self):
        """Single connected component should be detected."""
        raw_cam = np.random.rand(32, 32).astype(np.float32)
        normalized_cam = raw_cam / raw_cam.max()

        binary_mask = np.zeros((32, 32), dtype=np.uint8)
        binary_mask[8:24, 8:24] = 1  # Single component: 256 pixels

        stats = compute_cam_stats(raw_cam, normalized_cam, binary_mask, threshold=0.5)

        assert stats['component_count'] == 1
        assert stats['largest_component_area'] == 256
        assert stats['positive_pixels'] == 256

    def test_coverage_percent_calculation(self):
        """Coverage percentage should be correctly calculated."""
        raw_cam = np.ones((10, 10), dtype=np.float32)
        normalized_cam = np.ones((10, 10), dtype=np.float32)

        # Half the pixels above threshold
        binary_mask = np.zeros((10, 10), dtype=np.uint8)
        binary_mask[:5, :] = 1  # 50 pixels out of 100

        stats = compute_cam_stats(raw_cam, normalized_cam, binary_mask, threshold=0.5)

        assert stats['total_pixels'] == 100
        assert stats['positive_pixels'] == 50
        assert stats['coverage_percent'] == 50.0

    def test_entropy_with_empty_cam(self):
        """Entropy should be 0 for empty CAM."""
        raw_cam = np.zeros((32, 32), dtype=np.float32)
        normalized_cam = np.zeros((32, 32), dtype=np.float32)
        binary_mask = np.zeros((32, 32), dtype=np.uint8)

        stats = compute_cam_stats(raw_cam, normalized_cam, binary_mask, threshold=0.5)

        assert stats['entropy'] == 0.0

    def test_histogram_bins(self):
        """Histogram should have correct bin structure."""
        raw_cam = np.random.rand(64, 64).astype(np.float32)
        normalized_cam = raw_cam / raw_cam.max()
        binary_mask = (normalized_cam > 0.5).astype(np.uint8)

        stats = compute_cam_stats(raw_cam, normalized_cam, binary_mask, threshold=0.5)

        assert 'histogram' in stats
        assert len(stats['histogram']['counts']) == 10
        assert len(stats['histogram']['bin_edges']) == 11
        assert len(stats['histogram']['bin_labels']) == 10

    def test_stats_json_serializable(self):
        """Stats should be JSON serializable."""
        raw_cam = np.random.rand(32, 32).astype(np.float32)
        normalized_cam = raw_cam / raw_cam.max()
        binary_mask = (normalized_cam > 0.5).astype(np.uint8)

        stats = compute_cam_stats(raw_cam, normalized_cam, binary_mask, threshold=0.5)

        # Should not raise
        json_str = json.dumps(stats)
        assert isinstance(json_str, str)

    def test_shape_in_stats(self):
        """Shape should be included in stats."""
        raw_cam = np.random.rand(48, 64).astype(np.float32)
        normalized_cam = raw_cam / raw_cam.max()
        binary_mask = np.zeros((48, 64), dtype=np.uint8)

        stats = compute_cam_stats(raw_cam, normalized_cam, binary_mask, threshold=0.5)

        assert stats['shape'] == [48, 64]


# =============================================================================
# EDGE CASE TESTS FOR save_cam_debug
# =============================================================================

class TestSaveCamDebugEdgeCases:
    """Test edge cases for save_cam_debug function."""

    def test_empty_cam_creates_files(self, tmp_path):
        """Empty CAM should still create all debug files."""
        raw_cam = np.zeros((64, 64), dtype=np.float32)
        mri_image = np.random.rand(64, 64).astype(np.float32) * 255

        result = save_cam_debug(
            output_dir=tmp_path,
            raw_cam=raw_cam,
            mri_image=mri_image,
            threshold=0.5,
        )

        assert result.raw_cam_path.exists()
        assert result.normalized_cam_path.exists()
        assert result.overlay_path.exists()
        assert result.thresholded_mask_path.exists()
        assert result.stats_json_path.exists()

    def test_empty_cam_stats_have_zero_coverage(self, tmp_path):
        """Empty CAM should have zero coverage in stats."""
        raw_cam = np.zeros((32, 32), dtype=np.float32)

        result = save_cam_debug(
            output_dir=tmp_path,
            raw_cam=raw_cam,
            threshold=0.5,
        )

        assert result.stats['coverage_percent'] == 0.0
        assert result.stats['component_count'] == 0
        assert result.stats['largest_component_area'] == 0

    def test_preprocessed_tensor_4d(self, tmp_path):
        """Should handle 4D preprocessed tensor (batch dim)."""
        raw_cam = np.random.rand(32, 32).astype(np.float32)
        preprocessed_tensor = np.random.rand(1, 1, 32, 32).astype(np.float32)

        result = save_cam_debug(
            output_dir=tmp_path,
            raw_cam=raw_cam,
            preprocessed_tensor=preprocessed_tensor,
            threshold=0.5,
        )

        assert result.preprocessed_preview_path.exists()

    def test_result_to_dict_serializable(self, tmp_path):
        """CAMDebugResult.to_dict should be JSON serializable."""
        raw_cam = np.random.rand(32, 32).astype(np.float32)

        result = save_cam_debug(
            output_dir=tmp_path,
            raw_cam=raw_cam,
            threshold=0.5,
        )

        result_dict = result.to_dict()
        json_str = json.dumps(result_dict)
        assert isinstance(json_str, str)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
