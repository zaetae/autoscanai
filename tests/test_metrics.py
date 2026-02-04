#!/usr/bin/env python3
"""
Tests for Centralized Metrics Module
=====================================

Tests compute_2d_metrics, compute_3d_metrics, and convenience functions
to ensure consistent output across the pipeline.

Run with:
    pytest tests/test_metrics.py -v

Author: AutoScanAI Team
Date: January 2025
"""

import sys
from pathlib import Path
import pytest
import numpy as np

# Add src to path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from metrics import (
    Metrics2D,
    Metrics3D,
    compute_2d_metrics,
    compute_3d_metrics,
    compute_coverage_percent,
    compute_tumor_ratio,
    estimate_volume_from_2d,
)


# =============================================================================
# FIXTURES
# =============================================================================

@pytest.fixture
def simple_2d_mask():
    """Create simple 2D binary mask with known properties."""
    mask = np.zeros((64, 64), dtype=np.uint8)
    # Add a circle in the center
    y, x = np.ogrid[:64, :64]
    circle = ((x - 32) ** 2 + (y - 32) ** 2) < 100
    mask[circle] = 1
    return mask


@pytest.fixture
def multi_component_2d_mask():
    """Create 2D mask with multiple disconnected components."""
    mask = np.zeros((64, 64), dtype=np.uint8)
    y, x = np.ogrid[:64, :64]
    # First component
    circle1 = ((x - 16) ** 2 + (y - 16) ** 2) < 36
    mask[circle1] = 1
    # Second component (larger)
    circle2 = ((x - 48) ** 2 + (y - 48) ** 2) < 64
    mask[circle2] = 1
    return mask


@pytest.fixture
def simple_3d_mask():
    """Create simple 3D binary mask with known properties."""
    mask = np.zeros((16, 32, 32), dtype=np.uint8)
    # Add a sphere
    z, y, x = np.ogrid[:16, :32, :32]
    sphere = ((z - 8) ** 2 + (y - 16) ** 2 + (x - 16) ** 2) < 36
    mask[sphere] = 1
    return mask


@pytest.fixture
def multi_component_3d_mask():
    """Create 3D mask with multiple disconnected components."""
    mask = np.zeros((16, 32, 32), dtype=np.uint8)
    z, y, x = np.ogrid[:16, :32, :32]
    # First component
    sphere1 = ((z - 4) ** 2 + (y - 8) ** 2 + (x - 8) ** 2) < 16
    mask[sphere1] = 1
    # Second component (larger)
    sphere2 = ((z - 12) ** 2 + (y - 24) ** 2 + (x - 24) ** 2) < 25
    mask[sphere2] = 1
    return mask


@pytest.fixture
def brain_mask_2d():
    """Create a 2D brain mask for ratio testing."""
    mask = np.zeros((64, 64), dtype=np.uint8)
    y, x = np.ogrid[:64, :64]
    # Larger ellipse representing brain
    brain = ((x - 32) ** 2 / 784 + (y - 32) ** 2 / 576) < 1
    mask[brain] = 1
    return mask


@pytest.fixture
def brain_mask_3d():
    """Create a 3D brain mask for ratio testing."""
    mask = np.zeros((16, 32, 32), dtype=np.uint8)
    z, y, x = np.ogrid[:16, :32, :32]
    # Ellipsoid representing brain
    brain = ((z - 8) ** 2 / 36 + (y - 16) ** 2 / 144 + (x - 16) ** 2 / 144) < 1
    mask[brain] = 1
    return mask


# =============================================================================
# TESTS: compute_2d_metrics
# =============================================================================

class TestCompute2DMetrics:
    """Tests for compute_2d_metrics function."""

    def test_basic_metrics(self, simple_2d_mask):
        """Test basic 2D metrics computation."""
        metrics = compute_2d_metrics(simple_2d_mask)

        assert isinstance(metrics, Metrics2D)
        assert metrics.area_px > 0
        assert metrics.total_pixels == 64 * 64
        assert metrics.area_ratio is not None
        assert 0 < metrics.area_ratio < 1
        assert metrics.centroid is not None
        assert len(metrics.centroid) == 2

    def test_empty_mask_invariants(self):
        """Test invariants when mask is empty (mask_sum == 0)."""
        empty_mask = np.zeros((64, 64), dtype=np.uint8)
        metrics = compute_2d_metrics(empty_mask)

        # INVARIANT: If mask_sum == 0
        assert metrics.area_px == 0
        assert metrics.centroid is None
        assert metrics.component_count == 0
        assert metrics.largest_component_area == 0
        assert metrics.bbox is None

    def test_empty_brain_mask_invariant(self, simple_2d_mask):
        """Test invariant when brain_mask is provided but empty."""
        empty_brain = np.zeros((64, 64), dtype=np.uint8)
        metrics = compute_2d_metrics(simple_2d_mask, brain_mask=empty_brain)

        # INVARIANT: If brain_mask is empty, tumor_ratio=None
        assert metrics.tumor_ratio is None
        assert metrics.coverage_percent is None
        assert metrics.brain_area_px == 0

    def test_tumor_ratio_with_brain_mask(self, simple_2d_mask, brain_mask_2d):
        """Test tumor ratio computation with brain mask."""
        metrics = compute_2d_metrics(simple_2d_mask, brain_mask=brain_mask_2d)

        assert metrics.brain_area_px is not None
        assert metrics.brain_area_px > 0
        assert metrics.tumor_ratio is not None
        assert metrics.tumor_ratio > 0
        assert metrics.coverage_percent is not None
        assert metrics.coverage_percent > 0

    def test_connected_components(self, multi_component_2d_mask):
        """Test connected component analysis."""
        metrics = compute_2d_metrics(multi_component_2d_mask, compute_components=True)

        assert metrics.component_count == 2
        assert metrics.largest_component_area > 0
        assert len(metrics.component_areas) == 2
        assert metrics.component_areas[0] >= metrics.component_areas[1]  # Sorted descending

    def test_components_only_when_mask_nonempty(self):
        """Test that components are only computed when mask is non-empty."""
        empty_mask = np.zeros((64, 64), dtype=np.uint8)
        metrics = compute_2d_metrics(empty_mask, compute_components=True)

        # Even with compute_components=True, should return 0 for empty mask
        assert metrics.component_count == 0
        assert metrics.largest_component_area == 0

    def test_intensity_stats(self, simple_2d_mask):
        """Test intensity statistics with intensity image."""
        intensity = np.random.rand(64, 64).astype(np.float32)
        metrics = compute_2d_metrics(simple_2d_mask, intensity_image=intensity)

        assert metrics.mean_intensity is not None
        assert metrics.max_intensity is not None

    def test_bounding_box(self, simple_2d_mask):
        """Test bounding box computation."""
        metrics = compute_2d_metrics(simple_2d_mask)

        assert metrics.bbox is not None
        assert len(metrics.bbox) == 4  # (min_y, min_x, max_y, max_x)
        assert metrics.width_px > 0
        assert metrics.height_px > 0

    def test_entropy(self, simple_2d_mask):
        """Test entropy computation."""
        metrics = compute_2d_metrics(simple_2d_mask)

        # For binary mask, entropy should be computable
        assert metrics.entropy >= 0

    def test_to_dict_serialization(self, simple_2d_mask):
        """Test that metrics can be serialized to dict."""
        metrics = compute_2d_metrics(simple_2d_mask)
        d = metrics.to_dict()

        assert isinstance(d, dict)
        assert 'area_px' in d
        assert 'component_count' in d
        assert 'centroid' in d


# =============================================================================
# TESTS: compute_3d_metrics
# =============================================================================

class TestCompute3DMetrics:
    """Tests for compute_3d_metrics function."""

    def test_basic_metrics(self, simple_3d_mask):
        """Test basic 3D metrics computation."""
        metrics = compute_3d_metrics(simple_3d_mask)

        assert isinstance(metrics, Metrics3D)
        assert metrics.voxel_count > 0
        assert metrics.total_voxels == 16 * 32 * 32
        assert metrics.voxel_ratio is not None
        assert 0 < metrics.voxel_ratio < 1
        assert metrics.centroid_voxels is not None
        assert len(metrics.centroid_voxels) == 3

    def test_empty_mask_invariants(self):
        """Test invariants when mask is empty (voxel_count == 0)."""
        empty_mask = np.zeros((16, 32, 32), dtype=np.uint8)
        metrics = compute_3d_metrics(empty_mask)

        # INVARIANT: If voxel_count == 0
        assert metrics.voxel_count == 0
        assert metrics.centroid_voxels is None
        assert metrics.component_count == 0
        assert metrics.largest_component_voxels == 0
        assert metrics.z_extent_slices == 0

    def test_empty_brain_mask_invariant(self, simple_3d_mask):
        """Test invariant when brain_mask is provided but empty."""
        empty_brain = np.zeros((16, 32, 32), dtype=np.uint8)
        metrics = compute_3d_metrics(simple_3d_mask, brain_mask=empty_brain)

        # INVARIANT: If brain_mask is empty, tumor_brain_ratio=None
        assert metrics.tumor_brain_ratio is None
        assert metrics.brain_voxels == 0

    def test_tumor_brain_ratio(self, simple_3d_mask, brain_mask_3d):
        """Test tumor/brain ratio computation."""
        metrics = compute_3d_metrics(simple_3d_mask, brain_mask=brain_mask_3d)

        assert metrics.brain_voxels is not None
        assert metrics.brain_voxels > 0
        assert metrics.tumor_brain_ratio is not None
        assert metrics.tumor_brain_ratio > 0

    def test_spacing_metrics(self, simple_3d_mask):
        """Test metrics with spacing information."""
        spacing = (1.0, 0.5, 0.5)  # z, y, x in mm
        metrics = compute_3d_metrics(simple_3d_mask, spacing=spacing)

        assert metrics.spacing_mm == spacing
        assert metrics.volume_mm3 is not None
        assert metrics.volume_mm3 > 0
        assert metrics.centroid_mm is not None
        assert metrics.dimensions_mm is not None
        assert metrics.z_extent_mm is not None

    def test_no_spacing_invariant(self, simple_3d_mask):
        """Test that mm-based metrics are None when spacing is not provided."""
        metrics = compute_3d_metrics(simple_3d_mask, spacing=None)

        # INVARIANT: If spacing is None, mm-based metrics are None
        assert metrics.volume_mm3 is None
        assert metrics.centroid_mm is None
        assert metrics.dimensions_mm is None
        assert metrics.z_extent_mm is None

    def test_connected_components(self, multi_component_3d_mask):
        """Test connected component analysis in 3D."""
        metrics = compute_3d_metrics(multi_component_3d_mask, compute_components=True)

        assert metrics.component_count == 2
        assert metrics.largest_component_voxels > 0
        assert len(metrics.component_volumes) == 2
        assert metrics.component_volumes[0] >= metrics.component_volumes[1]  # Sorted descending

    def test_z_extent(self, simple_3d_mask):
        """Test Z-extent (slice coverage) computation."""
        metrics = compute_3d_metrics(simple_3d_mask)

        assert metrics.z_extent_slices > 0
        assert metrics.z_bounds is not None
        assert len(metrics.z_bounds) == 2
        assert metrics.z_bounds[0] <= metrics.z_bounds[1]

    def test_volume_efficiency(self, simple_3d_mask):
        """Test volume efficiency computation."""
        metrics = compute_3d_metrics(simple_3d_mask)

        assert metrics.volume_efficiency > 0
        assert metrics.volume_efficiency <= 1.0

    def test_spacing_order_xyz(self, simple_3d_mask):
        """Test metrics with xyz spacing order."""
        spacing = (0.5, 0.5, 1.0)  # x, y, z in mm
        metrics = compute_3d_metrics(
            simple_3d_mask,
            spacing=spacing,
            spacing_order="xyz"
        )

        assert metrics.spacing_order == "xyz"
        assert metrics.volume_mm3 is not None
        assert metrics.z_extent_mm is not None

    def test_to_dict_serialization(self, simple_3d_mask):
        """Test that 3D metrics can be serialized to dict."""
        metrics = compute_3d_metrics(simple_3d_mask, spacing=(1.0, 1.0, 1.0))
        d = metrics.to_dict()

        assert isinstance(d, dict)
        assert 'voxel_count' in d
        assert 'volume_mm3' in d
        assert 'component_count' in d


# =============================================================================
# TESTS: Convenience Functions
# =============================================================================

class TestConvenienceFunctions:
    """Tests for convenience functions."""

    def test_compute_coverage_percent_no_brain(self, simple_2d_mask):
        """Test coverage percent without brain mask."""
        coverage = compute_coverage_percent(simple_2d_mask)

        assert coverage is not None
        assert coverage > 0
        assert coverage <= 100

    def test_compute_coverage_percent_with_brain(self, simple_2d_mask, brain_mask_2d):
        """Test coverage percent with brain mask."""
        coverage = compute_coverage_percent(simple_2d_mask, brain_mask=brain_mask_2d)

        assert coverage is not None
        assert coverage > 0

    def test_compute_coverage_percent_empty_mask(self):
        """Test coverage percent with empty mask."""
        empty_mask = np.zeros((64, 64), dtype=np.uint8)
        coverage = compute_coverage_percent(empty_mask)

        assert coverage == 0.0

    def test_compute_coverage_percent_empty_brain(self, simple_2d_mask):
        """Test coverage percent with empty brain mask returns None."""
        empty_brain = np.zeros((64, 64), dtype=np.uint8)
        coverage = compute_coverage_percent(simple_2d_mask, brain_mask=empty_brain)

        assert coverage is None

    def test_compute_tumor_ratio(self, simple_2d_mask, brain_mask_2d):
        """Test tumor ratio computation."""
        ratio = compute_tumor_ratio(simple_2d_mask, brain_mask_2d)

        assert ratio is not None
        assert ratio > 0

    def test_compute_tumor_ratio_empty_tumor(self, brain_mask_2d):
        """Test tumor ratio with empty tumor mask returns None."""
        empty_tumor = np.zeros((64, 64), dtype=np.uint8)
        ratio = compute_tumor_ratio(empty_tumor, brain_mask_2d)

        assert ratio is None

    def test_compute_tumor_ratio_empty_brain(self, simple_2d_mask):
        """Test tumor ratio with empty brain mask returns None."""
        empty_brain = np.zeros((64, 64), dtype=np.uint8)
        ratio = compute_tumor_ratio(simple_2d_mask, empty_brain)

        assert ratio is None

    def test_estimate_volume_ellipsoid(self):
        """Test volume estimation using ellipsoid formula."""
        volume = estimate_volume_from_2d(10, 20, 15, method="ellipsoid")

        assert volume > 0
        # ABC/2 * 0.52 = 10 * 20 * 15 * 0.52 = 1560
        assert abs(volume - 1560) < 0.1

    def test_estimate_volume_ellipsoid_no_depth(self):
        """Test volume estimation when depth is not provided."""
        volume = estimate_volume_from_2d(10, 20, depth_mm=None, method="ellipsoid")

        assert volume > 0
        # Depth estimated as (10 + 20) / 2 = 15
        # 10 * 20 * 15 * 0.52 = 1560
        assert abs(volume - 1560) < 0.1


# =============================================================================
# TESTS: Consistency with Other Pipeline Functions
# =============================================================================

class TestPipelineConsistency:
    """Tests ensuring metrics module produces consistent results with other pipeline functions."""

    def test_consistency_with_cam_visualization(self, simple_2d_mask):
        """Test that compute_2d_metrics produces consistent results with compute_cam_stats."""
        # This test verifies the centralized metrics produce same results
        # as the cam_visualization module expects

        metrics = compute_2d_metrics(simple_2d_mask, compute_components=True)

        # Basic consistency checks
        assert metrics.area_px == int(simple_2d_mask.sum())
        assert metrics.total_pixels == simple_2d_mask.size

        # Component count should be 1 for a single blob
        assert metrics.component_count == 1

    def test_consistency_with_check_tumor_brain_ratio(self, simple_3d_mask, brain_mask_3d):
        """Test that compute_3d_metrics produces consistent results with check_tumor_brain_ratio."""
        # This test verifies the centralized metrics match what cam_volume expects

        metrics = compute_3d_metrics(
            simple_3d_mask,
            brain_mask=brain_mask_3d,
            compute_components=True,
        )

        # Verify basic voxel counts match
        assert metrics.voxel_count == int((simple_3d_mask > 0).sum())
        assert metrics.brain_voxels == int((brain_mask_3d > 0).sum())

        # Verify ratio is computed correctly
        expected_ratio = metrics.voxel_count / metrics.brain_voxels
        assert abs(metrics.tumor_brain_ratio - expected_ratio) < 1e-6

    def test_empty_mask_invariants_match_pipeline(self):
        """Test that empty mask invariants match what the pipeline expects."""
        empty_2d = np.zeros((64, 64), dtype=np.uint8)
        empty_3d = np.zeros((16, 32, 32), dtype=np.uint8)

        metrics_2d = compute_2d_metrics(empty_2d)
        metrics_3d = compute_3d_metrics(empty_3d)

        # Both should have component_count=0 for empty masks
        assert metrics_2d.component_count == 0
        assert metrics_3d.component_count == 0

        # Both should have largest_component values of 0
        assert metrics_2d.largest_component_area == 0
        assert metrics_3d.largest_component_voxels == 0

        # Both should have None centroids
        assert metrics_2d.centroid is None
        assert metrics_3d.centroid_voxels is None


# =============================================================================
# TESTS: Edge Cases
# =============================================================================

class TestEdgeCases:
    """Tests for edge cases and boundary conditions."""

    def test_single_pixel_mask_2d(self):
        """Test with single pixel mask."""
        mask = np.zeros((64, 64), dtype=np.uint8)
        mask[32, 32] = 1
        metrics = compute_2d_metrics(mask)

        assert metrics.area_px == 1
        assert metrics.component_count == 1
        assert metrics.centroid == (32.0, 32.0)

    def test_single_voxel_mask_3d(self):
        """Test with single voxel mask."""
        mask = np.zeros((16, 32, 32), dtype=np.uint8)
        mask[8, 16, 16] = 1
        metrics = compute_3d_metrics(mask)

        assert metrics.voxel_count == 1
        assert metrics.component_count == 1
        assert metrics.centroid_voxels == (8.0, 16.0, 16.0)
        assert metrics.z_extent_slices == 1

    def test_full_mask_2d(self):
        """Test with fully filled mask."""
        mask = np.ones((64, 64), dtype=np.uint8)
        metrics = compute_2d_metrics(mask)

        assert metrics.area_px == 64 * 64
        assert metrics.area_ratio == 1.0
        assert metrics.component_count == 1

    def test_full_mask_3d(self):
        """Test with fully filled 3D mask."""
        mask = np.ones((16, 32, 32), dtype=np.uint8)
        metrics = compute_3d_metrics(mask)

        assert metrics.voxel_count == 16 * 32 * 32
        assert metrics.voxel_ratio == 1.0
        assert metrics.z_extent_slices == 16

    def test_non_binary_mask_2d(self):
        """Test that non-binary mask is properly thresholded."""
        mask = np.random.rand(64, 64).astype(np.float32)
        mask[30:40, 30:40] = 2.0  # Values > 1
        metrics = compute_2d_metrics(mask)

        # Should treat any value > 0 as foreground
        assert metrics.area_px > 0
        assert metrics.component_count >= 1

    def test_very_small_volume(self):
        """Test with very small volume dimensions."""
        mask = np.zeros((2, 3, 4), dtype=np.uint8)
        mask[1, 1, 2] = 1
        metrics = compute_3d_metrics(mask, spacing=(1.0, 1.0, 1.0))

        assert metrics.voxel_count == 1
        assert metrics.volume_mm3 == 1.0
        assert metrics.total_voxels == 24

    def test_asymmetric_spacing(self):
        """Test with asymmetric voxel spacing."""
        mask = np.zeros((10, 20, 20), dtype=np.uint8)
        mask[4:6, 8:12, 8:12] = 1  # 2x4x4 = 32 voxels

        spacing = (3.0, 1.0, 1.0)  # Thick slices
        metrics = compute_3d_metrics(mask, spacing=spacing)

        assert metrics.voxel_count == 32
        assert metrics.volume_mm3 == 32 * 3.0  # 96 mm³
        assert metrics.z_extent_slices == 2
        assert metrics.z_extent_mm == 6.0  # 2 slices * 3mm


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
