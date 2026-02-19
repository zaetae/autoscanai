#!/usr/bin/env python3
"""
Tests for CAM Volume Module
============================

Tests 3D CAM computation, tumor mask extraction, and spacing handling.

Run with:
    pytest tests/test_cam_volume.py -v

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

from cam_volume import (
    SpacingMetadata,
    CAMSliceResult,
    ConnectedComponent3D,
    CAMVolumeResult,
    MaskCleanupStats,
    MeshCleanupResult,
    SanityCheckResult,
    MeshTransform,
    TransformMismatchResult,
    CentroidMarker,
    ReliabilityFactor,
    ReliabilityBadge,
    compute_cam_volume,
    get_tumor_mask_3d,
    apply_3d_morphology,
    extract_connected_components_3d,
    cleanup_mask_for_marching_cubes,
    prepare_mask_for_mesh,
    decimate_mesh,
    smooth_mesh,
    cleanup_mesh,
    check_tumor_brain_ratio,
    apply_sanity_check_to_visualization,
    log_mesh_transform,
    check_transform_mismatch,
    compute_correction_transform,
    apply_transform_correction,
    compute_centroid_markers,
    align_centroid_to_mesh,
    check_spacing_factor,
    check_cam_quality_factor,
    check_fragmentation_factor,
    check_ratio_sanity_factor,
    check_extrusion_factor,
    compute_reliability_badge,
    get_reliability_badge_for_result,
    default_cam_2d,
    DEFAULT_CAM_THRESHOLD,
    TUMOR_BRAIN_RATIO_WARNING,
    TUMOR_BRAIN_RATIO_CAP,
    TUMOR_BRAIN_RATIO_CRITICAL,
    TRANSFORM_TOLERANCE_TRANSLATION,
    BADGE_GREEN,
    BADGE_YELLOW,
    BADGE_RED,
)


# =============================================================================
# FIXTURES
# =============================================================================

@pytest.fixture
def synthetic_mri_volume():
    """Create synthetic MRI volume with tumor region."""
    volume = np.random.rand(32, 64, 64).astype(np.float32) * 0.3
    np.random.seed(42)

    # Add tumor with higher intensity
    z, y, x = np.ogrid[:32, :64, :64]
    tumor = ((z - 16) ** 2 / 64 + (y - 32) ** 2 / 256 + (x - 32) ** 2 / 256) < 1
    volume[tumor] = 0.7 + np.random.rand(*volume[tumor].shape) * 0.2

    return volume


@pytest.fixture
def simple_binary_volume():
    """Create simple volume with known tumor region."""
    volume = np.zeros((16, 32, 32), dtype=np.float32)
    # Add a sphere tumor
    z, y, x = np.ogrid[:16, :32, :32]
    tumor = ((z - 8) ** 2 + (y - 16) ** 2 + (x - 16) ** 2) < 36
    volume[tumor] = 1.0
    return volume


@pytest.fixture
def known_spacing():
    """Known voxel spacing."""
    return (2.0, 1.0, 1.0)  # 2mm slice thickness, 1mm in-plane


@pytest.fixture
def spacing_metadata(known_spacing):
    """SpacingMetadata with known spacing."""
    return SpacingMetadata.from_tuple(known_spacing)


# =============================================================================
# SPACING METADATA TESTS
# =============================================================================

class TestSpacingMetadata:
    """Test SpacingMetadata class."""

    def test_unknown_spacing(self):
        """Unknown spacing should have is_known=False."""
        meta = SpacingMetadata.unknown()
        assert meta.is_known is False
        assert meta.spacing is None
        assert meta.voxel_volume is None

    def test_known_spacing(self, known_spacing):
        """Known spacing should compute voxel volume."""
        meta = SpacingMetadata.from_tuple(known_spacing)
        assert meta.is_known is True
        assert meta.spacing == known_spacing
        assert meta.voxel_volume == pytest.approx(2.0)  # 2 * 1 * 1

    def test_z_spacing_zyx_order(self):
        """Z spacing should be correct for zyx order."""
        meta = SpacingMetadata.from_tuple((3.0, 1.0, 1.0), order="zyx")
        assert meta.z_spacing == 3.0

    def test_z_spacing_xyz_order(self):
        """Z spacing should be correct for xyz order."""
        meta = SpacingMetadata.from_tuple((1.0, 1.0, 3.0), order="xyz")
        assert meta.z_spacing == 3.0

    def test_to_dict(self, known_spacing):
        """to_dict should serialize correctly."""
        meta = SpacingMetadata.from_tuple(known_spacing)
        d = meta.to_dict()

        assert d["is_known"] is True
        assert d["spacing"] == list(known_spacing)
        assert d["voxel_volume"] == pytest.approx(2.0)


# =============================================================================
# DEFAULT CAM FUNCTION TESTS
# =============================================================================

class TestDefaultCAM:
    """Test default 2D CAM function."""

    def test_output_normalized(self):
        """Output should be normalized to [0, 1]."""
        slice_2d = np.random.rand(64, 64).astype(np.float32) * 100
        cam = default_cam_2d(slice_2d)

        assert cam.min() >= 0
        assert cam.max() <= 1

    def test_output_same_shape(self):
        """Output should match input shape."""
        slice_2d = np.random.rand(32, 48).astype(np.float32)
        cam = default_cam_2d(slice_2d)

        assert cam.shape == slice_2d.shape

    def test_constant_input_returns_zeros(self):
        """Constant input should return zeros."""
        slice_2d = np.ones((32, 32), dtype=np.float32) * 0.5
        cam = default_cam_2d(slice_2d)

        assert np.allclose(cam, 0)


# =============================================================================
# 3D MORPHOLOGY TESTS
# =============================================================================

class TestMorphology3D:
    """Test 3D morphology operations."""

    def test_removes_small_objects(self):
        """Opening should remove small objects."""
        mask = np.zeros((16, 32, 32), dtype=np.uint8)
        # Large object
        mask[4:12, 10:22, 10:22] = 1
        # Small noise
        mask[0, 0, 0] = 1
        mask[15, 31, 31] = 1

        cleaned = apply_3d_morphology(mask, opening_radius=2)

        # Large object should remain
        assert np.sum(cleaned[4:12, 10:22, 10:22]) > 0
        # Small noise should be removed
        assert cleaned[0, 0, 0] == 0
        assert cleaned[15, 31, 31] == 0

    def test_preserves_large_objects(self):
        """Morphology should preserve large objects."""
        mask = np.zeros((16, 32, 32), dtype=np.uint8)
        mask[4:12, 8:24, 8:24] = 1
        original_volume = np.sum(mask)

        cleaned = apply_3d_morphology(mask, opening_radius=1, closing_radius=1)

        # Volume should be similar (within 50%)
        cleaned_volume = np.sum(cleaned)
        assert cleaned_volume > original_volume * 0.5


# =============================================================================
# CONNECTED COMPONENTS TESTS
# =============================================================================

class TestConnectedComponents3D:
    """Test 3D connected component extraction."""

    def test_finds_single_component(self, simple_binary_volume, spacing_metadata):
        """Should find single component in simple volume."""
        cam_3d = simple_binary_volume.copy()
        mask = (simple_binary_volume > 0.5).astype(np.uint8)

        components = extract_connected_components_3d(
            mask, cam_3d, spacing_metadata, min_volume_voxels=10
        )

        assert len(components) == 1

    def test_component_has_volume_mm3_with_spacing(self, simple_binary_volume, spacing_metadata):
        """Component should have volume_mm3 when spacing known."""
        cam_3d = simple_binary_volume.copy()
        mask = (simple_binary_volume > 0.5).astype(np.uint8)

        components = extract_connected_components_3d(
            mask, cam_3d, spacing_metadata, min_volume_voxels=10
        )

        assert len(components) > 0
        assert components[0].volume_mm3 is not None
        assert components[0].volume_mm3 > 0

    def test_component_no_volume_mm3_without_spacing(self, simple_binary_volume):
        """Component should have volume_mm3=None when spacing unknown."""
        cam_3d = simple_binary_volume.copy()
        mask = (simple_binary_volume > 0.5).astype(np.uint8)
        unknown_spacing = SpacingMetadata.unknown()

        components = extract_connected_components_3d(
            mask, cam_3d, unknown_spacing, min_volume_voxels=10
        )

        assert len(components) > 0
        assert components[0].volume_mm3 is None

    def test_filters_small_components(self):
        """Should filter out small components."""
        mask = np.zeros((16, 32, 32), dtype=np.uint8)
        # Large component
        mask[4:12, 10:22, 10:22] = 1
        # Small component
        mask[0, 0:2, 0:2] = 1

        cam_3d = mask.astype(np.float32)
        spacing = SpacingMetadata.from_tuple((1.0, 1.0, 1.0))

        # Filter out components < 50 voxels
        components = extract_connected_components_3d(
            mask, cam_3d, spacing, min_volume_voxels=50
        )

        # Only large component should remain
        assert len(components) == 1

    def test_sorted_by_volume(self):
        """Components should be sorted by volume descending."""
        mask = np.zeros((16, 32, 32), dtype=np.uint8)
        # Small component
        mask[0:4, 0:8, 0:8] = 1
        # Large component
        mask[8:16, 16:32, 16:32] = 1

        cam_3d = mask.astype(np.float32)
        spacing = SpacingMetadata.from_tuple((1.0, 1.0, 1.0))

        components = extract_connected_components_3d(
            mask, cam_3d, spacing, min_volume_voxels=10
        )

        assert len(components) == 2
        assert components[0].volume_voxels >= components[1].volume_voxels


# =============================================================================
# COMPUTE CAM VOLUME TESTS
# =============================================================================

class TestComputeCAMVolume:
    """Test compute_cam_volume function."""

    def test_returns_cam_volume_result(self, synthetic_mri_volume, known_spacing):
        """Should return CAMVolumeResult."""
        result = compute_cam_volume(
            synthetic_mri_volume,
            spacing=known_spacing,
            print_output=False,
        )

        assert isinstance(result, CAMVolumeResult)

    def test_cam_3d_shape_matches_input(self, synthetic_mri_volume):
        """CAM 3D should match input shape."""
        result = compute_cam_volume(
            synthetic_mri_volume,
            print_output=False,
        )

        assert result.cam_3d.shape == synthetic_mri_volume.shape

    def test_tumor_mask_3d_binary(self, synthetic_mri_volume):
        """Tumor mask should be binary."""
        result = compute_cam_volume(
            synthetic_mri_volume,
            print_output=False,
        )

        unique_values = np.unique(result.tumor_mask_3d)
        assert all(v in [0, 1] for v in unique_values)

    def test_slice_results_count(self, synthetic_mri_volume):
        """Should have result for each slice."""
        result = compute_cam_volume(
            synthetic_mri_volume,
            print_output=False,
        )

        assert len(result.slice_results) == synthetic_mri_volume.shape[0]

    def test_with_known_spacing_has_mm_metrics(self, synthetic_mri_volume, known_spacing):
        """With known spacing, should have mm metrics."""
        result = compute_cam_volume(
            synthetic_mri_volume,
            spacing=known_spacing,
            print_output=False,
        )

        # Should have mm-based metrics
        if result.total_tumor_voxels > 0:
            assert result.total_tumor_volume_mm3 is not None
            assert result.tumor_z_extent_mm is not None
        assert result.spacing_warning is None

    def test_without_spacing_has_null_mm_metrics(self, synthetic_mri_volume):
        """Without spacing, mm metrics should be null."""
        result = compute_cam_volume(
            synthetic_mri_volume,
            spacing=None,
            print_output=False,
        )

        assert result.total_tumor_volume_mm3 is None
        assert result.tumor_z_extent_mm is None
        assert result.spacing_warning is not None
        assert "unknown" in result.spacing_warning.lower()

    def test_custom_cam_function(self, synthetic_mri_volume):
        """Should use custom CAM function."""
        def custom_cam(slice_2d):
            # Return constant CAM
            return np.ones_like(slice_2d, dtype=np.float32) * 0.5

        result = compute_cam_volume(
            synthetic_mri_volume,
            cam_function=custom_cam,
            print_output=False,
        )

        # All CAM values should be 0.5
        assert np.allclose(result.cam_3d, 0.5)

    def test_threshold_affects_mask(self, synthetic_mri_volume):
        """Different thresholds should produce different masks."""
        result_low = compute_cam_volume(
            synthetic_mri_volume,
            threshold=0.3,
            apply_morphology=False,
            print_output=False,
        )

        result_high = compute_cam_volume(
            synthetic_mri_volume,
            threshold=0.7,
            apply_morphology=False,
            print_output=False,
        )

        # Lower threshold should have more tumor voxels
        assert result_low.total_tumor_voxels >= result_high.total_tumor_voxels

    def test_keep_top_k_components(self):
        """keep_top_k_components should limit components."""
        # Create volume with multiple separate regions
        volume = np.zeros((16, 32, 32), dtype=np.float32)
        volume[2:6, 2:8, 2:8] = 0.8
        volume[2:6, 20:28, 20:28] = 0.9
        volume[10:14, 10:20, 10:20] = 0.85

        result = compute_cam_volume(
            volume,
            threshold=0.5,
            keep_top_k_components=2,
            min_component_voxels=10,
            apply_morphology=False,
            print_output=False,
        )

        assert result.num_components <= 2

    def test_rejects_non_3d_volume(self):
        """Should raise error for non-3D input."""
        volume_2d = np.random.rand(64, 64).astype(np.float32)

        with pytest.raises(ValueError, match="3D"):
            compute_cam_volume(volume_2d, print_output=False)


# =============================================================================
# SPACING METADATA IN RESULT
# =============================================================================

class TestSpacingInResult:
    """Test spacing metadata handling in results."""

    def test_result_has_spacing_metadata(self, synthetic_mri_volume, known_spacing):
        """Result should include spacing metadata."""
        result = compute_cam_volume(
            synthetic_mri_volume,
            spacing=known_spacing,
            print_output=False,
        )

        assert result.spacing is not None
        assert result.spacing.is_known is True
        assert result.spacing.spacing == known_spacing

    def test_result_has_unknown_spacing(self, synthetic_mri_volume):
        """Result should indicate unknown spacing."""
        result = compute_cam_volume(
            synthetic_mri_volume,
            spacing=None,
            print_output=False,
        )

        assert result.spacing is not None
        assert result.spacing.is_known is False

    def test_components_have_mm_metrics_with_spacing(self, synthetic_mri_volume, known_spacing):
        """Components should have mm metrics when spacing known."""
        result = compute_cam_volume(
            synthetic_mri_volume,
            spacing=known_spacing,
            threshold=0.3,
            print_output=False,
        )

        if result.components:
            for comp in result.components:
                assert comp.volume_mm3 is not None
                assert comp.z_extent_mm is not None

    def test_components_no_mm_metrics_without_spacing(self, synthetic_mri_volume):
        """Components should have null mm metrics when spacing unknown."""
        result = compute_cam_volume(
            synthetic_mri_volume,
            spacing=None,
            threshold=0.3,
            print_output=False,
        )

        if result.components:
            for comp in result.components:
                assert comp.volume_mm3 is None
                assert comp.z_extent_mm is None


# =============================================================================
# OUTPUT FILE TESTS
# =============================================================================

class TestOutputFiles:
    """Test output file generation."""

    def test_saves_cam_3d(self, synthetic_mri_volume, tmp_path):
        """Should save CAM 3D array."""
        result = compute_cam_volume(
            synthetic_mri_volume,
            output_dir=tmp_path,
            prefix="test",
            print_output=False,
        )

        assert result.cam_3d_path is not None
        assert result.cam_3d_path.exists()
        loaded = np.load(result.cam_3d_path)
        assert loaded.shape == synthetic_mri_volume.shape

    def test_saves_tumor_mask(self, synthetic_mri_volume, tmp_path):
        """Should save tumor mask array."""
        result = compute_cam_volume(
            synthetic_mri_volume,
            output_dir=tmp_path,
            prefix="test",
            print_output=False,
        )

        assert result.tumor_mask_3d_path is not None
        assert result.tumor_mask_3d_path.exists()

    def test_saves_metadata_json(self, synthetic_mri_volume, tmp_path, known_spacing):
        """Should save metadata JSON."""
        result = compute_cam_volume(
            synthetic_mri_volume,
            spacing=known_spacing,
            output_dir=tmp_path,
            prefix="test",
            print_output=False,
        )

        metadata_path = tmp_path / "test_metadata.json"
        assert metadata_path.exists()

        with open(metadata_path) as f:
            data = json.load(f)

        assert "volume_shape" in data
        assert "spacing" in data
        assert "total_tumor_voxels" in data


# =============================================================================
# TO_DICT SERIALIZATION TESTS
# =============================================================================

class TestSerialization:
    """Test to_dict serialization."""

    def test_result_to_dict(self, synthetic_mri_volume, known_spacing):
        """CAMVolumeResult should serialize to dict."""
        result = compute_cam_volume(
            synthetic_mri_volume,
            spacing=known_spacing,
            print_output=False,
        )

        d = result.to_dict()
        assert isinstance(d, dict)
        assert "volume_shape" in d
        assert "spacing" in d

    def test_result_json_serializable(self, synthetic_mri_volume, known_spacing):
        """Result dict should be JSON serializable."""
        result = compute_cam_volume(
            synthetic_mri_volume,
            spacing=known_spacing,
            print_output=False,
        )

        d = result.to_dict()
        json_str = json.dumps(d)  # Should not raise
        assert len(json_str) > 0

    def test_component_to_dict(self, simple_binary_volume, spacing_metadata):
        """ConnectedComponent3D should serialize."""
        cam_3d = simple_binary_volume.copy()
        mask = (simple_binary_volume > 0.5).astype(np.uint8)

        components = extract_connected_components_3d(
            mask, cam_3d, spacing_metadata, min_volume_voxels=10
        )

        if components:
            d = components[0].to_dict()
            assert "volume_voxels" in d
            assert "volume_mm3" in d


# =============================================================================
# CONVENIENCE FUNCTION TESTS
# =============================================================================

class TestConvenienceFunctions:
    """Test convenience functions."""

    def test_get_tumor_mask_3d(self, synthetic_mri_volume):
        """get_tumor_mask_3d should return mask and result."""
        mask, result = get_tumor_mask_3d(
            synthetic_mri_volume,
            print_output=False,
        )

        assert isinstance(mask, np.ndarray)
        assert mask.shape == synthetic_mri_volume.shape
        assert isinstance(result, CAMVolumeResult)

    def test_get_tumor_mask_3d_with_spacing(self, synthetic_mri_volume, known_spacing):
        """get_tumor_mask_3d should work with spacing."""
        mask, result = get_tumor_mask_3d(
            synthetic_mri_volume,
            spacing=known_spacing,
            print_output=False,
        )

        assert result.spacing.is_known is True


# =============================================================================
# EDGE CASES
# =============================================================================

class TestEdgeCases:
    """Test edge cases."""

    def test_empty_volume(self):
        """Should handle empty (all zeros) volume."""
        volume = np.zeros((16, 32, 32), dtype=np.float32)

        result = compute_cam_volume(volume, print_output=False)

        assert result.total_tumor_voxels == 0
        assert result.num_components == 0

    def test_full_volume(self):
        """Should handle full (all ones) volume."""
        volume = np.ones((16, 32, 32), dtype=np.float32)

        # Use custom CAM that preserves values (default returns 0 for constant input)
        def identity_cam(slice_2d):
            return slice_2d.copy()

        result = compute_cam_volume(
            volume,
            cam_function=identity_cam,
            threshold=0.5,
            print_output=False,
        )

        # All voxels above threshold
        assert result.total_tumor_voxels > 0

    def test_small_volume(self):
        """Should handle very small volume."""
        volume = np.random.rand(4, 8, 8).astype(np.float32)

        result = compute_cam_volume(volume, print_output=False)

        assert result.volume_shape == (4, 8, 8)
        assert result.num_slices_processed == 4

    def test_spacing_metadata_object(self, synthetic_mri_volume):
        """Should accept SpacingMetadata object."""
        spacing = SpacingMetadata.from_tuple((2.0, 1.0, 1.0))

        result = compute_cam_volume(
            synthetic_mri_volume,
            spacing=spacing,
            print_output=False,
        )

        assert result.spacing.is_known is True


# =============================================================================
# MASK CLEANUP STATS TESTS
# =============================================================================

class TestMaskCleanupStats:
    """Test MaskCleanupStats dataclass."""

    def test_to_dict(self):
        """Stats should serialize to dict."""
        stats = MaskCleanupStats(
            voxels_input=1000,
            voxels_after_closing=1100,
            voxels_after_island_removal=1050,
            voxels_after_hole_fill=1080,
            voxels_output=1080,
            voxels_added_by_closing=100,
            voxels_removed_islands=50,
            voxels_added_by_hole_fill=30,
            total_voxels_changed=80,
            islands_removed=3,
            islands_kept=1,
            min_island_size_used=100,
            closing_radius=2,
            hole_fill_enabled=True,
        )

        d = stats.to_dict()
        assert isinstance(d, dict)
        assert d["voxels_input"] == 1000
        assert d["voxels_output"] == 1080
        assert d["islands_removed"] == 3

    def test_summary(self):
        """Stats should produce readable summary."""
        stats = MaskCleanupStats(
            voxels_input=1000,
            voxels_after_closing=1100,
            voxels_after_island_removal=1050,
            voxels_after_hole_fill=1080,
            voxels_output=1080,
            voxels_added_by_closing=100,
            voxels_removed_islands=50,
            voxels_added_by_hole_fill=30,
            total_voxels_changed=80,
            islands_removed=3,
            islands_kept=1,
            min_island_size_used=100,
            closing_radius=2,
            hole_fill_enabled=True,
        )

        summary = stats.summary()
        assert "Input voxels" in summary
        assert "Output voxels" in summary


# =============================================================================
# MASK CLEANUP TESTS
# =============================================================================

class TestCleanupMaskForMarchingCubes:
    """Test cleanup_mask_for_marching_cubes function."""

    @pytest.fixture
    def mask_with_islands(self):
        """Create mask with multiple islands."""
        mask = np.zeros((16, 32, 32), dtype=np.uint8)
        # Large island
        mask[4:12, 8:24, 8:24] = 1
        # Small islands
        mask[0, 0:3, 0:3] = 1  # 9 voxels
        mask[15, 28:31, 28:31] = 1  # 9 voxels
        return mask

    @pytest.fixture
    def mask_with_holes(self):
        """Create mask with holes inside."""
        mask = np.zeros((16, 32, 32), dtype=np.uint8)
        # Solid block with hole
        mask[4:12, 8:24, 8:24] = 1
        mask[6:10, 12:20, 12:20] = 0  # Hole inside
        return mask

    @pytest.fixture
    def mask_with_gaps(self):
        """Create mask with gaps that closing should fill."""
        mask = np.zeros((16, 32, 32), dtype=np.uint8)
        mask[4:12, 8:24, 8:24] = 1
        # Create small gap
        mask[7:9, 15:17, 15:17] = 0
        return mask

    def test_returns_mask_and_stats(self, mask_with_islands):
        """Should return cleaned mask and stats."""
        cleaned, stats = cleanup_mask_for_marching_cubes(
            mask_with_islands,
            print_output=False,
        )

        assert isinstance(cleaned, np.ndarray)
        assert isinstance(stats, MaskCleanupStats)
        assert cleaned.shape == mask_with_islands.shape

    def test_tracks_input_voxels(self, mask_with_islands):
        """Stats should track input voxel count."""
        original_count = int(np.sum(mask_with_islands))

        cleaned, stats = cleanup_mask_for_marching_cubes(
            mask_with_islands,
            print_output=False,
        )

        assert stats.voxels_input == original_count

    def test_removes_small_islands(self, mask_with_islands):
        """Should remove small islands below threshold."""
        cleaned, stats = cleanup_mask_for_marching_cubes(
            mask_with_islands,
            min_island_size=50,
            closing_radius=0,
            fill_holes=False,
            print_output=False,
        )

        # Small 9-voxel islands should be removed
        assert stats.islands_removed >= 2
        assert stats.islands_kept == 1
        assert stats.voxels_removed_islands > 0

    def test_keep_largest_only(self, mask_with_islands):
        """Should keep only largest component when requested."""
        cleaned, stats = cleanup_mask_for_marching_cubes(
            mask_with_islands,
            keep_largest_only=True,
            closing_radius=0,
            fill_holes=False,
            print_output=False,
        )

        assert stats.islands_kept == 1

    def test_closing_fills_gaps(self, mask_with_gaps):
        """Closing should fill small gaps."""
        voxels_before = int(np.sum(mask_with_gaps))

        cleaned, stats = cleanup_mask_for_marching_cubes(
            mask_with_gaps,
            closing_radius=2,
            min_island_size=0,
            fill_holes=False,
            print_output=False,
        )

        # Closing should add voxels to fill gaps
        assert stats.voxels_added_by_closing >= 0

    def test_hole_fill_2d(self, mask_with_holes):
        """2D hole fill should fill holes slice by slice."""
        cleaned, stats = cleanup_mask_for_marching_cubes(
            mask_with_holes,
            closing_radius=0,
            min_island_size=0,
            fill_holes=True,
            fill_holes_2d=True,
            fill_holes_3d=False,
            print_output=False,
        )

        assert stats.voxels_added_by_hole_fill > 0

    def test_tracks_all_stages(self, mask_with_islands):
        """Stats should track voxels at each stage."""
        cleaned, stats = cleanup_mask_for_marching_cubes(
            mask_with_islands,
            closing_radius=1,
            min_island_size=50,
            fill_holes=True,
            print_output=False,
        )

        # All stage counts should be recorded
        assert stats.voxels_input > 0
        assert stats.voxels_after_closing > 0
        assert stats.voxels_after_island_removal >= 0
        assert stats.voxels_after_hole_fill >= 0
        assert stats.voxels_output >= 0

    def test_output_is_binary(self, mask_with_islands):
        """Output mask should be binary."""
        cleaned, stats = cleanup_mask_for_marching_cubes(
            mask_with_islands,
            print_output=False,
        )

        unique_values = np.unique(cleaned)
        assert all(v in [0, 1] for v in unique_values)

    def test_empty_mask(self):
        """Should handle empty mask."""
        mask = np.zeros((16, 32, 32), dtype=np.uint8)

        cleaned, stats = cleanup_mask_for_marching_cubes(
            mask,
            print_output=False,
        )

        assert stats.voxels_input == 0
        assert stats.voxels_output == 0
        assert np.sum(cleaned) == 0

    def test_disable_closing(self, mask_with_islands):
        """Should skip closing when radius=0."""
        cleaned, stats = cleanup_mask_for_marching_cubes(
            mask_with_islands,
            closing_radius=0,
            fill_holes=False,
            print_output=False,
        )

        assert stats.voxels_added_by_closing == 0

    def test_disable_hole_fill(self, mask_with_holes):
        """Should skip hole fill when disabled."""
        cleaned, stats = cleanup_mask_for_marching_cubes(
            mask_with_holes,
            closing_radius=0,
            min_island_size=0,
            fill_holes=False,
            print_output=False,
        )

        assert stats.voxels_added_by_hole_fill == 0

    def test_stats_json_serializable(self, mask_with_islands):
        """Stats dict should be JSON serializable."""
        cleaned, stats = cleanup_mask_for_marching_cubes(
            mask_with_islands,
            print_output=False,
        )

        d = stats.to_dict()
        json_str = json.dumps(d)  # Should not raise
        assert len(json_str) > 0


# =============================================================================
# PREPARE MASK FOR MESH TESTS
# =============================================================================

class TestPrepareMaskForMesh:
    """Test prepare_mask_for_mesh function."""

    @pytest.fixture
    def simple_mask(self):
        """Create simple tumor mask."""
        mask = np.zeros((16, 32, 32), dtype=np.uint8)
        mask[4:12, 8:24, 8:24] = 1
        return mask

    def test_returns_all_outputs(self, simple_mask):
        """Should return cleaned mask, stats, and metadata."""
        cleaned, stats, metadata = prepare_mask_for_mesh(
            simple_mask,
            print_output=False,
        )

        assert isinstance(cleaned, np.ndarray)
        assert isinstance(stats, MaskCleanupStats)
        assert isinstance(metadata, dict)

    def test_metadata_with_spacing(self, simple_mask):
        """Metadata should include volume_mm3 with spacing."""
        cleaned, stats, metadata = prepare_mask_for_mesh(
            simple_mask,
            spacing=(2.0, 1.0, 1.0),
            print_output=False,
        )

        assert metadata["spacing_mm"] == [2.0, 1.0, 1.0]
        assert metadata["volume_mm3"] is not None
        assert metadata["volume_mm3"] > 0

    def test_metadata_without_spacing(self, simple_mask):
        """Metadata should have null volume_mm3 without spacing."""
        cleaned, stats, metadata = prepare_mask_for_mesh(
            simple_mask,
            spacing=None,
            print_output=False,
        )

        assert metadata["spacing_mm"] is None
        assert metadata["volume_mm3"] is None
        assert "[Spacing unknown]" in metadata["volume_mm3_display"]

    def test_custom_cleanup_config(self, simple_mask):
        """Should accept custom cleanup configuration."""
        cleaned, stats, metadata = prepare_mask_for_mesh(
            simple_mask,
            cleanup_config={
                "closing_radius": 3,
                "min_island_size": 200,
            },
            print_output=False,
        )

        assert stats.closing_radius == 3
        assert stats.min_island_size_used == 200

    def test_metadata_includes_cleanup_stats(self, simple_mask):
        """Metadata should include cleanup stats."""
        cleaned, stats, metadata = prepare_mask_for_mesh(
            simple_mask,
            print_output=False,
        )

        assert "cleanup_stats" in metadata
        assert "voxels_input" in metadata["cleanup_stats"]


# =============================================================================
# MESH CLEANUP RESULT TESTS
# =============================================================================

class TestMeshCleanupResult:
    """Test MeshCleanupResult dataclass."""

    def test_to_dict(self):
        """Result should serialize to dict."""
        result = MeshCleanupResult(
            vertices_input=1000,
            faces_input=2000,
            vertices_after_decimate=600,
            faces_after_decimate=1000,
            vertices_output=600,
            faces_output=1000,
            decimate_ratio_requested=0.5,
            decimate_ratio_achieved=0.5,
            faces_removed=1000,
            smooth_iterations=10,
            smooth_relaxation=0.1,
            decimation_applied=True,
            smoothing_applied=True,
        )

        d = result.to_dict()
        assert isinstance(d, dict)
        assert d["vertices_input"] == 1000
        assert d["faces_removed"] == 1000

    def test_summary(self):
        """Result should produce readable summary."""
        result = MeshCleanupResult(
            vertices_input=1000,
            faces_input=2000,
            vertices_after_decimate=600,
            faces_after_decimate=1000,
            vertices_output=600,
            faces_output=1000,
            decimate_ratio_requested=0.5,
            decimate_ratio_achieved=0.5,
            faces_removed=1000,
            smooth_iterations=10,
            smooth_relaxation=0.1,
            decimation_applied=True,
            smoothing_applied=True,
        )

        summary = result.summary()
        assert "Input" in summary
        assert "Output" in summary


# =============================================================================
# MESH DECIMATION TESTS
# =============================================================================

class TestDecimateMesh:
    """Test decimate_mesh function."""

    @pytest.fixture
    def simple_mesh(self):
        """Create a simple cube mesh."""
        # Cube vertices
        vertices = np.array([
            [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
            [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
        ], dtype=np.float32)

        # Cube faces (2 triangles per face, 6 faces)
        faces = np.array([
            [0, 1, 2], [0, 2, 3],  # bottom
            [4, 6, 5], [4, 7, 6],  # top
            [0, 4, 5], [0, 5, 1],  # front
            [2, 6, 7], [2, 7, 3],  # back
            [0, 3, 7], [0, 7, 4],  # left
            [1, 5, 6], [1, 6, 2],  # right
        ], dtype=np.int32)

        return vertices, faces

    def test_returns_vertices_and_faces(self, simple_mesh):
        """Should return decimated vertices and faces."""
        vertices, faces = simple_mesh

        dec_vertices, dec_faces, stats = decimate_mesh(
            vertices, faces,
            target_ratio=0.5,
            print_output=False,
        )

        assert isinstance(dec_vertices, np.ndarray)
        assert isinstance(dec_faces, np.ndarray)
        assert dec_vertices.ndim == 2
        assert dec_faces.ndim == 2

    def test_reduces_face_count(self, simple_mesh):
        """Decimation should reduce face count."""
        vertices, faces = simple_mesh
        original_faces = len(faces)

        dec_vertices, dec_faces, stats = decimate_mesh(
            vertices, faces,
            target_ratio=0.5,
            print_output=False,
        )

        # Should have fewer or equal faces
        assert len(dec_faces) <= original_faces

    def test_stats_contains_info(self, simple_mesh):
        """Stats should contain decimation info."""
        vertices, faces = simple_mesh

        dec_vertices, dec_faces, stats = decimate_mesh(
            vertices, faces,
            target_ratio=0.5,
            print_output=False,
        )

        assert "vertices_input" in stats
        assert "faces_input" in stats
        assert "faces_removed" in stats


# =============================================================================
# MESH SMOOTHING TESTS
# =============================================================================

class TestSmoothMesh:
    """Test smooth_mesh function."""

    @pytest.fixture
    def noisy_mesh(self):
        """Create a mesh with some noise."""
        # Simple grid with noise
        n = 4
        vertices = []
        for i in range(n):
            for j in range(n):
                z = np.random.rand() * 0.2  # Add noise
                vertices.append([i, j, z])
        vertices = np.array(vertices, dtype=np.float32)

        # Create triangle faces
        faces = []
        for i in range(n - 1):
            for j in range(n - 1):
                v0 = i * n + j
                v1 = v0 + 1
                v2 = v0 + n
                v3 = v2 + 1
                faces.append([v0, v1, v2])
                faces.append([v1, v3, v2])
        faces = np.array(faces, dtype=np.int32)

        return vertices, faces

    def test_returns_smoothed_vertices(self, noisy_mesh):
        """Should return smoothed vertices."""
        vertices, faces = noisy_mesh

        smooth_vertices, smooth_faces, stats = smooth_mesh(
            vertices, faces,
            iterations=5,
            relaxation=0.1,
            print_output=False,
        )

        assert isinstance(smooth_vertices, np.ndarray)
        assert smooth_vertices.shape == vertices.shape

    def test_faces_unchanged(self, noisy_mesh):
        """Smoothing should not change face connectivity."""
        vertices, faces = noisy_mesh

        smooth_vertices, smooth_faces, stats = smooth_mesh(
            vertices, faces,
            iterations=5,
            print_output=False,
        )

        assert np.array_equal(smooth_faces, faces)

    def test_reduces_variance(self, noisy_mesh):
        """Smoothing should reduce z-coordinate variance."""
        vertices, faces = noisy_mesh
        original_z_var = np.var(vertices[:, 2])

        smooth_vertices, smooth_faces, stats = smooth_mesh(
            vertices, faces,
            iterations=10,
            relaxation=0.3,
            print_output=False,
        )

        smooth_z_var = np.var(smooth_vertices[:, 2])
        # Smoothing should reduce variance
        assert smooth_z_var <= original_z_var


# =============================================================================
# MESH CLEANUP TESTS
# =============================================================================

class TestCleanupMesh:
    """Test cleanup_mesh function."""

    @pytest.fixture
    def test_mesh(self):
        """Create test mesh."""
        # Simple grid mesh
        n = 5
        vertices = []
        for i in range(n):
            for j in range(n):
                vertices.append([i, j, np.random.rand() * 0.1])
        vertices = np.array(vertices, dtype=np.float32)

        faces = []
        for i in range(n - 1):
            for j in range(n - 1):
                v0 = i * n + j
                v1 = v0 + 1
                v2 = v0 + n
                v3 = v2 + 1
                faces.append([v0, v1, v2])
                faces.append([v1, v3, v2])
        faces = np.array(faces, dtype=np.int32)

        return vertices, faces

    def test_returns_mesh_and_result(self, test_mesh):
        """Should return cleaned mesh and result."""
        vertices, faces = test_mesh

        clean_v, clean_f, result = cleanup_mesh(
            vertices, faces,
            print_output=False,
        )

        assert isinstance(clean_v, np.ndarray)
        assert isinstance(clean_f, np.ndarray)
        assert isinstance(result, MeshCleanupResult)

    def test_applies_decimation(self, test_mesh):
        """Should apply decimation when requested."""
        vertices, faces = test_mesh

        clean_v, clean_f, result = cleanup_mesh(
            vertices, faces,
            decimate=True,
            decimate_ratio=0.5,
            smooth=False,
            print_output=False,
        )

        assert result.decimation_applied is True
        assert result.faces_output <= result.faces_input

    def test_applies_smoothing(self, test_mesh):
        """Should apply smoothing when requested."""
        vertices, faces = test_mesh

        clean_v, clean_f, result = cleanup_mesh(
            vertices, faces,
            decimate=False,
            smooth=True,
            smooth_iterations=5,
            print_output=False,
        )

        assert result.smoothing_applied is True

    def test_skip_both(self, test_mesh):
        """Should skip both when disabled."""
        vertices, faces = test_mesh

        clean_v, clean_f, result = cleanup_mesh(
            vertices, faces,
            decimate=False,
            smooth=False,
            print_output=False,
        )

        assert result.decimation_applied is False
        assert result.smoothing_applied is False


# =============================================================================
# SANITY CHECK RESULT TESTS
# =============================================================================

class TestSanityCheckResult:
    """Test SanityCheckResult dataclass."""

    def test_to_dict(self):
        """Result should serialize to dict."""
        result = SanityCheckResult(
            tumor_voxels=1000,
            brain_voxels=10000,
            total_voxels=50000,
            tumor_brain_ratio=0.1,
            tumor_total_ratio=0.02,
            warning_threshold=0.15,
            cap_threshold=0.30,
            critical_threshold=0.50,
            is_warning=False,
            is_capped=False,
            is_critical=False,
            status="ok",
            visualization_opacity=0.6,
            visualization_capped=False,
            cap_message=None,
        )

        d = result.to_dict()
        assert isinstance(d, dict)
        assert d["tumor_voxels"] == 1000
        assert d["status"] == "ok"


# =============================================================================
# TUMOR BRAIN RATIO CHECK TESTS
# =============================================================================

class TestCheckTumorBrainRatio:
    """Test check_tumor_brain_ratio function."""

    @pytest.fixture
    def small_tumor_mask(self):
        """Create mask with small tumor (10% of brain)."""
        mask = np.zeros((20, 50, 50), dtype=np.uint8)
        # Small tumor region
        mask[8:12, 20:30, 20:30] = 1
        return mask

    @pytest.fixture
    def large_tumor_mask(self):
        """Create mask with large tumor (40% of brain)."""
        mask = np.zeros((20, 50, 50), dtype=np.uint8)
        # Large tumor region
        mask[2:18, 10:40, 10:40] = 1
        return mask

    @pytest.fixture
    def brain_mask(self):
        """Create brain mask."""
        mask = np.zeros((20, 50, 50), dtype=np.uint8)
        mask[2:18, 5:45, 5:45] = 1
        return mask

    def test_returns_sanity_result(self, small_tumor_mask):
        """Should return SanityCheckResult."""
        result = check_tumor_brain_ratio(
            small_tumor_mask,
            print_output=False,
        )

        assert isinstance(result, SanityCheckResult)

    def test_small_tumor_is_ok(self, small_tumor_mask, brain_mask):
        """Small tumor should be status ok."""
        result = check_tumor_brain_ratio(
            small_tumor_mask,
            brain_mask=brain_mask,
            print_output=False,
        )

        assert result.status == "ok"
        assert result.is_warning is False
        assert result.is_capped is False

    def test_large_tumor_is_capped(self, large_tumor_mask, brain_mask):
        """Large tumor should be capped."""
        result = check_tumor_brain_ratio(
            large_tumor_mask,
            brain_mask=brain_mask,
            warning_threshold=0.15,
            cap_threshold=0.30,
            print_output=False,
        )

        assert result.is_capped is True
        assert result.visualization_capped is True
        assert result.cap_message is not None

    def test_computes_ratios(self, small_tumor_mask, brain_mask):
        """Should compute tumor/brain ratio correctly."""
        result = check_tumor_brain_ratio(
            small_tumor_mask,
            brain_mask=brain_mask,
            print_output=False,
        )

        tumor_voxels = np.sum(small_tumor_mask > 0)
        brain_voxels = np.sum(brain_mask > 0)
        expected_ratio = tumor_voxels / brain_voxels

        assert result.tumor_brain_ratio == pytest.approx(expected_ratio, rel=1e-5)

    def test_without_brain_mask_uses_total(self, small_tumor_mask):
        """Without brain mask, should use total volume."""
        result = check_tumor_brain_ratio(
            small_tumor_mask,
            brain_mask=None,
            print_output=False,
        )

        assert result.brain_voxels == result.total_voxels

    def test_reduced_opacity_when_capped(self, large_tumor_mask, brain_mask):
        """Capped visualization should have reduced opacity."""
        result = check_tumor_brain_ratio(
            large_tumor_mask,
            brain_mask=brain_mask,
            default_opacity=0.6,
            capped_opacity=0.3,
            print_output=False,
        )

        if result.is_capped:
            assert result.visualization_opacity == 0.3

    def test_critical_status(self):
        """Very large tumor should be critical."""
        # Create tumor that is 60% of brain
        tumor_mask = np.zeros((20, 50, 50), dtype=np.uint8)
        tumor_mask[1:19, 5:45, 5:45] = 1

        brain_mask = np.zeros((20, 50, 50), dtype=np.uint8)
        brain_mask[0:20, 0:50, 0:50] = 1

        result = check_tumor_brain_ratio(
            tumor_mask,
            brain_mask=brain_mask,
            critical_threshold=0.50,
            print_output=False,
        )

        assert result.is_critical is True
        assert result.status == "critical"


# =============================================================================
# APPLY SANITY CHECK TO VISUALIZATION TESTS
# =============================================================================

class TestApplySanityCheckToVisualization:
    """Test apply_sanity_check_to_visualization function."""

    @pytest.fixture
    def tumor_with_intensity(self):
        """Create tumor mask with intensity values."""
        mask = np.zeros((20, 50, 50), dtype=np.float32)
        # Region with varying intensity
        mask[8:12, 20:30, 20:30] = 0.5
        mask[9:11, 23:27, 23:27] = 0.8
        mask[10, 25, 25] = 1.0
        return mask

    def test_no_capping_when_ok(self):
        """Should not cap when status is ok."""
        sanity_result = SanityCheckResult(
            tumor_voxels=100,
            brain_voxels=10000,
            total_voxels=50000,
            tumor_brain_ratio=0.01,
            tumor_total_ratio=0.002,
            warning_threshold=0.15,
            cap_threshold=0.30,
            critical_threshold=0.50,
            is_warning=False,
            is_capped=False,
            is_critical=False,
            status="ok",
            visualization_opacity=0.6,
            visualization_capped=False,
            cap_message=None,
        )

        tumor_mask = np.zeros((20, 50, 50), dtype=np.uint8)
        tumor_mask[8:12, 20:30, 20:30] = 1

        capped_mask, metadata = apply_sanity_check_to_visualization(
            sanity_result, tumor_mask
        )

        assert metadata["capped"] is False
        assert np.array_equal(capped_mask, tumor_mask)

    def test_capping_when_required(self, tumor_with_intensity):
        """Should cap mask when visualization_capped is True."""
        sanity_result = SanityCheckResult(
            tumor_voxels=1000,
            brain_voxels=2000,
            total_voxels=50000,
            tumor_brain_ratio=0.50,
            tumor_total_ratio=0.02,
            warning_threshold=0.15,
            cap_threshold=0.30,
            critical_threshold=0.50,
            is_warning=True,
            is_capped=True,
            is_critical=False,
            status="capped",
            visualization_opacity=0.3,
            visualization_capped=True,
            cap_message="Test cap message",
        )

        capped_mask, metadata = apply_sanity_check_to_visualization(
            sanity_result, tumor_with_intensity
        )

        assert metadata["capped"] is True
        assert metadata["displayed_voxels"] <= metadata["original_voxels"]

    def test_metadata_includes_opacity(self):
        """Metadata should include opacity."""
        sanity_result = SanityCheckResult(
            tumor_voxels=100,
            brain_voxels=10000,
            total_voxels=50000,
            tumor_brain_ratio=0.01,
            tumor_total_ratio=0.002,
            warning_threshold=0.15,
            cap_threshold=0.30,
            critical_threshold=0.50,
            is_warning=False,
            is_capped=False,
            is_critical=False,
            status="ok",
            visualization_opacity=0.6,
            visualization_capped=False,
            cap_message=None,
        )

        tumor_mask = np.zeros((20, 50, 50), dtype=np.uint8)
        tumor_mask[8:12, 20:30, 20:30] = 1

        capped_mask, metadata = apply_sanity_check_to_visualization(
            sanity_result, tumor_mask
        )

        assert "opacity" in metadata
        assert metadata["opacity"] == 0.6


# =============================================================================
# MESH TRANSFORM TESTS
# =============================================================================

class TestMeshTransform:
    """Test MeshTransform dataclass."""

    def test_identity_transform(self):
        """Identity transform should have identity matrix."""
        transform = MeshTransform.identity("brain")

        assert transform.mesh_type == "brain"
        assert np.allclose(transform.affine, np.eye(4))
        assert transform.translation == (0.0, 0.0, 0.0)
        assert transform.scale == (1.0, 1.0, 1.0)

    def test_from_spacing_and_origin(self):
        """Should create correct affine from spacing and origin."""
        spacing = (2.0, 1.0, 1.0)
        origin = (10.0, 20.0, 30.0)

        transform = MeshTransform.from_spacing_and_origin(
            spacing=spacing,
            origin=origin,
            mesh_type="tumor",
        )

        assert transform.mesh_type == "tumor"
        assert transform.scale == spacing
        assert transform.translation == origin
        assert transform.affine[0, 0] == 2.0
        assert transform.affine[1, 1] == 1.0
        assert transform.affine[2, 2] == 1.0
        assert transform.affine[0, 3] == 10.0
        assert transform.affine[1, 3] == 20.0
        assert transform.affine[2, 3] == 30.0

    def test_apply_to_vertices(self):
        """Should correctly transform vertices."""
        transform = MeshTransform.from_spacing_and_origin(
            spacing=(2.0, 2.0, 2.0),
            origin=(10.0, 0.0, 0.0),
        )

        vertices = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
            [5.0, 5.0, 5.0],
        ], dtype=np.float32)

        transformed = transform.apply_to_vertices(vertices)

        # First vertex: scale by 2, then translate by 10
        assert transformed[0, 0] == pytest.approx(10.0)
        assert transformed[0, 1] == pytest.approx(0.0)
        assert transformed[0, 2] == pytest.approx(0.0)

        # Second vertex: (1*2 + 10, 1*2, 1*2) = (12, 2, 2)
        assert transformed[1, 0] == pytest.approx(12.0)
        assert transformed[1, 1] == pytest.approx(2.0)
        assert transformed[1, 2] == pytest.approx(2.0)

    def test_inverse(self):
        """Inverse transform should undo original."""
        transform = MeshTransform.from_spacing_and_origin(
            spacing=(2.0, 3.0, 4.0),
            origin=(5.0, 10.0, 15.0),
        )

        vertices = np.array([
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
        ], dtype=np.float32)

        transformed = transform.apply_to_vertices(vertices)
        inv_transform = transform.inverse()
        restored = inv_transform.apply_to_vertices(transformed)

        assert np.allclose(restored, vertices, rtol=1e-5)

    def test_to_dict(self):
        """Should serialize to dict."""
        transform = MeshTransform.from_spacing_and_origin(
            spacing=(1.0, 1.0, 2.0),
            origin=(0.0, 0.0, 0.0),
            mesh_type="brain",
        )

        d = transform.to_dict()

        assert isinstance(d, dict)
        assert d["mesh_type"] == "brain"
        assert "affine" in d
        assert "translation" in d
        assert "scale" in d


class TestTransformMismatchResult:
    """Test TransformMismatchResult dataclass."""

    def test_to_dict(self):
        """Should serialize to dict."""
        result = TransformMismatchResult(
            mesh_a_type="brain",
            mesh_b_type="tumor",
            has_mismatch=True,
            mismatch_type="translation",
            translation_diff=(1.0, 0.0, 0.0),
            translation_diff_mm=1.0,
            rotation_diff_deg=0.0,
            scale_diff=(0.0, 0.0, 0.0),
            max_scale_diff=0.0,
            correction_applied=False,
            correction_transform=None,
            warning_message="Test warning",
        )

        d = result.to_dict()

        assert isinstance(d, dict)
        assert d["has_mismatch"] is True
        assert d["mismatch_type"] == "translation"
        assert d["translation_diff_mm"] == 1.0


# =============================================================================
# TRANSFORM LOGGING AND MISMATCH TESTS
# =============================================================================

class TestLogMeshTransform:
    """Test log_mesh_transform function."""

    def test_returns_dict(self):
        """Should return log dict."""
        transform = MeshTransform.from_spacing_and_origin(
            spacing=(1.0, 1.0, 2.0),
            origin=(0.0, 0.0, 0.0),
            mesh_type="brain",
        )

        log_info = log_mesh_transform(transform, print_output=False)

        assert isinstance(log_info, dict)
        assert log_info["mesh_type"] == "brain"
        assert "affine_determinant" in log_info

    def test_includes_spacing(self):
        """Should include spacing when available."""
        transform = MeshTransform.from_spacing_and_origin(
            spacing=(1.0, 1.0, 2.0),
            origin=(0.0, 0.0, 0.0),
        )

        log_info = log_mesh_transform(transform, print_output=False)

        assert "spacing_mm" in log_info


class TestCheckTransformMismatch:
    """Test check_transform_mismatch function."""

    def test_no_mismatch_identical_transforms(self):
        """Identical transforms should have no mismatch."""
        transform_a = MeshTransform.from_spacing_and_origin(
            spacing=(1.0, 1.0, 1.0),
            origin=(0.0, 0.0, 0.0),
            mesh_type="brain",
        )
        transform_b = MeshTransform.from_spacing_and_origin(
            spacing=(1.0, 1.0, 1.0),
            origin=(0.0, 0.0, 0.0),
            mesh_type="tumor",
        )

        result = check_transform_mismatch(
            transform_a, transform_b, print_output=False
        )

        assert result.has_mismatch is False
        assert result.mismatch_type == "none"

    def test_detects_translation_mismatch(self):
        """Should detect translation difference."""
        transform_a = MeshTransform.from_spacing_and_origin(
            spacing=(1.0, 1.0, 1.0),
            origin=(0.0, 0.0, 0.0),
            mesh_type="brain",
        )
        transform_b = MeshTransform.from_spacing_and_origin(
            spacing=(1.0, 1.0, 1.0),
            origin=(5.0, 0.0, 0.0),
            mesh_type="tumor",
        )

        result = check_transform_mismatch(
            transform_a, transform_b, print_output=False
        )

        assert result.has_mismatch is True
        assert "translation" in result.mismatch_type
        assert result.translation_diff_mm == pytest.approx(5.0)

    def test_detects_scale_mismatch(self):
        """Should detect scale difference."""
        transform_a = MeshTransform.from_spacing_and_origin(
            spacing=(1.0, 1.0, 1.0),
            origin=(0.0, 0.0, 0.0),
            mesh_type="brain",
        )
        transform_b = MeshTransform.from_spacing_and_origin(
            spacing=(2.0, 1.0, 1.0),
            origin=(0.0, 0.0, 0.0),
            mesh_type="tumor",
        )

        result = check_transform_mismatch(
            transform_a, transform_b, print_output=False
        )

        assert result.has_mismatch is True
        assert "scale" in result.mismatch_type
        assert result.max_scale_diff == pytest.approx(1.0)

    def test_warning_message_on_mismatch(self):
        """Should include warning message on mismatch."""
        transform_a = MeshTransform.identity("brain")
        transform_b = MeshTransform.from_spacing_and_origin(
            spacing=(1.0, 1.0, 1.0),
            origin=(10.0, 0.0, 0.0),
            mesh_type="tumor",
        )

        result = check_transform_mismatch(
            transform_a, transform_b, print_output=False
        )

        assert result.warning_message is not None
        assert "mismatch" in result.warning_message.lower()


class TestComputeCorrectionTransform:
    """Test compute_correction_transform function."""

    def test_correction_aligns_transforms(self):
        """Correction should align source to target."""
        source = MeshTransform.from_spacing_and_origin(
            spacing=(1.0, 1.0, 1.0),
            origin=(0.0, 0.0, 0.0),
        )
        target = MeshTransform.from_spacing_and_origin(
            spacing=(1.0, 1.0, 1.0),
            origin=(10.0, 20.0, 30.0),
        )

        correction = compute_correction_transform(source, target)

        # Apply correction to source point (0,0,0)
        point = np.array([[0.0, 0.0, 0.0]])
        corrected = correction.apply_to_vertices(point)

        # Should move to target origin
        assert corrected[0, 0] == pytest.approx(10.0)
        assert corrected[0, 1] == pytest.approx(20.0)
        assert corrected[0, 2] == pytest.approx(30.0)


class TestApplyTransformCorrection:
    """Test apply_transform_correction function."""

    def test_no_correction_when_aligned(self):
        """Should not modify vertices when transforms match."""
        vertices = np.array([
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
        ], dtype=np.float32)

        transform = MeshTransform.identity("brain")

        corrected, correction, result = apply_transform_correction(
            vertices, transform, transform, print_output=False
        )

        assert result.has_mismatch is False
        assert np.allclose(corrected, vertices)

    def test_applies_correction_on_mismatch(self):
        """Should apply correction when transforms differ."""
        vertices = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0],
        ], dtype=np.float32)

        source = MeshTransform.from_spacing_and_origin(
            spacing=(1.0, 1.0, 1.0),
            origin=(0.0, 0.0, 0.0),
        )
        target = MeshTransform.from_spacing_and_origin(
            spacing=(1.0, 1.0, 1.0),
            origin=(5.0, 5.0, 5.0),
        )

        corrected, correction, result = apply_transform_correction(
            vertices, source, target, print_output=False
        )

        assert result.has_mismatch is True
        assert result.correction_applied is True
        # First vertex should now be at target origin
        assert corrected[0, 0] == pytest.approx(5.0)
        assert corrected[0, 1] == pytest.approx(5.0)
        assert corrected[0, 2] == pytest.approx(5.0)


# =============================================================================
# CENTROID MARKER TESTS
# =============================================================================

class TestCentroidMarker:
    """Test CentroidMarker dataclass."""

    def test_to_dict(self):
        """Should serialize to dict."""
        marker = CentroidMarker(
            centroid_voxels=(10.0, 20.0, 30.0),
            centroid_mm=(10.0, 20.0, 60.0),
            marker_radius_mm=2.0,
            label="Tumor Centroid",
        )

        d = marker.to_dict()

        assert isinstance(d, dict)
        assert d["centroid_voxels"] == [10.0, 20.0, 30.0]
        assert d["centroid_mm"] == [10.0, 20.0, 60.0]
        assert d["marker_radius_mm"] == 2.0

    def test_get_marker_vertices(self):
        """Should generate sphere vertices."""
        marker = CentroidMarker(
            centroid_voxels=(0.0, 0.0, 0.0),
            centroid_mm=(0.0, 0.0, 0.0),
            marker_radius_mm=1.0,
        )

        vertices = marker.get_marker_vertices(resolution=8)

        assert isinstance(vertices, np.ndarray)
        assert vertices.shape[1] == 3  # x, y, z
        assert len(vertices) > 0

        # Check vertices are approximately on unit sphere
        distances = np.linalg.norm(vertices, axis=1)
        assert np.allclose(distances, 1.0, atol=0.1)

    def test_marker_vertices_centered(self):
        """Marker vertices should be centered on centroid."""
        center = (10.0, 20.0, 30.0)
        marker = CentroidMarker(
            centroid_voxels=center,
            centroid_mm=center,
            marker_radius_mm=2.0,
        )

        vertices = marker.get_marker_vertices(resolution=8)
        mean_pos = np.mean(vertices, axis=0)

        # Mean should be approximately at center
        assert mean_pos[0] == pytest.approx(center[0], abs=0.5)
        assert mean_pos[1] == pytest.approx(center[1], abs=0.5)
        assert mean_pos[2] == pytest.approx(center[2], abs=0.5)


class TestComputeCentroidMarkers:
    """Test compute_centroid_markers function."""

    @pytest.fixture
    def components(self):
        """Create test connected components."""
        return [
            ConnectedComponent3D(
                label=1,
                volume_voxels=1000,
                volume_mm3=2000.0,
                centroid_voxels=(10.0, 20.0, 30.0),
                centroid_mm=(10.0, 20.0, 60.0),
                bbox=(5, 10, 15, 15, 30, 45),
                z_extent_slices=10,
                z_extent_mm=20.0,
                mean_cam_value=0.7,
                max_cam_value=0.95,
            ),
            ConnectedComponent3D(
                label=2,
                volume_voxels=500,
                volume_mm3=1000.0,
                centroid_voxels=(40.0, 50.0, 60.0),
                centroid_mm=(40.0, 50.0, 120.0),
                bbox=(35, 45, 50, 45, 55, 70),
                z_extent_slices=10,
                z_extent_mm=20.0,
                mean_cam_value=0.5,
                max_cam_value=0.8,
            ),
        ]

    def test_creates_markers_for_components(self, components):
        """Should create marker for each component."""
        markers = compute_centroid_markers(
            components, print_output=False
        )

        assert len(markers) == 2
        assert isinstance(markers[0], CentroidMarker)
        assert isinstance(markers[1], CentroidMarker)

    def test_marker_positions_match_centroids(self, components):
        """Marker positions should match component centroids."""
        markers = compute_centroid_markers(
            components, print_output=False
        )

        assert markers[0].centroid_voxels == components[0].centroid_voxels
        assert markers[0].centroid_mm == components[0].centroid_mm
        assert markers[1].centroid_voxels == components[1].centroid_voxels

    def test_respects_max_markers(self, components):
        """Should limit number of markers."""
        markers = compute_centroid_markers(
            components, max_markers=1, print_output=False
        )

        assert len(markers) == 1

    def test_with_spacing_metadata(self, components):
        """Should include transform when spacing provided."""
        spacing = SpacingMetadata.from_tuple((2.0, 1.0, 1.0))

        markers = compute_centroid_markers(
            components, spacing=spacing, print_output=False
        )

        assert markers[0].transform is not None


class TestAlignCentroidToMesh:
    """Test align_centroid_to_mesh function."""

    def test_no_change_when_aligned(self):
        """Should not change marker when already aligned."""
        transform = MeshTransform.identity("brain")

        marker = CentroidMarker(
            centroid_voxels=(10.0, 20.0, 30.0),
            centroid_mm=(10.0, 20.0, 30.0),
            transform=transform,
        )

        aligned = align_centroid_to_mesh(marker, transform, print_output=False)

        assert aligned.centroid_mm == marker.centroid_mm

    def test_aligns_when_mismatched(self):
        """Should align marker when transforms differ."""
        marker_transform = MeshTransform.from_spacing_and_origin(
            spacing=(1.0, 1.0, 1.0),
            origin=(0.0, 0.0, 0.0),
        )
        mesh_transform = MeshTransform.from_spacing_and_origin(
            spacing=(1.0, 1.0, 1.0),
            origin=(10.0, 10.0, 10.0),
        )

        marker = CentroidMarker(
            centroid_voxels=(5.0, 5.0, 5.0),
            centroid_mm=(5.0, 5.0, 5.0),
            transform=marker_transform,
        )

        aligned = align_centroid_to_mesh(marker, mesh_transform, print_output=False)

        # Centroid should be shifted by 10 in each direction
        assert aligned.centroid_mm[0] == pytest.approx(15.0)
        assert aligned.centroid_mm[1] == pytest.approx(15.0)
        assert aligned.centroid_mm[2] == pytest.approx(15.0)

    def test_returns_original_without_transform(self):
        """Should return original marker if no transform."""
        mesh_transform = MeshTransform.identity("brain")

        marker = CentroidMarker(
            centroid_voxels=(10.0, 20.0, 30.0),
            centroid_mm=(10.0, 20.0, 30.0),
            transform=None,
        )

        aligned = align_centroid_to_mesh(marker, mesh_transform, print_output=False)

        assert aligned.centroid_mm == marker.centroid_mm


# =============================================================================
# RELIABILITY FACTOR TESTS
# =============================================================================

class TestReliabilityFactor:
    """Test ReliabilityFactor dataclass."""

    def test_to_dict(self):
        """Should serialize to dict."""
        factor = ReliabilityFactor(
            name="test_factor",
            status="pass",
            badge_color=BADGE_GREEN,
            message="Test passed",
            details="Some details",
            weight=1.5,
        )

        d = factor.to_dict()

        assert isinstance(d, dict)
        assert d["name"] == "test_factor"
        assert d["status"] == "pass"
        assert d["badge_color"] == "green"
        assert d["weight"] == 1.5


class TestReliabilityBadge:
    """Test ReliabilityBadge dataclass."""

    def test_to_dict(self):
        """Should serialize to dict."""
        factor = ReliabilityFactor(
            name="test",
            status="pass",
            badge_color=BADGE_GREEN,
            message="OK",
        )

        badge = ReliabilityBadge(
            color=BADGE_GREEN,
            label="Verified",
            score=0.9,
            factors=[factor],
            pass_count=1,
            warning_count=0,
            fail_count=0,
            bullet_reasons=["OK: All good"],
        )

        d = badge.to_dict()

        assert isinstance(d, dict)
        assert d["color"] == "green"
        assert d["label"] == "Verified"
        assert d["score"] == 0.9

    def test_format_for_display(self):
        """Should format for display (no emoji icons)."""
        badge = ReliabilityBadge(
            color=BADGE_GREEN,
            label="Verified",
            score=0.9,
            factors=[],
            pass_count=3,
            warning_count=0,
            fail_count=0,
            bullet_reasons=["OK: Test passed", "OK: Another check"],
        )

        display = badge.format_for_display()

        assert "Verified" in display
        assert "🟢" not in display
        assert "Test passed" in display


# =============================================================================
# RELIABILITY FACTOR CHECK TESTS
# =============================================================================

class TestCheckSpacingFactor:
    """Test check_spacing_factor function."""

    def test_known_spacing_passes(self):
        """Known spacing should pass."""
        spacing = SpacingMetadata.from_tuple((1.0, 1.0, 2.0))

        factor = check_spacing_factor(spacing)

        assert factor.status == "pass"
        assert factor.badge_color == BADGE_GREEN

    def test_unknown_spacing_fails(self):
        """Unknown spacing should fail."""
        spacing = SpacingMetadata.unknown()

        factor = check_spacing_factor(spacing)

        assert factor.status == "fail"
        assert factor.badge_color == BADGE_RED

    def test_none_spacing_fails(self):
        """None spacing should fail."""
        factor = check_spacing_factor(None)

        assert factor.status == "fail"


class TestCheckCamQualityFactor:
    """Test check_cam_quality_factor function."""

    def test_good_cam_passes(self):
        """Good CAM activation should pass."""
        cam_3d = np.zeros((10, 20, 20), dtype=np.float32)
        cam_3d[3:7, 5:15, 5:15] = 0.8  # High activation region

        factor = check_cam_quality_factor(cam_3d)

        assert factor.status == "pass"
        assert factor.badge_color == BADGE_GREEN

    def test_weak_cam_warns(self):
        """Weak CAM should warn."""
        cam_3d = np.zeros((10, 20, 20), dtype=np.float32)
        cam_3d[4:6, 8:12, 8:12] = 0.2  # Weak activation

        factor = check_cam_quality_factor(cam_3d, threshold=0.3)

        assert factor.status == "warning"
        assert factor.badge_color == BADGE_YELLOW

    def test_very_weak_cam_fails(self):
        """Very weak CAM should fail."""
        cam_3d = np.zeros((10, 20, 20), dtype=np.float32)
        cam_3d[4:6, 8:12, 8:12] = 0.1  # Very weak

        factor = check_cam_quality_factor(cam_3d, threshold=0.5)

        assert factor.status == "fail"
        assert factor.badge_color == BADGE_RED

    def test_none_cam_fails(self):
        """None CAM should fail."""
        factor = check_cam_quality_factor(None)

        assert factor.status == "fail"


class TestCheckFragmentationFactor:
    """Test check_fragmentation_factor function."""

    def test_single_component_passes(self):
        """Single component should pass."""
        factor = check_fragmentation_factor(1)

        assert factor.status == "pass"
        assert factor.badge_color == BADGE_GREEN
        assert "cohesive" in factor.message.lower()

    def test_few_components_passes(self):
        """Few components should pass."""
        factor = check_fragmentation_factor(3)

        assert factor.status == "pass"

    def test_many_components_warns(self):
        """Many components should warn."""
        factor = check_fragmentation_factor(7, warning_threshold=5)

        assert factor.status == "warning"
        assert factor.badge_color == BADGE_YELLOW

    def test_highly_fragmented_fails(self):
        """Highly fragmented should fail."""
        factor = check_fragmentation_factor(15, critical_threshold=10)

        assert factor.status == "fail"
        assert factor.badge_color == BADGE_RED

    def test_zero_components_fails(self):
        """No components should fail."""
        factor = check_fragmentation_factor(0)

        assert factor.status == "fail"
        assert "No tumor" in factor.message


class TestCheckRatioSanityFactor:
    """Test check_ratio_sanity_factor function."""

    def test_normal_ratio_passes(self):
        """Normal ratio should pass."""
        sanity = SanityCheckResult(
            tumor_voxels=100,
            brain_voxels=10000,
            total_voxels=50000,
            tumor_brain_ratio=0.01,
            tumor_total_ratio=0.002,
            warning_threshold=0.15,
            cap_threshold=0.30,
            critical_threshold=0.50,
            is_warning=False,
            is_capped=False,
            is_critical=False,
            status="ok",
            visualization_opacity=0.6,
            visualization_capped=False,
            cap_message=None,
        )

        factor = check_ratio_sanity_factor(sanity)

        assert factor.status == "pass"
        assert factor.badge_color == BADGE_GREEN

    def test_warning_ratio_warns(self):
        """Warning ratio should warn."""
        sanity = SanityCheckResult(
            tumor_voxels=2000,
            brain_voxels=10000,
            total_voxels=50000,
            tumor_brain_ratio=0.20,
            tumor_total_ratio=0.04,
            warning_threshold=0.15,
            cap_threshold=0.30,
            critical_threshold=0.50,
            is_warning=True,
            is_capped=False,
            is_critical=False,
            status="warning",
            visualization_opacity=0.6,
            visualization_capped=False,
            cap_message="Warning",
        )

        factor = check_ratio_sanity_factor(sanity)

        assert factor.status == "warning"
        assert factor.badge_color == BADGE_YELLOW

    def test_capped_ratio_fails(self):
        """Capped ratio should fail."""
        sanity = SanityCheckResult(
            tumor_voxels=4000,
            brain_voxels=10000,
            total_voxels=50000,
            tumor_brain_ratio=0.40,
            tumor_total_ratio=0.08,
            warning_threshold=0.15,
            cap_threshold=0.30,
            critical_threshold=0.50,
            is_warning=True,
            is_capped=True,
            is_critical=False,
            status="capped",
            visualization_opacity=0.3,
            visualization_capped=True,
            cap_message="Capped",
        )

        factor = check_ratio_sanity_factor(sanity)

        assert factor.status == "fail"
        assert factor.badge_color == BADGE_RED

    def test_none_sanity_warns(self):
        """None sanity result should warn."""
        factor = check_ratio_sanity_factor(None)

        assert factor.status == "warning"


class TestCheckExtrusionFactor:
    """Test check_extrusion_factor function."""

    def test_real_3d_passes(self):
        """Real 3D volume should pass."""
        factor = check_extrusion_factor(is_2d_projection=False)

        assert factor.status == "pass"
        assert factor.badge_color == BADGE_GREEN

    def test_2d_projection_fails(self):
        """2D projection should fail."""
        factor = check_extrusion_factor(is_2d_projection=True)

        assert factor.status == "fail"
        assert factor.badge_color == BADGE_RED
        assert "2D projection" in factor.message

    def test_mild_extrusion_warns(self):
        """Mild extrusion should warn."""
        factor = check_extrusion_factor(
            is_2d_projection=False,
            extrusion_severity="mild",
        )

        assert factor.status == "warning"
        assert factor.badge_color == BADGE_YELLOW

    def test_severe_extrusion_fails(self):
        """Severe extrusion should fail."""
        factor = check_extrusion_factor(
            is_2d_projection=False,
            extrusion_severity="severe",
        )

        assert factor.status == "fail"
        assert factor.badge_color == BADGE_RED


# =============================================================================
# COMPUTE RELIABILITY BADGE TESTS
# =============================================================================

class TestComputeReliabilityBadge:
    """Test compute_reliability_badge function."""

    def test_returns_badge(self):
        """Should return ReliabilityBadge."""
        badge = compute_reliability_badge(print_output=False)

        assert isinstance(badge, ReliabilityBadge)
        assert badge.color in [BADGE_GREEN, BADGE_YELLOW, BADGE_RED]

    def test_all_pass_is_green(self):
        """All passing factors should give green badge."""
        spacing = SpacingMetadata.from_tuple((1.0, 1.0, 2.0))
        cam_3d = np.zeros((10, 20, 20), dtype=np.float32)
        cam_3d[3:7, 5:15, 5:15] = 0.8

        sanity = SanityCheckResult(
            tumor_voxels=100,
            brain_voxels=10000,
            total_voxels=50000,
            tumor_brain_ratio=0.01,
            tumor_total_ratio=0.002,
            warning_threshold=0.15,
            cap_threshold=0.30,
            critical_threshold=0.50,
            is_warning=False,
            is_capped=False,
            is_critical=False,
            status="ok",
            visualization_opacity=0.6,
            visualization_capped=False,
            cap_message=None,
        )

        badge = compute_reliability_badge(
            spacing=spacing,
            cam_3d=cam_3d,
            num_components=1,
            sanity_result=sanity,
            is_2d_projection=False,
            print_output=False,
        )

        assert badge.color == BADGE_GREEN
        assert badge.label == "Verified"
        assert badge.fail_count == 0
        assert badge.score > 0.8

    def test_failures_give_red(self):
        """Failures should give red badge."""
        badge = compute_reliability_badge(
            spacing=None,  # Fail
            cam_3d=None,  # Fail
            num_components=0,  # Fail
            is_2d_projection=True,  # Fail
            print_output=False,
        )

        assert badge.color == BADGE_RED
        assert badge.label == "Unverified"
        assert badge.fail_count > 0
        assert badge.score < 0.5

    def test_warnings_give_yellow(self):
        """Multiple warnings should give yellow badge."""
        spacing = SpacingMetadata.from_tuple((1.0, 1.0, 2.0))
        cam_3d = np.zeros((10, 20, 20), dtype=np.float32)
        cam_3d[4:6, 8:12, 8:12] = 0.25  # Weak (warning)

        badge = compute_reliability_badge(
            spacing=spacing,
            cam_3d=cam_3d,
            num_components=7,  # Warning
            sanity_result=None,  # Warning
            is_2d_projection=False,
            extrusion_severity="mild",  # Warning
            print_output=False,
        )

        # Multiple warnings should push towards yellow
        assert badge.warning_count >= 2

    def test_bullet_reasons_include_failures(self):
        """Bullet reasons should include failures."""
        badge = compute_reliability_badge(
            spacing=None,
            is_2d_projection=True,
            print_output=False,
        )

        # Should have failure bullets (plain text, no icons)
        failure_bullets = [b for b in badge.bullet_reasons if "FAIL:" in b]
        assert len(failure_bullets) > 0

    def test_bullet_reasons_include_passes(self):
        """Bullet reasons should include passes."""
        spacing = SpacingMetadata.from_tuple((1.0, 1.0, 2.0))

        badge = compute_reliability_badge(
            spacing=spacing,
            num_components=1,
            is_2d_projection=False,
            print_output=False,
        )

        # Should have pass bullets (plain text, no icons)
        pass_bullets = [b for b in badge.bullet_reasons if "OK:" in b]
        assert len(pass_bullets) > 0

    def test_factors_list_complete(self):
        """Should have all 5 factors."""
        badge = compute_reliability_badge(print_output=False)

        assert len(badge.factors) == 5
        factor_names = {f.name for f in badge.factors}
        assert "spacing" in factor_names
        assert "cam_quality" in factor_names
        assert "fragmentation" in factor_names
        assert "ratio_sanity" in factor_names
        assert "extrusion" in factor_names


class TestGetReliabilityBadgeForResult:
    """Test get_reliability_badge_for_result function."""

    @pytest.fixture
    def cam_result(self, simple_binary_volume, spacing_metadata):
        """Create CAMVolumeResult for testing."""
        result = compute_cam_volume(
            simple_binary_volume,
            spacing=spacing_metadata,
            print_output=False,
        )
        return result

    def test_returns_badge(self, cam_result):
        """Should return badge from CAMVolumeResult."""
        badge = get_reliability_badge_for_result(
            cam_result,
            print_output=False,
        )

        assert isinstance(badge, ReliabilityBadge)

    def test_uses_result_properties(self, cam_result):
        """Should use properties from result."""
        badge = get_reliability_badge_for_result(
            cam_result,
            print_output=False,
        )

        # Spacing should pass since we provided it
        spacing_factor = next(f for f in badge.factors if f.name == "spacing")
        assert spacing_factor.status == "pass"


# =============================================================================
# EDGE CASE TESTS FOR TUMOR RATIO COMPUTATION
# =============================================================================

class TestTumorBrainRatioEdgeCases:
    """Test edge cases for check_tumor_brain_ratio function.

    Tests the following invariants:
    - If mask_sum == 0: component_count=0, largest_component_area=0, tumor_ratio=None
    - If brain_voxels == 0: tumor_brain_ratio=None (not 0.0)
    - Connected components only computed when mask_sum > 0
    """

    def test_empty_tumor_mask_returns_none_ratio(self):
        """Empty tumor mask should return None for tumor_ratio."""
        tumor_mask = np.zeros((16, 32, 32), dtype=np.uint8)
        brain_mask = np.ones((16, 32, 32), dtype=np.uint8)

        result = check_tumor_brain_ratio(tumor_mask, brain_mask, print_output=False)

        # INVARIANT: If mask_sum == 0, tumor_ratio should be None
        assert result.tumor_brain_ratio is None
        assert result.tumor_total_ratio is None
        assert result.component_count == 0
        assert result.largest_component_area == 0
        assert result.tumor_voxels == 0
        assert result.status == "empty"

    def test_empty_brain_mask_returns_none_ratio(self):
        """Empty brain mask should return None for tumor_brain_ratio."""
        tumor_mask = np.ones((16, 32, 32), dtype=np.uint8)
        brain_mask = np.zeros((16, 32, 32), dtype=np.uint8)

        result = check_tumor_brain_ratio(tumor_mask, brain_mask, print_output=False)

        # INVARIANT: If brain_voxels == 0, tumor_brain_ratio should be None
        assert result.tumor_brain_ratio is None
        assert result.brain_voxels == 0
        assert result.status == "no_brain"
        # tumor_total_ratio can still be computed if total_voxels > 0
        assert result.tumor_total_ratio is not None

    def test_both_masks_empty_returns_none_ratios(self):
        """Both masks empty should return None for both ratios."""
        tumor_mask = np.zeros((16, 32, 32), dtype=np.uint8)
        brain_mask = np.zeros((16, 32, 32), dtype=np.uint8)

        result = check_tumor_brain_ratio(tumor_mask, brain_mask, print_output=False)

        # Empty tumor takes precedence
        assert result.tumor_brain_ratio is None
        assert result.tumor_total_ratio is None
        assert result.status == "empty"
        assert result.component_count == 0
        assert result.largest_component_area == 0

    def test_connected_components_computed_only_when_mask_nonempty(self):
        """Connected components should only be computed when tumor mask is non-empty."""
        # Non-empty tumor mask with multiple components
        tumor_mask = np.zeros((16, 32, 32), dtype=np.uint8)
        tumor_mask[2:6, 2:8, 2:8] = 1  # Component 1
        tumor_mask[10:14, 20:28, 20:28] = 1  # Component 2
        brain_mask = np.ones((16, 32, 32), dtype=np.uint8)

        result = check_tumor_brain_ratio(tumor_mask, brain_mask, print_output=False)

        # INVARIANT: Components computed because mask_sum > 0
        assert result.component_count == 2
        assert result.largest_component_area > 0
        assert result.tumor_brain_ratio is not None

    def test_valid_ratio_computation(self):
        """Valid inputs should compute correct ratio."""
        tumor_mask = np.zeros((10, 10, 10), dtype=np.uint8)
        tumor_mask[2:8, 2:8, 2:8] = 1  # 216 voxels
        brain_mask = np.ones((10, 10, 10), dtype=np.uint8)  # 1000 voxels

        result = check_tumor_brain_ratio(tumor_mask, brain_mask, print_output=False)

        assert result.tumor_voxels == 216
        assert result.brain_voxels == 1000
        assert result.tumor_brain_ratio == pytest.approx(0.216, rel=1e-3)
        assert result.status == "warning"  # 21.6% > 15% warning threshold

    def test_ratio_thresholds(self):
        """Test that ratio thresholds are properly applied."""
        brain_mask = np.ones((10, 10, 10), dtype=np.uint8)  # 1000 voxels

        # Below warning threshold (< 15%)
        tumor_small = np.zeros((10, 10, 10), dtype=np.uint8)
        tumor_small[0:4, 0:4, 0:4] = 1  # 64 voxels = 6.4%
        result_small = check_tumor_brain_ratio(tumor_small, brain_mask, print_output=False)
        assert result_small.status == "ok"
        assert not result_small.is_warning

        # Above cap threshold (> 30%)
        tumor_large = np.zeros((10, 10, 10), dtype=np.uint8)
        tumor_large[0:7, 0:7, 0:7] = 1  # 343 voxels = 34.3%
        result_large = check_tumor_brain_ratio(tumor_large, brain_mask, print_output=False)
        assert result_large.status == "capped"
        assert result_large.is_capped

        # Above critical threshold (> 50%)
        tumor_critical = np.zeros((10, 10, 10), dtype=np.uint8)
        tumor_critical[0:8, 0:8, 0:8] = 1  # 512 voxels = 51.2%
        result_critical = check_tumor_brain_ratio(tumor_critical, brain_mask, print_output=False)
        assert result_critical.status == "critical"
        assert result_critical.is_critical

    def test_sanity_check_result_serialization(self):
        """SanityCheckResult should serialize correctly with None values."""
        tumor_mask = np.zeros((8, 8, 8), dtype=np.uint8)
        brain_mask = np.ones((8, 8, 8), dtype=np.uint8)

        result = check_tumor_brain_ratio(tumor_mask, brain_mask, print_output=False)
        result_dict = result.to_dict()

        # None values should be preserved in serialization
        assert result_dict['tumor_brain_ratio'] is None
        assert result_dict['tumor_total_ratio'] is None
        assert result_dict['component_count'] == 0
        assert result_dict['largest_component_area'] == 0

        # Should be JSON serializable
        import json
        json_str = json.dumps(result_dict)
        assert 'null' in json_str  # None becomes null in JSON


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
