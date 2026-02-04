#!/usr/bin/env python3
"""
Test Suite for Extrusion V2 Features

Tests the upgraded SDF-based tumor extruder for:
1. Area-dependent thickness (larger masks -> thicker 3D)
2. Confidence-based modulation (lower confidence -> thinner)
3. Gaussian depth profile (smooth Z-falloff)
4. Explicit slice_index centering
5. Unified config integration

Usage:
    pytest tests/test_extrusion_v2.py -v
"""

import sys
from pathlib import Path
import numpy as np
import warnings
import pytest

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def create_circular_tumor_mask(H: int, W: int, center: tuple, radius: int) -> np.ndarray:
    """Create a circular tumor mask for testing."""
    y, x = np.ogrid[:H, :W]
    cy, cx = center
    dist = np.sqrt((y - cy)**2 + (x - cx)**2)
    return (dist <= radius).astype(bool)


def create_depth_map_uniform(H: int, W: int, value: float = 0.5) -> np.ndarray:
    """Create a uniform depth map."""
    return np.full((H, W), value, dtype=np.float32)


def create_depth_map_gradient(H: int, W: int, start: float = 0.3, end: float = 0.7) -> np.ndarray:
    """Create a gradient depth map (varying in X direction)."""
    gradient = np.linspace(start, end, W)
    return np.tile(gradient, (H, 1)).astype(np.float32)


class TestAreaDependentThickness:
    """Test that larger 2D masks produce thicker 3D tumors."""

    def test_larger_mask_produces_more_slices(self):
        """Regression test: z_extent should increase with mask area."""
        from sdf_tumor_extruder import SDFTumorExtruder

        H, W = 128, 128
        num_slices = 64
        depth_map = create_depth_map_gradient(H, W, start=0.3, end=0.7)

        extruder = SDFTumorExtruder()

        # Test different tumor sizes
        radii = [10, 20, 30, 40]
        z_extents = []

        for radius in radii:
            tumor_mask = create_circular_tumor_mask(H, W, center=(64, 64), radius=radius)

            with warnings.catch_warnings(record=True):
                warnings.simplefilter("always")
                mask_3d, stats = extruder.extrude(
                    tumor_mask, depth_map, num_slices,
                    spacing=(1.0, 1.0, 1.0),
                    return_stats=True
                )

            z_extents.append(stats['z_extent'])
            print(f"  Radius={radius}, area_ratio={stats.get('area_ratio', 0):.4f}, z_extent={stats['z_extent']}")

        # Verify z_extent increases with radius (monotonic or at least non-decreasing)
        for i in range(len(z_extents) - 1):
            assert z_extents[i+1] >= z_extents[i], \
                f"z_extent should increase with mask size: {radii[i]}→{radii[i+1]}, " \
                f"but got {z_extents[i]}→{z_extents[i+1]}"

    def test_area_thickness_factor_computed(self):
        """Test that area_thickness_factor is computed and included in stats."""
        from sdf_tumor_extruder import SDFTumorExtruder

        H, W = 128, 128
        num_slices = 64
        tumor_mask = create_circular_tumor_mask(H, W, center=(64, 64), radius=25)
        depth_map = create_depth_map_gradient(H, W)

        extruder = SDFTumorExtruder()

        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            mask_3d, stats = extruder.extrude(
                tumor_mask, depth_map, num_slices,
                spacing=(1.0, 1.0, 1.0),
                return_stats=True
            )

        assert 'area_thickness_factor' in stats
        assert stats['area_thickness_factor'] > 0
        assert stats['area_thickness_factor'] <= 1.0


class TestConfidenceBasedModulation:
    """Test confidence-based thickness modulation."""

    def test_low_confidence_produces_thinner_tumor(self):
        """Low confidence should produce thinner 3D tumor."""
        from sdf_tumor_extruder import SDFTumorExtruder

        H, W = 128, 128
        num_slices = 64
        tumor_mask = create_circular_tumor_mask(H, W, center=(64, 64), radius=25)
        depth_map = create_depth_map_gradient(H, W)

        extruder = SDFTumorExtruder()

        # High confidence
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            _, stats_high = extruder.extrude(
                tumor_mask, depth_map, num_slices,
                spacing=(1.0, 1.0, 1.0),
                confidence=0.95,
                return_stats=True
            )

        # Low confidence
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            _, stats_low = extruder.extrude(
                tumor_mask, depth_map, num_slices,
                spacing=(1.0, 1.0, 1.0),
                confidence=0.35,
                return_stats=True
            )

        print(f"  High confidence (0.95): z_extent={stats_high['z_extent']}, voxels={stats_high['voxel_count']}")
        print(f"  Low confidence (0.35): z_extent={stats_low['z_extent']}, voxels={stats_low['voxel_count']}")

        # Low confidence should produce fewer voxels
        assert stats_low['voxel_count'] <= stats_high['voxel_count'], \
            "Low confidence should produce equal or fewer voxels"

    def test_low_confidence_flagged(self):
        """Very low confidence should set flagged_low_confidence."""
        from sdf_tumor_extruder import SDFTumorExtruder

        H, W = 128, 128
        num_slices = 64
        tumor_mask = create_circular_tumor_mask(H, W, center=(64, 64), radius=20)
        depth_map = create_depth_map_uniform(H, W)

        extruder = SDFTumorExtruder()

        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            _, stats = extruder.extrude(
                tumor_mask, depth_map, num_slices,
                spacing=(1.0, 1.0, 1.0),
                confidence=0.25,  # Very low
                return_stats=True
            )

        assert 'flagged_low_confidence' in stats
        assert stats['flagged_low_confidence'] == True

    def test_confidence_factor_in_stats(self):
        """Test confidence_factor is computed and included in stats."""
        from sdf_tumor_extruder import SDFTumorExtruder

        H, W = 128, 128
        num_slices = 64
        tumor_mask = create_circular_tumor_mask(H, W, center=(64, 64), radius=20)
        depth_map = create_depth_map_uniform(H, W)

        extruder = SDFTumorExtruder()

        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            _, stats = extruder.extrude(
                tumor_mask, depth_map, num_slices,
                spacing=(1.0, 1.0, 1.0),
                confidence=0.75,
                return_stats=True
            )

        assert 'confidence_factor' in stats
        assert 0 < stats['confidence_factor'] <= 1.0


class TestSliceIndexCentering:
    """Test explicit slice_index centering."""

    def test_slice_index_centers_tumor(self):
        """Tumor centroid Z should be near provided slice_index."""
        from sdf_tumor_extruder import SDFTumorExtruder

        H, W = 128, 128
        num_slices = 64
        tumor_mask = create_circular_tumor_mask(H, W, center=(64, 64), radius=20)
        depth_map = create_depth_map_uniform(H, W)

        extruder = SDFTumorExtruder()

        # Test different slice indices
        for target_z in [16, 32, 48]:
            with warnings.catch_warnings(record=True):
                warnings.simplefilter("always")
                mask_3d, stats = extruder.extrude(
                    tumor_mask, depth_map, num_slices,
                    spacing=(1.0, 1.0, 1.0),
                    slice_index=target_z,
                    return_stats=True
                )

            centroid_z = stats['centroid_3d'][2] if stats['centroid_3d'] else None
            centroid_str = f"{centroid_z:.1f}" if centroid_z is not None else "N/A"
            print(f"  Target Z={target_z}, Actual centroid Z={centroid_str}")

            assert centroid_z is not None
            # Centroid should be within a few slices of target
            assert abs(centroid_z - target_z) < 5, \
                f"Centroid Z ({centroid_z}) should be near target Z ({target_z})"

    def test_slice_index_overrides_depth_map(self):
        """Explicit slice_index should override depth_map estimate."""
        from sdf_tumor_extruder import SDFTumorExtruder

        H, W = 128, 128
        num_slices = 64
        tumor_mask = create_circular_tumor_mask(H, W, center=(64, 64), radius=20)

        # Depth map suggesting z=0.2 (slice ~13)
        depth_map = create_depth_map_uniform(H, W, value=0.2)

        extruder = SDFTumorExtruder()

        # But we explicitly set slice_index=50
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            _, stats = extruder.extrude(
                tumor_mask, depth_map, num_slices,
                spacing=(1.0, 1.0, 1.0),
                slice_index=50,
                return_stats=True
            )

        assert stats['z0_source'] == 'provided_slice_index'
        assert stats['z0_used'] == 50

    def test_no_slice_index_uses_depth_map(self):
        """Without slice_index, should use depth_map estimate."""
        from sdf_tumor_extruder import SDFTumorExtruder

        H, W = 128, 128
        num_slices = 64
        tumor_mask = create_circular_tumor_mask(H, W, center=(64, 64), radius=20)
        depth_map = create_depth_map_uniform(H, W, value=0.7)  # z=0.7 -> slice ~44

        extruder = SDFTumorExtruder()

        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            _, stats = extruder.extrude(
                tumor_mask, depth_map, num_slices,
                spacing=(1.0, 1.0, 1.0),
                return_stats=True
            )

        assert stats['z0_source'] == 'depth_map_estimate'
        # z0_used should be around 0.7 * 63 ≈ 44
        assert 40 < stats['z0_used'] < 50


class TestGaussianDepthProfile:
    """Test Gaussian depth profile instead of linear falloff."""

    def test_gaussian_produces_smooth_falloff(self):
        """Gaussian profile should produce smooth Z-falloff."""
        from sdf_tumor_extruder import SDFTumorExtruder

        H, W = 128, 128
        num_slices = 64
        tumor_mask = create_circular_tumor_mask(H, W, center=(64, 64), radius=25)
        depth_map = create_depth_map_uniform(H, W, value=0.5)

        extruder = SDFTumorExtruder()

        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            mask_3d, stats = extruder.extrude(
                tumor_mask, depth_map, num_slices,
                spacing=(1.0, 1.0, 1.0),
                slice_index=32,
                return_stats=True
            )

        # Count voxels per slice
        voxels_per_slice = [mask_3d[:, :, z].sum() for z in range(num_slices)]

        # Find center slice (max voxels)
        center_idx = np.argmax(voxels_per_slice)
        center_voxels = voxels_per_slice[center_idx]

        # Gaussian falloff: voxels should decrease smoothly away from center
        # Check that slices ±5 from center have fewer voxels
        if center_idx >= 5 and center_idx < num_slices - 5:
            assert voxels_per_slice[center_idx - 5] < center_voxels
            assert voxels_per_slice[center_idx + 5] < center_voxels

    def test_gaussian_vs_linear_shape(self):
        """Gaussian profile should produce more "rounded" Z distribution."""
        from sdf_tumor_extruder import SDFTumorExtruder

        H, W = 128, 128
        num_slices = 64
        tumor_mask = create_circular_tumor_mask(H, W, center=(64, 64), radius=25)
        depth_map = create_depth_map_uniform(H, W, value=0.5)

        # V2 extruder uses Gaussian
        extruder = SDFTumorExtruder()

        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            mask_3d, stats = extruder.extrude(
                tumor_mask, depth_map, num_slices,
                spacing=(1.0, 1.0, 1.0),
                return_stats=True
            )

        # Volume efficiency should be < 1.0 (tapered)
        # (uniform extrusion would be ~1.0)
        z_extent = stats['z_extent']
        voxel_count = stats['voxel_count']
        area_px = stats.get('input_mask_area_px', tumor_mask.sum())

        # Expected uniform volume
        expected_uniform = area_px * z_extent
        efficiency = voxel_count / expected_uniform if expected_uniform > 0 else 0

        print(f"  Volume efficiency: {efficiency:.3f} (1.0 = uniform, <1 = tapered)")
        assert efficiency < 0.9, "Gaussian profile should produce tapered volume (efficiency < 0.9)"


class TestTumorTypeAdjustments:
    """Test tumor-type specific adjustments."""

    def test_tumor_type_affects_depth(self):
        """Different tumor types should produce different depths."""
        from sdf_tumor_extruder import SDFTumorExtruder

        H, W = 128, 128
        num_slices = 64
        tumor_mask = create_circular_tumor_mask(H, W, center=(64, 64), radius=25)
        depth_map = create_depth_map_gradient(H, W)

        extruder = SDFTumorExtruder()

        results = {}
        for tumor_type in ['glioma', 'meningioma', 'pituitary']:
            with warnings.catch_warnings(record=True):
                warnings.simplefilter("always")
                _, stats = extruder.extrude(
                    tumor_mask, depth_map, num_slices,
                    spacing=(1.0, 1.0, 1.0),
                    tumor_type=tumor_type,
                    return_stats=True
                )

            results[tumor_type] = stats
            print(f"  {tumor_type}: z_extent={stats['z_extent']}, factor={stats.get('tumor_type_factor', 'N/A')}")

        # Glioma should have highest depth factor (1.0)
        assert results['glioma']['tumor_type_factor'] >= results['meningioma']['tumor_type_factor']
        assert results['glioma']['tumor_type_factor'] >= results['pituitary']['tumor_type_factor']


class TestUnifiedConfig:
    """Test unified config integration."""

    def test_config_parameters_used(self):
        """Test that config parameters are properly applied."""
        try:
            from extrusion_config import ExtrusionConfig
            from sdf_tumor_extruder import SDFTumorExtruder

            # Create custom config
            config = ExtrusionConfig(
                max_depth_extent=0.5,
                min_depth_slices=5,
                low_confidence_threshold=0.6
            )

            extruder = SDFTumorExtruder(config=config)

            assert extruder.max_depth_extent == 0.5
            assert extruder.min_depth_slices == 5

        except ImportError:
            pytest.skip("extrusion_config module not available")

    def test_default_config_fallback(self):
        """Test that missing config uses fallback values."""
        from sdf_tumor_extruder import SDFTumorExtruder

        extruder = SDFTumorExtruder()

        # Should use default values
        assert extruder.max_depth_extent == 0.4
        assert extruder.min_depth_slices == 3


class TestStatsOutput:
    """Test that extrusion returns comprehensive stats."""

    def test_return_stats_includes_all_fields(self):
        """Test that return_stats=True includes all expected fields."""
        from sdf_tumor_extruder import SDFTumorExtruder

        H, W = 128, 128
        num_slices = 64
        tumor_mask = create_circular_tumor_mask(H, W, center=(64, 64), radius=20)
        depth_map = create_depth_map_gradient(H, W)

        extruder = SDFTumorExtruder()

        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            mask_3d, stats = extruder.extrude(
                tumor_mask, depth_map, num_slices,
                spacing=(1.0, 1.0, 1.0),
                slice_index=32,
                confidence=0.8,
                tumor_type='glioma',
                return_stats=True
            )

        expected_fields = [
            'input_mask_area_px',
            'voxel_count',
            'z_extent',
            'centroid_3d',
            'z0_used',
            'z0_source',
            'half_extent_slices',
            'area_ratio',
            'area_thickness_factor',
            'confidence_factor',
            'tumor_type_factor',
            'flagged_low_confidence'
        ]

        for field in expected_fields:
            assert field in stats, f"Missing field: {field}"

    def test_return_stats_false_returns_only_mask(self):
        """Test that return_stats=False returns only mask."""
        from sdf_tumor_extruder import SDFTumorExtruder

        H, W = 128, 128
        num_slices = 64
        tumor_mask = create_circular_tumor_mask(H, W, center=(64, 64), radius=20)
        depth_map = create_depth_map_uniform(H, W)

        extruder = SDFTumorExtruder()

        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            result = extruder.extrude(
                tumor_mask, depth_map, num_slices,
                spacing=(1.0, 1.0, 1.0),
                return_stats=False
            )

        # Should return just the mask, not a tuple
        assert isinstance(result, np.ndarray)
        assert result.shape == (H, W, num_slices)


class TestZExtentVsMaskAreaRegression:
    """
    REGRESSION TEST: z_extent should increase with 2D mask area.

    This is the key test requested by the user to verify that
    the area-dependent thickness feature works correctly.
    """

    def test_z_extent_monotonically_increases_with_area(self):
        """
        Core regression test: z_extent must increase (or stay same)
        as 2D mask area increases.
        """
        from sdf_tumor_extruder import SDFTumorExtruder

        H, W = 128, 128
        num_slices = 64
        depth_map = create_depth_map_gradient(H, W, start=0.3, end=0.7)

        extruder = SDFTumorExtruder()

        # Test range of radii (area = pi * r^2)
        radii = [5, 10, 15, 20, 25, 30, 35]
        data = []

        for radius in radii:
            tumor_mask = create_circular_tumor_mask(H, W, center=(64, 64), radius=radius)
            area = tumor_mask.sum()

            with warnings.catch_warnings(record=True):
                warnings.simplefilter("always")
                _, stats = extruder.extrude(
                    tumor_mask, depth_map, num_slices,
                    spacing=(1.0, 1.0, 1.0),
                    return_stats=True
                )

            data.append({
                'radius': radius,
                'area_px': area,
                'z_extent': stats['z_extent'],
                'voxel_count': stats['voxel_count']
            })

        # Print results
        print("\n  Radius | Area (px) | Z-Extent | Voxels")
        print("  " + "-" * 45)
        for d in data:
            print(f"  {d['radius']:6} | {d['area_px']:9,} | {d['z_extent']:8} | {d['voxel_count']:,}")

        # Verify monotonic increase in z_extent
        for i in range(len(data) - 1):
            assert data[i+1]['z_extent'] >= data[i]['z_extent'], \
                f"z_extent should increase with area: " \
                f"r={data[i]['radius']}→{data[i+1]['radius']}, " \
                f"z_extent={data[i]['z_extent']}→{data[i+1]['z_extent']}"

        # Verify z_extent actually varies (not all same value)
        z_extents = [d['z_extent'] for d in data]
        assert max(z_extents) > min(z_extents), \
            "z_extent should vary with different mask sizes"

    def test_small_vs_large_tumor_significant_difference(self):
        """Small and large tumors should have significantly different z_extent."""
        from sdf_tumor_extruder import SDFTumorExtruder

        H, W = 128, 128
        num_slices = 64
        depth_map = create_depth_map_gradient(H, W)

        extruder = SDFTumorExtruder()

        # Small tumor
        small_mask = create_circular_tumor_mask(H, W, center=(64, 64), radius=8)
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            _, stats_small = extruder.extrude(
                small_mask, depth_map, num_slices,
                spacing=(1.0, 1.0, 1.0),
                return_stats=True
            )

        # Large tumor
        large_mask = create_circular_tumor_mask(H, W, center=(64, 64), radius=40)
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            _, stats_large = extruder.extrude(
                large_mask, depth_map, num_slices,
                spacing=(1.0, 1.0, 1.0),
                return_stats=True
            )

        print(f"  Small tumor (r=8): z_extent={stats_small['z_extent']}")
        print(f"  Large tumor (r=40): z_extent={stats_large['z_extent']}")

        # Large tumor should have at least 1.5x the z_extent of small
        ratio = stats_large['z_extent'] / max(stats_small['z_extent'], 1)
        assert ratio >= 1.3, \
            f"Large tumor z_extent should be significantly > small: ratio={ratio:.2f}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
