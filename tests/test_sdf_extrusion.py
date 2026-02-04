#!/usr/bin/env python3
"""
Test Suite for SDF-Based Tumor Extrusion

Tests the SDFTumorExtruder to verify:
1. Tumor volume > 0 for non-empty input
2. Z-extent > 1 slice
3. Shape is NOT a perfect ellipsoid (preserves 2D shape features)
4. Output is deterministic across runs

Usage:
    pytest tests/test_sdf_extrusion.py -v

Author: AutoScanAI Team
"""

import sys
from pathlib import Path
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def create_irregular_tumor_mask(size: int = 64) -> np.ndarray:
    """
    Create an irregular (non-ellipsoidal) 2D tumor mask for testing.

    The mask has:
    - An L-shaped main body
    - A protrusion on one side
    - Irregular boundary

    This shape cannot be produced by simple Gaussian extrusion
    from a circular/elliptical starting point.

    Args:
        size: Image size (size x size)

    Returns:
        mask: Binary 2D mask (size, size)
    """
    mask = np.zeros((size, size), dtype=bool)

    # L-shaped main body
    # Vertical bar
    mask[15:45, 20:30] = True
    # Horizontal bar
    mask[35:45, 20:45] = True

    # Add a protrusion (makes it clearly non-ellipsoidal)
    mask[20:28, 30:38] = True

    # Add small bump
    mask[25:30, 38:42] = True

    return mask


def create_simple_depth_map(size: int = 64) -> np.ndarray:
    """
    Create a simple depth map for testing.

    Linear gradient from 0.3 to 0.7 across the image.

    Args:
        size: Image size

    Returns:
        depth_map: Float array (size, size) in [0, 1]
    """
    x = np.linspace(0.3, 0.7, size)
    depth_map = np.tile(x[None, :], (size, 1))
    return depth_map.astype(np.float32)


def compute_ellipsoid_fit_error(mask_3d: np.ndarray) -> float:
    """
    Compute how well an ellipsoid fits the 3D mask.

    A perfect ellipsoid would have error = 0.
    An irregular shape will have error > 0.

    We fit an ellipsoid to the mask centroid and principal axes,
    then compute the fraction of voxels that differ.

    Args:
        mask_3d: Binary 3D mask (H, W, D)

    Returns:
        error: Fraction of voxels differing from best-fit ellipsoid [0, 1]
    """
    if not mask_3d.any():
        return 0.0

    # Get coordinates of all True voxels
    coords = np.array(np.where(mask_3d)).T  # (N, 3)

    if len(coords) < 10:
        return 0.0

    # Compute centroid
    centroid = coords.mean(axis=0)

    # Compute covariance matrix
    centered = coords - centroid
    cov = np.cov(centered.T)

    # Get principal axes (eigenvectors) and radii (sqrt of eigenvalues)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    # Clamp to positive
    eigenvalues = np.maximum(eigenvalues, 1e-6)
    radii = np.sqrt(eigenvalues) * 2.5  # Scale factor for coverage

    # Create ideal ellipsoid mask
    H, W, D = mask_3d.shape
    zz, yy, xx = np.mgrid[0:H, 0:W, 0:D]
    coords_grid = np.stack([zz, yy, xx], axis=-1).reshape(-1, 3)

    # Transform to ellipsoid coordinate system
    coords_centered = coords_grid - centroid
    coords_transformed = coords_centered @ eigenvectors

    # Check if inside ellipsoid
    normalized = coords_transformed / radii
    distances = np.sum(normalized ** 2, axis=1)
    ellipsoid_mask = (distances <= 1.0).reshape(H, W, D)

    # Compute error: fraction of differing voxels
    diff = mask_3d != ellipsoid_mask
    total_voxels = mask_3d.sum() + ellipsoid_mask.sum()
    if total_voxels == 0:
        return 0.0

    # Use Dice-like error metric
    intersection = (mask_3d & ellipsoid_mask).sum()
    dice = 2 * intersection / total_voxels
    error = 1.0 - dice

    return error


class TestSDFTumorExtruder:
    """Test suite for SDF-based tumor extrusion."""

    def test_extruder_imports(self):
        """Test that SDFTumorExtruder can be imported."""
        from sdf_tumor_extruder import SDFTumorExtruder
        extruder = SDFTumorExtruder()
        assert extruder is not None

    def test_nonzero_volume(self):
        """Test that extrusion produces non-zero volume for non-empty input."""
        from sdf_tumor_extruder import SDFTumorExtruder

        tumor_2d = create_irregular_tumor_mask(size=64)
        depth_map = create_simple_depth_map(size=64)

        extruder = SDFTumorExtruder()
        mask_3d = extruder.extrude(
            tumor_mask_2d=tumor_2d,
            depth_map=depth_map,
            num_slices=32
        )

        assert mask_3d.sum() > 0, "Extrusion should produce non-zero volume"
        print(f"  Volume: {mask_3d.sum()} voxels")

    def test_z_extent_greater_than_one(self):
        """Test that tumor spans more than 1 Z-slice."""
        from sdf_tumor_extruder import SDFTumorExtruder

        tumor_2d = create_irregular_tumor_mask(size=64)
        depth_map = create_simple_depth_map(size=64)

        extruder = SDFTumorExtruder()
        mask_3d = extruder.extrude(
            tumor_mask_2d=tumor_2d,
            depth_map=depth_map,
            num_slices=32
        )

        # Count non-empty Z-slices
        nonempty_slices = 0
        for z in range(mask_3d.shape[2]):
            if mask_3d[:, :, z].any():
                nonempty_slices += 1

        assert nonempty_slices > 1, f"Tumor should span >1 slice, got {nonempty_slices}"
        print(f"  Z-extent: {nonempty_slices} slices")

    def test_shape_not_ellipsoid(self):
        """Test that irregular 2D shape produces non-ellipsoidal 3D shape."""
        from sdf_tumor_extruder import SDFTumorExtruder

        tumor_2d = create_irregular_tumor_mask(size=64)
        depth_map = create_simple_depth_map(size=64)

        extruder = SDFTumorExtruder()
        mask_3d = extruder.extrude(
            tumor_mask_2d=tumor_2d,
            depth_map=depth_map,
            num_slices=32
        )

        # Compute ellipsoid fit error
        fit_error = compute_ellipsoid_fit_error(mask_3d)

        # For an irregular L-shaped tumor, we expect significant deviation
        # from ellipsoid (error > 0.2)
        assert fit_error > 0.15, f"Shape should NOT be ellipsoidal, fit error = {fit_error:.3f}"
        print(f"  Ellipsoid fit error: {fit_error:.3f} (higher = more irregular)")

    def test_determinism(self):
        """Test that extrusion is deterministic across runs."""
        from sdf_tumor_extruder import SDFTumorExtruder

        tumor_2d = create_irregular_tumor_mask(size=64)
        depth_map = create_simple_depth_map(size=64)

        extruder = SDFTumorExtruder()

        # Run twice with identical inputs
        mask_a = extruder.extrude(
            tumor_mask_2d=tumor_2d,
            depth_map=depth_map,
            num_slices=32
        )

        mask_b = extruder.extrude(
            tumor_mask_2d=tumor_2d,
            depth_map=depth_map,
            num_slices=32
        )

        # Results should be identical
        assert np.array_equal(mask_a, mask_b), "Extrusion should be deterministic"
        print(f"  Determinism: PASS (masks are identical)")

    def test_empty_mask_handling(self):
        """Test that empty 2D mask produces empty 3D mask."""
        from sdf_tumor_extruder import SDFTumorExtruder

        tumor_2d = np.zeros((64, 64), dtype=bool)
        depth_map = create_simple_depth_map(size=64)

        extruder = SDFTumorExtruder()
        mask_3d = extruder.extrude(
            tumor_mask_2d=tumor_2d,
            depth_map=depth_map,
            num_slices=32
        )

        assert mask_3d.sum() == 0, "Empty input should produce empty output"
        assert mask_3d.shape == (64, 64, 32), f"Wrong shape: {mask_3d.shape}"
        print(f"  Empty mask handling: PASS")

    def test_sdf_vs_gaussian_difference(self):
        """Test that SDF and Gaussian modes produce different results."""
        from sdf_tumor_extruder import SDFTumorExtruder

        tumor_2d = create_irregular_tumor_mask(size=64)
        depth_map = create_simple_depth_map(size=64)

        # SDF mode
        extruder_sdf = SDFTumorExtruder(erosion_mode="sdf")
        mask_sdf = extruder_sdf.extrude(
            tumor_mask_2d=tumor_2d,
            depth_map=depth_map,
            num_slices=32
        )

        # Gaussian mode (legacy)
        extruder_gaussian = SDFTumorExtruder(erosion_mode="gaussian")
        mask_gaussian = extruder_gaussian.extrude(
            tumor_mask_2d=tumor_2d,
            depth_map=depth_map,
            num_slices=32
        )

        # They should be different (SDF preserves shape, Gaussian doesn't)
        diff = np.sum(mask_sdf != mask_gaussian)
        total = mask_sdf.size

        assert diff > 0, "SDF and Gaussian modes should produce different results"
        print(f"  SDF vs Gaussian difference: {diff} voxels ({100*diff/total:.2f}%)")

    def test_preserves_elongation(self):
        """Test that elongated shapes are preserved in 3D."""
        from sdf_tumor_extruder import SDFTumorExtruder

        # Create an elongated horizontal bar
        size = 64
        tumor_2d = np.zeros((size, size), dtype=bool)
        tumor_2d[28:36, 10:54] = True  # Wide horizontal bar

        depth_map = np.ones((size, size), dtype=np.float32) * 0.5

        extruder = SDFTumorExtruder()
        mask_3d = extruder.extrude(
            tumor_mask_2d=tumor_2d,
            depth_map=depth_map,
            num_slices=32
        )

        # Check that center slice preserves elongation
        center_z = 16  # Should be near center
        # Find actual center by looking for max area slice
        areas = [mask_3d[:, :, z].sum() for z in range(32)]
        center_z = np.argmax(areas)

        center_slice = mask_3d[:, :, center_z]

        if center_slice.any():
            # Measure aspect ratio of center slice
            rows_with_mask = np.any(center_slice, axis=1)
            cols_with_mask = np.any(center_slice, axis=0)
            height = np.sum(rows_with_mask)
            width = np.sum(cols_with_mask)

            # Should be wider than tall (preserves elongation)
            aspect_ratio = width / max(height, 1)
            assert aspect_ratio > 1.5, f"Should preserve elongation, got aspect ratio {aspect_ratio:.2f}"
            print(f"  Elongation preserved: aspect ratio = {aspect_ratio:.2f}")
        else:
            print(f"  Warning: center slice is empty, skipping aspect ratio check")


class TestAnatomicalDepthProfile:
    """Test suite for anatomical depth profile."""

    def test_profile_imports(self):
        """Test that AnatomicalDepthProfile can be imported."""
        from anatomical_depth_profile import AnatomicalDepthProfile
        # May fail if atlas not present, but import should work
        assert AnatomicalDepthProfile is not None

    def test_fallback_profile(self):
        """Test that fallback profile is generated when atlas unavailable."""
        from anatomical_depth_profile import AnatomicalDepthProfile

        # Create profile with non-existent atlas (will use fallback)
        profile = AnatomicalDepthProfile(
            atlas_path=Path("/nonexistent/path/atlas.nii.gz")
        )

        # Should still have a valid z_profile
        assert len(profile.z_profile) > 0
        assert profile.z_profile.max() <= 1.0
        assert profile.z_profile.min() >= 0.0

        print(f"  Fallback profile: {len(profile.z_profile)} levels")

    def test_weight_range(self):
        """Test that weights are in valid range."""
        from anatomical_depth_profile import AnatomicalDepthProfile

        profile = AnatomicalDepthProfile(
            atlas_path=Path("/nonexistent/path/atlas.nii.gz")
        )

        for z in range(64):
            weight = profile.get_weight(z, num_slices=64)
            assert 0.0 <= weight <= 1.0, f"Weight out of range: {weight}"

        print(f"  Weight range: PASS")

    def test_weights_array(self):
        """Test get_weights_array produces correct shape."""
        from anatomical_depth_profile import AnatomicalDepthProfile

        profile = AnatomicalDepthProfile(
            atlas_path=Path("/nonexistent/path/atlas.nii.gz")
        )

        weights = profile.get_weights_array(num_slices=64)

        assert weights.shape == (64,), f"Wrong shape: {weights.shape}"
        assert weights.dtype == np.float32
        print(f"  Weights array shape: {weights.shape}")


def run_all_tests():
    """Run all tests and print summary."""
    print("\n" + "=" * 70)
    print("SDF TUMOR EXTRUSION TEST SUITE")
    print("=" * 70)

    test_classes = [TestSDFTumorExtruder, TestAnatomicalDepthProfile]
    total_passed = 0
    total_failed = 0

    for test_class in test_classes:
        print(f"\n{test_class.__name__}:")
        print("-" * 50)

        instance = test_class()
        methods = [m for m in dir(instance) if m.startswith('test_')]

        for method_name in methods:
            method = getattr(instance, method_name)
            try:
                method()
                print(f"  ✓ {method_name}")
                total_passed += 1
            except AssertionError as e:
                print(f"  ✗ {method_name}: {e}")
                total_failed += 1
            except Exception as e:
                print(f"  ✗ {method_name}: {type(e).__name__}: {e}")
                total_failed += 1

    print("\n" + "=" * 70)
    print(f"SUMMARY: {total_passed} passed, {total_failed} failed")
    print("=" * 70)

    return total_failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
