#!/usr/bin/env python3
"""
Test Suite for Per-Pixel Depth-Anchored Extrusion

Tests the Phase 2, Commit 1 changes:
1. Per-pixel depth creates z-shift: different depth values -> different z-positions
2. Uniform depth reduces to scalar mode: Dice=1.0 with scalar mode
3. Determinism: same inputs produce identical outputs

Usage:
    pytest tests/test_perpixel_depth_extrusion.py -v

Author: AutoScanAI Team
"""

import sys
from pathlib import Path
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def create_rectangular_tumor_mask(size: int = 64, x_range=(20, 44), y_range=(20, 44)) -> np.ndarray:
    """
    Create a rectangular tumor mask for testing.

    Args:
        size: Volume dimensions (size x size)
        x_range: (x_start, x_end) for tumor region
        y_range: (y_start, y_end) for tumor region

    Returns:
        Binary 2D mask
    """
    mask = np.zeros((size, size), dtype=bool)
    mask[y_range[0]:y_range[1], x_range[0]:x_range[1]] = True
    return mask


def create_linear_depth_gradient(size: int = 64, direction: str = "x") -> np.ndarray:
    """
    Create a linear depth gradient for testing per-pixel depth.

    Args:
        size: Image size
        direction: "x" for left-to-right gradient, "y" for top-to-bottom

    Returns:
        depth_map: Float array (size, size) in [0.2, 0.8]
    """
    if direction == "x":
        # Depth increases from left (0.2) to right (0.8)
        x = np.linspace(0.2, 0.8, size)
        depth_map = np.tile(x[None, :], (size, 1))
    else:
        # Depth increases from top (0.2) to bottom (0.8)
        y = np.linspace(0.2, 0.8, size)
        depth_map = np.tile(y[:, None], (1, size))

    return depth_map.astype(np.float32)


def create_uniform_depth_map(size: int = 64, depth_value: float = 0.5) -> np.ndarray:
    """
    Create a uniform depth map.

    Args:
        size: Image size
        depth_value: Constant depth value

    Returns:
        depth_map: Float array (size, size) with constant value
    """
    return np.full((size, size), depth_value, dtype=np.float32)


def compute_z_centroid_per_column(mask_3d: np.ndarray) -> np.ndarray:
    """
    Compute the z-centroid for each (x) column of the 3D mask.

    Returns the average z-position of True voxels for each x column,
    averaged over all y values.

    Args:
        mask_3d: 3D mask (H, W, D), boolean

    Returns:
        z_centroids: Array of z-centroids per x column, shape (W,)
                    NaN for columns with no True voxels.
    """
    H, W, D = mask_3d.shape
    z_centroids = np.zeros(W, dtype=np.float32)

    z_indices = np.arange(D)

    for x in range(W):
        # Get all voxels in this column (all y, this x, all z)
        column = mask_3d[:, x, :]  # Shape (H, D)

        if column.any():
            # Compute weighted average z position
            # Weight by number of True voxels at each z
            z_counts = column.sum(axis=0)  # Shape (D,)
            total_voxels = z_counts.sum()
            if total_voxels > 0:
                z_centroids[x] = (z_indices * z_counts).sum() / total_voxels
            else:
                z_centroids[x] = np.nan
        else:
            z_centroids[x] = np.nan

    return z_centroids


def compute_dice_coefficient(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """
    Compute Dice coefficient between two binary masks.

    Args:
        mask_a: First binary mask
        mask_b: Second binary mask

    Returns:
        Dice coefficient in [0, 1], 1.0 = identical
    """
    intersection = (mask_a & mask_b).sum()
    total = mask_a.sum() + mask_b.sum()

    if total == 0:
        return 1.0  # Both empty = identical

    return 2 * intersection / total


class TestPerPixelDepthExtrusion:
    """Test suite for per-pixel depth-anchored extrusion."""

    def test_perpixel_depth_creates_z_shift(self):
        """
        A synthetic tumor mask with a linear depth gradient must produce
        a 3D tumor whose centroid z varies across x (or y).

        With per-pixel depth:
        - Left side of tumor (low depth) -> lower z-centroid
        - Right side of tumor (high depth) -> higher z-centroid

        The z-centroid difference should be significant (> 3 slices).
        """
        from sdf_tumor_extruder import SDFTumorExtruder

        size = 64
        num_slices = 32

        # Create rectangular tumor in center
        tumor_2d = create_rectangular_tumor_mask(size=size, x_range=(16, 48), y_range=(24, 40))

        # Create linear depth gradient (left=0.2, right=0.8)
        depth_map = create_linear_depth_gradient(size=size, direction="x")

        # Extrude with per-pixel depth
        extruder = SDFTumorExtruder(use_perpixel_depth=True)
        mask_3d = extruder.extrude(
            tumor_mask_2d=tumor_2d,
            depth_map=depth_map,
            num_slices=num_slices
        )

        assert mask_3d.sum() > 0, "Mask should not be empty"

        # Compute z-centroid per column
        z_centroids = compute_z_centroid_per_column(mask_3d)

        # Get z-centroids at left and right edges of tumor (x=16 and x=47)
        left_centroids = z_centroids[16:24]  # Left quarter of tumor
        right_centroids = z_centroids[40:48]  # Right quarter of tumor

        # Filter out NaN
        left_valid = left_centroids[~np.isnan(left_centroids)]
        right_valid = right_centroids[~np.isnan(right_centroids)]

        assert len(left_valid) > 0, "Left side should have voxels"
        assert len(right_valid) > 0, "Right side should have voxels"

        left_mean_z = left_valid.mean()
        right_mean_z = right_valid.mean()

        # The right side (higher depth) should have higher z-centroid
        z_shift = right_mean_z - left_mean_z

        print(f"  Left z-centroid: {left_mean_z:.2f}")
        print(f"  Right z-centroid: {right_mean_z:.2f}")
        print(f"  Z-shift: {z_shift:.2f} slices")

        # Expect significant shift (> 3 slices for depth range 0.2->0.8)
        assert z_shift > 3.0, f"Z-shift should be > 3 slices, got {z_shift:.2f}"
        print("  PASS: Per-pixel depth creates expected z-shift")

    def test_perpixel_depth_reduces_to_scalar_when_depth_uniform(self):
        """
        With a uniform depth map, per-pixel mode should produce the same
        output as scalar mode (Dice coefficient = 1.0 or very close).

        This verifies backward compatibility: when depth doesn't vary,
        per-pixel and scalar modes are equivalent.
        """
        from sdf_tumor_extruder import SDFTumorExtruder

        size = 64
        num_slices = 32

        # Create tumor mask
        tumor_2d = create_rectangular_tumor_mask(size=size)

        # Create uniform depth map
        depth_map = create_uniform_depth_map(size=size, depth_value=0.5)

        # Extrude with scalar mode (default)
        extruder_scalar = SDFTumorExtruder(use_perpixel_depth=False)
        mask_scalar = extruder_scalar.extrude(
            tumor_mask_2d=tumor_2d,
            depth_map=depth_map,
            num_slices=num_slices
        )

        # Extrude with per-pixel mode
        extruder_perpixel = SDFTumorExtruder(use_perpixel_depth=True)
        mask_perpixel = extruder_perpixel.extrude(
            tumor_mask_2d=tumor_2d,
            depth_map=depth_map,
            num_slices=num_slices
        )

        # Compute Dice coefficient
        dice = compute_dice_coefficient(mask_scalar, mask_perpixel)

        print(f"  Scalar volume: {mask_scalar.sum()} voxels")
        print(f"  Per-pixel volume: {mask_perpixel.sum()} voxels")
        print(f"  Dice coefficient: {dice:.4f}")

        # With uniform depth, both modes should produce identical results
        # Allow tiny tolerance for floating point differences
        assert dice >= 0.99, f"Dice should be >= 0.99, got {dice:.4f}"
        print("  PASS: Uniform depth -> scalar and per-pixel modes equivalent")

    def test_determinism(self):
        """
        Same inputs must produce identical 3D masks across repeated calls.

        Tests both scalar and per-pixel modes for determinism.
        """
        from sdf_tumor_extruder import SDFTumorExtruder

        size = 64
        num_slices = 32

        tumor_2d = create_rectangular_tumor_mask(size=size)
        depth_map = create_linear_depth_gradient(size=size, direction="x")

        # Test scalar mode determinism
        extruder_scalar = SDFTumorExtruder(use_perpixel_depth=False)
        mask_scalar_1 = extruder_scalar.extrude(
            tumor_mask_2d=tumor_2d,
            depth_map=depth_map,
            num_slices=num_slices
        )
        mask_scalar_2 = extruder_scalar.extrude(
            tumor_mask_2d=tumor_2d,
            depth_map=depth_map,
            num_slices=num_slices
        )

        assert np.array_equal(mask_scalar_1, mask_scalar_2), \
            "Scalar mode should be deterministic"
        print("  Scalar mode: deterministic")

        # Test per-pixel mode determinism
        extruder_perpixel = SDFTumorExtruder(use_perpixel_depth=True)
        mask_perpixel_1 = extruder_perpixel.extrude(
            tumor_mask_2d=tumor_2d,
            depth_map=depth_map,
            num_slices=num_slices
        )
        mask_perpixel_2 = extruder_perpixel.extrude(
            tumor_mask_2d=tumor_2d,
            depth_map=depth_map,
            num_slices=num_slices
        )

        assert np.array_equal(mask_perpixel_1, mask_perpixel_2), \
            "Per-pixel mode should be deterministic"
        print("  Per-pixel mode: deterministic")
        print("  PASS: Both modes are deterministic")

    def test_perpixel_vs_scalar_different_with_gradient(self):
        """
        With a non-uniform depth map, per-pixel and scalar modes should
        produce different results.

        This confirms that per-pixel mode is actually doing something
        different when depth varies.
        """
        from sdf_tumor_extruder import SDFTumorExtruder

        size = 64
        num_slices = 32

        tumor_2d = create_rectangular_tumor_mask(size=size)
        depth_map = create_linear_depth_gradient(size=size, direction="x")

        # Scalar mode
        extruder_scalar = SDFTumorExtruder(use_perpixel_depth=False)
        mask_scalar = extruder_scalar.extrude(
            tumor_mask_2d=tumor_2d,
            depth_map=depth_map,
            num_slices=num_slices
        )

        # Per-pixel mode
        extruder_perpixel = SDFTumorExtruder(use_perpixel_depth=True)
        mask_perpixel = extruder_perpixel.extrude(
            tumor_mask_2d=tumor_2d,
            depth_map=depth_map,
            num_slices=num_slices
        )

        # Compute difference
        diff_voxels = (mask_scalar != mask_perpixel).sum()
        total_voxels = max(mask_scalar.sum(), mask_perpixel.sum())
        diff_fraction = diff_voxels / total_voxels if total_voxels > 0 else 0

        dice = compute_dice_coefficient(mask_scalar, mask_perpixel)

        print(f"  Scalar volume: {mask_scalar.sum()} voxels")
        print(f"  Per-pixel volume: {mask_perpixel.sum()} voxels")
        print(f"  Different voxels: {diff_voxels} ({100*diff_fraction:.1f}%)")
        print(f"  Dice: {dice:.4f}")

        # They should be meaningfully different (Dice < 0.95)
        assert dice < 0.95, f"Modes should differ with gradient depth, Dice={dice:.4f}"
        print("  PASS: Per-pixel and scalar modes produce different results with gradient")

    def test_perpixel_empty_mask_handling(self):
        """
        Empty 2D mask should produce empty 3D mask (same as scalar mode).
        """
        from sdf_tumor_extruder import SDFTumorExtruder

        size = 64
        num_slices = 32

        tumor_2d = np.zeros((size, size), dtype=bool)
        depth_map = create_linear_depth_gradient(size=size)

        extruder = SDFTumorExtruder(use_perpixel_depth=True)
        mask_3d = extruder.extrude(
            tumor_mask_2d=tumor_2d,
            depth_map=depth_map,
            num_slices=num_slices
        )

        assert mask_3d.sum() == 0, "Empty input should produce empty output"
        assert mask_3d.shape == (size, size, num_slices), f"Wrong shape: {mask_3d.shape}"
        print("  PASS: Empty mask handling correct")

    def test_perpixel_depth_parameter_override(self):
        """
        Test that the use_perpixel_depth parameter can be overridden at call time.
        """
        from sdf_tumor_extruder import SDFTumorExtruder

        size = 64
        num_slices = 32

        tumor_2d = create_rectangular_tumor_mask(size=size)
        depth_map = create_linear_depth_gradient(size=size)

        # Create extruder with scalar mode (default)
        extruder = SDFTumorExtruder(use_perpixel_depth=False)

        # Override at call time to use per-pixel
        mask_perpixel = extruder.extrude(
            tumor_mask_2d=tumor_2d,
            depth_map=depth_map,
            num_slices=num_slices,
            use_perpixel_depth=True  # Override
        )

        # Also call without override (should use scalar)
        mask_scalar = extruder.extrude(
            tumor_mask_2d=tumor_2d,
            depth_map=depth_map,
            num_slices=num_slices
            # No override, uses instance default (False)
        )

        # They should be different (since depth has gradient)
        dice = compute_dice_coefficient(mask_scalar, mask_perpixel)

        print(f"  Dice between override modes: {dice:.4f}")
        assert dice < 0.95, "Override should produce different result"
        print("  PASS: Parameter override works correctly")


def run_all_tests():
    """Run all tests and print summary."""
    print("\n" + "=" * 70)
    print("PER-PIXEL DEPTH EXTRUSION TEST SUITE")
    print("=" * 70)

    test_class = TestPerPixelDepthExtrusion
    total_passed = 0
    total_failed = 0

    print(f"\n{test_class.__name__}:")
    print("-" * 50)

    instance = test_class()
    methods = [m for m in dir(instance) if m.startswith('test_')]

    for method_name in methods:
        method = getattr(instance, method_name)
        try:
            method()
            print(f"  [PASS] {method_name}")
            total_passed += 1
        except AssertionError as e:
            print(f"  [FAIL] {method_name}: {e}")
            total_failed += 1
        except Exception as e:
            print(f"  [ERROR] {method_name}: {type(e).__name__}: {e}")
            total_failed += 1

    print("\n" + "=" * 70)
    print(f"SUMMARY: {total_passed} passed, {total_failed} failed")
    print("=" * 70)

    return total_failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
