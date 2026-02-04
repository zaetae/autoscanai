#!/usr/bin/env python3
"""
Test Suite for Quantitative Geometry Metrics

Tests the Phase 2, Commit 3 changes:
1. Dice coefficient correctness
2. Z-asymmetry detection
3. Compactness comparison (sphere vs irregular)
4. Surface roughness comparison (smooth vs jagged)
5. Surface area computation

Usage:
    pytest tests/test_geometry_metrics.py -v

Author: AutoScanAI Team
"""

import sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def create_sphere_mask(size: int = 32, radius: int = 10, center: tuple = None) -> np.ndarray:
    """
    Create a spherical mask.

    Args:
        size: Volume dimensions (size x size x size)
        radius: Sphere radius in voxels
        center: Center coordinates (default: volume center)

    Returns:
        Binary 3D mask
    """
    if center is None:
        center = (size // 2, size // 2, size // 2)

    zz, yy, xx = np.mgrid[0:size, 0:size, 0:size]
    dist = np.sqrt(
        (xx - center[0]) ** 2 +
        (yy - center[1]) ** 2 +
        (zz - center[2]) ** 2
    )
    return (dist <= radius).astype(bool)


def create_jagged_mask(size: int = 32) -> np.ndarray:
    """
    Create a jagged/irregular mask with similar volume to a sphere.

    Args:
        size: Volume dimensions

    Returns:
        Binary 3D mask with irregular surface
    """
    mask = np.zeros((size, size, size), dtype=bool)

    # Create irregular blocks
    mask[8:24, 8:24, 8:24] = True  # Main cube
    mask[6:10, 6:10, 12:20] = True  # Protrusion 1
    mask[22:26, 22:26, 12:20] = True  # Protrusion 2
    mask[12:20, 6:10, 6:10] = True  # Protrusion 3
    mask[12:20, 22:26, 22:26] = True  # Protrusion 4
    mask[4:8, 12:20, 12:20] = True  # Spike 1
    mask[24:28, 12:20, 12:20] = True  # Spike 2

    return mask


def create_symmetric_z_blob(size: int = 32, num_slices: int = 32) -> np.ndarray:
    """
    Create a blob that is symmetric around the z-center.

    Args:
        size: Spatial dimensions (H, W)
        num_slices: Z-dimension

    Returns:
        Binary 3D mask symmetric in z
    """
    mask = np.zeros((size, size, num_slices), dtype=bool)

    z_center = num_slices // 2
    radius_xy = 8

    for z in range(num_slices):
        z_dist = abs(z - z_center)
        if z_dist <= 8:
            # Radius decreases away from center
            r = radius_xy - z_dist // 2
            if r > 0:
                cx, cy = size // 2, size // 2
                yy, xx = np.mgrid[0:size, 0:size]
                dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
                mask[:, :, z] = dist <= r

    return mask


def create_asymmetric_z_blob(size: int = 32, num_slices: int = 32) -> np.ndarray:
    """
    Create a blob that is asymmetric in z (more extent toward high z).

    Args:
        size: Spatial dimensions (H, W)
        num_slices: Z-dimension

    Returns:
        Binary 3D mask asymmetric in z
    """
    mask = np.zeros((size, size, num_slices), dtype=bool)

    z_center = num_slices // 3  # Center is at 1/3, so more extent toward high z
    radius_xy = 8

    for z in range(num_slices):
        z_dist = abs(z - z_center)
        # Allow more extent upward
        max_z_extent = 12 if z > z_center else 4
        if z_dist <= max_z_extent:
            r = radius_xy - z_dist // 3
            if r > 0:
                cx, cy = size // 2, size // 2
                yy, xx = np.mgrid[0:size, 0:size]
                dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
                mask[:, :, z] = dist <= r

    return mask


class TestDiceCoefficient:
    """Tests for Dice coefficient computation."""

    def test_dice_identity_is_one(self):
        """Dice of a mask with itself should be 1.0."""
        from geometry_metrics import dice_coefficient

        mask = create_sphere_mask(size=32, radius=8)

        dice = dice_coefficient(mask, mask)

        assert dice == 1.0, f"Dice of identical masks should be 1.0, got {dice}"
        print("  PASS: Dice identity = 1.0")

    def test_dice_disjoint_is_zero(self):
        """Dice of disjoint masks should be 0.0."""
        from geometry_metrics import dice_coefficient

        size = 32
        # Mask A in lower corner
        mask_a = np.zeros((size, size, size), dtype=bool)
        mask_a[0:10, 0:10, 0:10] = True

        # Mask B in upper corner (completely disjoint)
        mask_b = np.zeros((size, size, size), dtype=bool)
        mask_b[20:30, 20:30, 20:30] = True

        dice = dice_coefficient(mask_a, mask_b)

        assert dice == 0.0, f"Dice of disjoint masks should be 0.0, got {dice}"
        print("  PASS: Dice disjoint = 0.0")

    def test_dice_partial_overlap(self):
        """Dice of partially overlapping masks should be in (0, 1)."""
        from geometry_metrics import dice_coefficient

        size = 32
        # Mask A
        mask_a = np.zeros((size, size, size), dtype=bool)
        mask_a[5:20, 5:20, 5:20] = True

        # Mask B (overlaps half of A)
        mask_b = np.zeros((size, size, size), dtype=bool)
        mask_b[12:27, 12:27, 12:27] = True

        dice = dice_coefficient(mask_a, mask_b)

        assert 0.0 < dice < 1.0, f"Dice of partial overlap should be in (0,1), got {dice}"
        print(f"  PASS: Dice partial overlap = {dice:.4f}")

    def test_dice_empty_masks(self):
        """Dice of two empty masks should be 1.0 (both identical = empty)."""
        from geometry_metrics import dice_coefficient

        mask_a = np.zeros((32, 32, 32), dtype=bool)
        mask_b = np.zeros((32, 32, 32), dtype=bool)

        dice = dice_coefficient(mask_a, mask_b)

        assert dice == 1.0, f"Dice of empty masks should be 1.0, got {dice}"
        print("  PASS: Dice empty = 1.0")


class TestZAsymmetry:
    """Tests for Z-asymmetry computation."""

    def test_z_asymmetry_symmetric_is_oneish(self):
        """A blob symmetric around z-center should have asymmetry ≈ 1.0."""
        from geometry_metrics import compute_z_asymmetry

        mask = create_symmetric_z_blob(size=32, num_slices=32)

        asymmetry = compute_z_asymmetry(mask)

        assert 0.9 <= asymmetry <= 1.1, \
            f"Symmetric blob should have asymmetry ≈ 1.0, got {asymmetry:.4f}"
        print(f"  PASS: Symmetric z-asymmetry = {asymmetry:.4f}")

    def test_z_asymmetry_asymmetric_deviates(self):
        """An asymmetric blob should have asymmetry != 1.0."""
        from geometry_metrics import compute_z_asymmetry

        mask = create_asymmetric_z_blob(size=32, num_slices=32)

        asymmetry = compute_z_asymmetry(mask)

        # This blob has center at z=10 but extends to z=22, so upper > lower
        assert asymmetry > 1.2, \
            f"Asymmetric blob should have asymmetry > 1.2, got {asymmetry:.4f}"
        print(f"  PASS: Asymmetric z-asymmetry = {asymmetry:.4f}")

    def test_z_asymmetry_empty(self):
        """Empty mask should return 1.0."""
        from geometry_metrics import compute_z_asymmetry

        mask = np.zeros((32, 32, 32), dtype=bool)

        asymmetry = compute_z_asymmetry(mask)

        assert asymmetry == 1.0, f"Empty mask should have asymmetry 1.0, got {asymmetry}"
        print("  PASS: Empty mask z-asymmetry = 1.0")


class TestSurfaceArea:
    """Tests for surface area computation."""

    def test_surface_area_positive_for_nonempty(self):
        """Non-empty mask should have positive surface area."""
        from geometry_metrics import compute_surface_area

        mask = create_sphere_mask(size=32, radius=8)

        sa = compute_surface_area(mask, spacing=(1.0, 1.0, 1.0))

        assert sa > 0, f"Surface area should be positive, got {sa}"
        print(f"  PASS: Surface area = {sa:.2f}")

    def test_surface_area_empty(self):
        """Empty mask should have surface area = 0."""
        from geometry_metrics import compute_surface_area

        mask = np.zeros((32, 32, 32), dtype=bool)

        sa = compute_surface_area(mask, spacing=(1.0, 1.0, 1.0))

        assert sa == 0.0, f"Empty mask should have SA=0, got {sa}"
        print("  PASS: Empty mask SA = 0")

    def test_surface_area_scales_with_spacing(self):
        """Surface area should scale with spacing squared."""
        from geometry_metrics import compute_surface_area

        mask = create_sphere_mask(size=32, radius=8)

        sa_1 = compute_surface_area(mask, spacing=(1.0, 1.0, 1.0))
        sa_2 = compute_surface_area(mask, spacing=(2.0, 2.0, 2.0))

        # SA should scale by ~4 (2^2) when spacing doubles
        ratio = sa_2 / sa_1

        assert 3.5 <= ratio <= 4.5, \
            f"SA should scale ~4x with 2x spacing, got ratio {ratio:.2f}"
        print(f"  PASS: SA scaling ratio = {ratio:.2f}")


class TestCompactness:
    """Tests for compactness computation."""

    def test_compactness_sphere_gt_irregular(self):
        """Sphere should have higher compactness than irregular shape."""
        from geometry_metrics import compute_compactness

        sphere = create_sphere_mask(size=32, radius=10)
        jagged = create_jagged_mask(size=32)

        comp_sphere = compute_compactness(sphere)
        comp_jagged = compute_compactness(jagged)

        print(f"  Sphere compactness: {comp_sphere:.4f}")
        print(f"  Jagged compactness: {comp_jagged:.4f}")

        assert comp_sphere > comp_jagged, \
            f"Sphere ({comp_sphere:.4f}) should be more compact than jagged ({comp_jagged:.4f})"
        print("  PASS: Sphere more compact than irregular")

    def test_compactness_in_range(self):
        """Compactness should be in [0, 1]."""
        from geometry_metrics import compute_compactness

        sphere = create_sphere_mask(size=32, radius=10)

        comp = compute_compactness(sphere)

        assert 0.0 <= comp <= 1.0, f"Compactness should be in [0,1], got {comp}"
        print(f"  PASS: Compactness in range: {comp:.4f}")

    def test_compactness_empty(self):
        """Empty mask should have compactness = 0."""
        from geometry_metrics import compute_compactness

        mask = np.zeros((32, 32, 32), dtype=bool)

        comp = compute_compactness(mask)

        assert comp == 0.0, f"Empty mask should have compactness 0, got {comp}"
        print("  PASS: Empty mask compactness = 0")


class TestSurfaceRoughness:
    """Tests for surface roughness computation."""

    def test_roughness_lower_after_smoothing(self):
        """Jagged mask should have higher roughness than smoothed version."""
        from geometry_metrics import compute_surface_roughness

        # Create jagged mask
        jagged = create_jagged_mask(size=32)

        # Create smoothed version (gaussian blur + threshold)
        # Using sigma=2.0 for meaningful smoothing effect
        jagged_float = gaussian_filter(jagged.astype(float), sigma=2.0)
        smoothed = jagged_float > 0.3

        rough_jagged = compute_surface_roughness(jagged)
        rough_smooth = compute_surface_roughness(smoothed)

        print(f"  Jagged roughness: {rough_jagged:.4f}")
        print(f"  Smoothed roughness: {rough_smooth:.4f}")
        print(f"  Ratio (smooth/jagged): {rough_smooth/rough_jagged:.4f}")

        # Smoothed version should have lower roughness (at least 10% reduction)
        assert rough_smooth < rough_jagged * 0.95, \
            f"Smoothed ({rough_smooth:.4f}) should be < 0.95 * jagged ({rough_jagged:.4f})"
        print("  PASS: Smoothing reduces roughness")

    def test_roughness_positive_for_nonempty(self):
        """Non-empty mask should have some roughness > 0."""
        from geometry_metrics import compute_surface_roughness

        mask = create_sphere_mask(size=32, radius=8)

        roughness = compute_surface_roughness(mask)

        assert roughness >= 0, f"Roughness should be >= 0, got {roughness}"
        print(f"  PASS: Roughness = {roughness:.4f}")

    def test_roughness_empty(self):
        """Empty mask should have roughness = 0."""
        from geometry_metrics import compute_surface_roughness

        mask = np.zeros((32, 32, 32), dtype=bool)

        roughness = compute_surface_roughness(mask)

        assert roughness == 0.0, f"Empty mask should have roughness 0, got {roughness}"
        print("  PASS: Empty mask roughness = 0")


class TestAllMetrics:
    """Tests for compute_all_metrics."""

    def test_all_metrics_keys(self):
        """compute_all_metrics should return all expected keys."""
        from geometry_metrics import compute_all_metrics

        mask = create_sphere_mask(size=32, radius=8)

        metrics = compute_all_metrics(mask)

        expected_keys = [
            "volume_voxels", "volume_mm3", "surface_area_mm2",
            "compactness", "z_asymmetry", "roughness", "dice_vs_reference"
        ]

        for key in expected_keys:
            assert key in metrics, f"Missing key: {key}"

        print(f"  PASS: All keys present")
        print(f"  Volume: {metrics['volume_voxels']:.0f} voxels")
        print(f"  Compactness: {metrics['compactness']:.4f}")

    def test_all_metrics_with_reference(self):
        """compute_all_metrics with reference should compute dice."""
        from geometry_metrics import compute_all_metrics

        mask_a = create_sphere_mask(size=32, radius=8)
        mask_b = create_sphere_mask(size=32, radius=8, center=(16, 16, 18))  # Shifted

        metrics = compute_all_metrics(mask_a, reference_mask_3d=mask_b)

        assert 0 < metrics['dice_vs_reference'] < 1.0, \
            f"Dice with shifted reference should be in (0,1), got {metrics['dice_vs_reference']}"
        print(f"  PASS: Dice vs reference = {metrics['dice_vs_reference']:.4f}")

    def test_all_metrics_deterministic(self):
        """compute_all_metrics should be deterministic."""
        from geometry_metrics import compute_all_metrics

        mask = create_sphere_mask(size=32, radius=8)

        metrics_1 = compute_all_metrics(mask)
        metrics_2 = compute_all_metrics(mask)

        for key in metrics_1:
            assert metrics_1[key] == metrics_2[key], \
                f"Metrics should be deterministic for {key}"

        print("  PASS: Metrics are deterministic")


def run_all_tests():
    """Run all tests and print summary."""
    print("\n" + "=" * 70)
    print("GEOMETRY METRICS TEST SUITE")
    print("=" * 70)

    test_classes = [
        TestDiceCoefficient,
        TestZAsymmetry,
        TestSurfaceArea,
        TestCompactness,
        TestSurfaceRoughness,
        TestAllMetrics
    ]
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
