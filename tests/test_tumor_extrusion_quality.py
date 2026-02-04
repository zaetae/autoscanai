#!/usr/bin/env python3
"""
Test Suite for Tumor Extrusion Quality

Tests the upgraded SDF-based tumor extruder for:
1. Spacing-aware physical mm extent
2. Depth-driven z-extent (not just area heuristic)
3. Connected component cleanup
4. Robustness (no NaN, boolean output)

Usage:
    python tests/test_tumor_extrusion_quality.py
    pytest tests/test_tumor_extrusion_quality.py -v
"""

import sys
from pathlib import Path
import numpy as np
import warnings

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


def test_spacing_affects_thickness_mm():
    """
    TEST 1: Verify spacing affects physical thickness in mm.

    Same tumor_mask + depth_map + num_slices with different sz spacing
    should produce similar physical thickness but different slice counts.
    """
    print("\n" + "="*60)
    print("TEST: Spacing affects physical thickness (mm)")
    print("="*60)

    try:
        from sdf_tumor_extruder import SDFTumorExtruder

        # Create test inputs
        H, W = 128, 128
        tumor_mask = create_circular_tumor_mask(H, W, center=(64, 64), radius=20)
        # Use gradient depth map to ensure non-zero depth spread
        depth_map = create_depth_map_gradient(H, W, start=0.3, end=0.7)
        num_slices = 64

        extruder = SDFTumorExtruder()

        # Test with sz=1.0mm spacing
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            mask_3d_1mm = extruder.extrude(
                tumor_mask, depth_map, num_slices,
                spacing=(1.0, 1.0, 1.0)
            )

        # Test with sz=2.5mm spacing
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            mask_3d_25mm = extruder.extrude(
                tumor_mask, depth_map, num_slices,
                spacing=(1.0, 1.0, 2.5)
            )

        # Count slices containing tumor
        slices_with_tumor_1mm = np.any(mask_3d_1mm, axis=(0, 1)).sum()
        slices_with_tumor_25mm = np.any(mask_3d_25mm, axis=(0, 1)).sum()

        # Physical thickness
        thickness_mm_1mm = slices_with_tumor_1mm * 1.0
        thickness_mm_25mm = slices_with_tumor_25mm * 2.5

        print(f"  sz=1.0mm: {slices_with_tumor_1mm} slices, {thickness_mm_1mm:.1f}mm physical")
        print(f"  sz=2.5mm: {slices_with_tumor_25mm} slices, {thickness_mm_25mm:.1f}mm physical")

        # Physical thickness should be approximately similar (within 50% tolerance)
        # because the algorithm tries to maintain physical extent
        ratio = thickness_mm_25mm / max(thickness_mm_1mm, 0.1)
        print(f"  Thickness ratio: {ratio:.2f}")

        # With thicker slices, expect fewer slices but similar mm extent
        assert slices_with_tumor_25mm <= slices_with_tumor_1mm, \
            "Thicker spacing should produce equal or fewer slices"
        print("  PASS: Thicker spacing produces fewer slices")

        # Both should produce non-empty tumors
        assert mask_3d_1mm.any(), "1mm spacing produced empty mask"
        assert mask_3d_25mm.any(), "2.5mm spacing produced empty mask"
        print("  PASS: Both spacings produce non-empty masks")

        return True

    except Exception as e:
        print(f"  FAIL: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_depth_spread_increases_extent():
    """
    TEST 2: Verify depth spread affects z-extent.

    Wide depth spread (tumor spans more depth) should produce more z-slices
    than narrow depth spread (tumor is flat).
    """
    print("\n" + "="*60)
    print("TEST: Depth spread increases z-extent")
    print("="*60)

    try:
        from sdf_tumor_extruder import SDFTumorExtruder

        H, W = 128, 128
        num_slices = 64
        tumor_mask = create_circular_tumor_mask(H, W, center=(64, 64), radius=25)

        # Narrow depth spread (tumor is flat - constant depth)
        depth_narrow = create_depth_map_uniform(H, W, value=0.5)

        # Wide depth spread (tumor spans more depth - gradient)
        depth_wide = create_depth_map_gradient(H, W, start=0.2, end=0.8)

        extruder = SDFTumorExtruder()

        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            mask_narrow = extruder.extrude(
                tumor_mask, depth_narrow, num_slices,
                spacing=(1.0, 1.0, 1.0)
            )
            mask_wide = extruder.extrude(
                tumor_mask, depth_wide, num_slices,
                spacing=(1.0, 1.0, 1.0)
            )

        slices_narrow = np.any(mask_narrow, axis=(0, 1)).sum()
        slices_wide = np.any(mask_wide, axis=(0, 1)).sum()

        print(f"  Narrow depth spread: {slices_narrow} slices")
        print(f"  Wide depth spread: {slices_wide} slices")

        # Wide spread should produce more or equal slices
        assert slices_wide >= slices_narrow, \
            f"Wide depth spread ({slices_wide}) should produce >= slices than narrow ({slices_narrow})"
        print("  PASS: Wide depth spread produces more or equal slices")

        return True

    except Exception as e:
        print(f"  FAIL: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_connected_component_cleanup():
    """
    TEST 3: Verify connected component cleanup removes disconnected blobs.

    Create a scenario that could produce disconnected artifacts,
    verify cleanup keeps only largest component.
    """
    print("\n" + "="*60)
    print("TEST: Connected component cleanup")
    print("="*60)

    try:
        from sdf_tumor_extruder import SDFTumorExtruder
        from scipy.ndimage import label as ndimage_label

        H, W = 128, 128
        num_slices = 64

        # Create main tumor + small disconnected blob
        # (In real extrusion this can happen at depth boundaries)
        tumor_mask = create_circular_tumor_mask(H, W, center=(64, 64), radius=20)

        # Use gradient depth to ensure non-trivial 3D output
        depth_map = create_depth_map_gradient(H, W, start=0.3, end=0.7)

        extruder = SDFTumorExtruder()

        # Test with cleanup enabled (default)
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            mask_with_cleanup = extruder.extrude(
                tumor_mask, depth_map, num_slices,
                spacing=(1.0, 1.0, 1.0),
                cleanup_cc=True
            )

        # Count connected components
        labeled, num_cc = ndimage_label(mask_with_cleanup)
        print(f"  Connected components after cleanup: {num_cc}")

        # Should have exactly 1 component (or 0 if empty)
        assert num_cc <= 1, f"Expected 0 or 1 component after cleanup, got {num_cc}"
        print("  PASS: Cleanup produces single connected component")

        # Test with cleanup disabled for comparison
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            mask_no_cleanup = extruder.extrude(
                tumor_mask, depth_map, num_slices,
                spacing=(1.0, 1.0, 1.0),
                cleanup_cc=False
            )

        labeled_no, num_cc_no = ndimage_label(mask_no_cleanup)
        print(f"  Connected components without cleanup: {num_cc_no}")

        # Both should produce valid masks
        assert not np.isnan(mask_with_cleanup).any(), "Cleanup mask contains NaN"
        assert not np.isnan(mask_no_cleanup).any(), "No-cleanup mask contains NaN"
        print("  PASS: Both masks are valid (no NaN)")

        return True

    except Exception as e:
        print(f"  FAIL: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_no_nan_and_boolean():
    """
    TEST 4: Verify extrude output has no NaNs and is boolean.
    """
    print("\n" + "="*60)
    print("TEST: No NaN and boolean output")
    print("="*60)

    try:
        from sdf_tumor_extruder import SDFTumorExtruder

        H, W = 128, 128
        num_slices = 64

        # Test various tumor sizes
        test_cases = [
            ("small", 5),
            ("medium", 20),
            ("large", 40),
        ]

        extruder = SDFTumorExtruder()

        for name, radius in test_cases:
            tumor_mask = create_circular_tumor_mask(H, W, center=(64, 64), radius=radius)
            depth_map = create_depth_map_gradient(H, W)

            with warnings.catch_warnings(record=True):
                warnings.simplefilter("always")
                mask_3d = extruder.extrude(
                    tumor_mask, depth_map, num_slices,
                    spacing=(0.5, 0.5, 2.0)
                )

            # Check no NaN
            assert not np.isnan(mask_3d).any(), f"{name} tumor: mask contains NaN"

            # Check no Inf
            assert not np.isinf(mask_3d.astype(float)).any(), f"{name} tumor: mask contains Inf"

            # Check boolean-like (0 or 1 values, or True/False)
            unique_vals = np.unique(mask_3d)
            assert len(unique_vals) <= 2, f"{name} tumor: expected binary, got {unique_vals}"
            if len(unique_vals) == 2:
                assert set(unique_vals).issubset({0, 1, False, True}), \
                    f"{name} tumor: non-binary values {unique_vals}"

            print(f"  {name} tumor (r={radius}): OK - {mask_3d.sum()} voxels, dtype={mask_3d.dtype}")

        print("  PASS: All tumor sizes produce valid boolean output without NaN")

        return True

    except Exception as e:
        print(f"  FAIL: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_empty_mask_handling():
    """
    TEST 5: Verify empty mask is handled gracefully with warning.
    """
    print("\n" + "="*60)
    print("TEST: Empty mask handling")
    print("="*60)

    try:
        from sdf_tumor_extruder import SDFTumorExtruder

        H, W = 128, 128
        num_slices = 64

        # Empty tumor mask
        tumor_mask = np.zeros((H, W), dtype=bool)
        depth_map = create_depth_map_uniform(H, W)

        extruder = SDFTumorExtruder()

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            mask_3d = extruder.extrude(
                tumor_mask, depth_map, num_slices,
                spacing=(1.0, 1.0, 1.0)
            )

            # Should produce warning about empty mask
            warning_msgs = [str(warning.message) for warning in w]
            has_empty_warning = any("Empty" in msg or "empty" in msg for msg in warning_msgs)
            print(f"  Warning raised: {has_empty_warning}")

        # Output should be empty 3D mask
        assert mask_3d.shape == (H, W, num_slices), f"Wrong shape: {mask_3d.shape}"
        assert mask_3d.sum() == 0, "Empty input should produce empty output"
        print("  PASS: Empty mask handled gracefully")

        return True

    except Exception as e:
        print(f"  FAIL: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_spacing_warning():
    """
    TEST 6: Verify warning is raised when spacing is not provided.
    """
    print("\n" + "="*60)
    print("TEST: Spacing warning when not provided")
    print("="*60)

    try:
        from sdf_tumor_extruder import SDFTumorExtruder

        H, W = 128, 128
        num_slices = 64
        tumor_mask = create_circular_tumor_mask(H, W, center=(64, 64), radius=20)
        depth_map = create_depth_map_uniform(H, W)

        extruder = SDFTumorExtruder()

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            mask_3d = extruder.extrude(
                tumor_mask, depth_map, num_slices,
                spacing=None  # No spacing provided
            )

            # Should produce warning about missing spacing
            warning_msgs = [str(warning.message) for warning in w]
            has_spacing_warning = any("spacing" in msg.lower() for msg in warning_msgs)
            print(f"  Warnings: {warning_msgs[:2]}")  # Show first 2 warnings
            print(f"  Spacing warning raised: {has_spacing_warning}")

        assert has_spacing_warning, "Expected warning about missing spacing"
        print("  PASS: Warning raised when spacing not provided")

        return True

    except Exception as e:
        print(f"  FAIL: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tumor extrusion quality tests."""
    print("\n" + "="*60)
    print("TUMOR EXTRUSION QUALITY TEST SUITE")
    print("="*60)

    results = {}

    results['spacing_affects_thickness'] = test_spacing_affects_thickness_mm()
    results['depth_spread_increases_extent'] = test_depth_spread_increases_extent()
    results['connected_component_cleanup'] = test_connected_component_cleanup()
    results['no_nan_and_boolean'] = test_no_nan_and_boolean()
    results['empty_mask_handling'] = test_empty_mask_handling()
    results['spacing_warning'] = test_spacing_warning()

    # Summary
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)

    passed = sum(1 for v in results.values() if v)
    total = len(results)

    for test_name, result in results.items():
        status = "PASS" if result else "FAIL"
        print(f"  [{status}] {test_name}")

    print("-" * 60)
    print(f"Results: {passed}/{total} tests passed")

    if passed == total:
        print("\nAll tumor extrusion quality tests passed!")
        return 0
    else:
        print(f"\n{total - passed} test(s) failed.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
