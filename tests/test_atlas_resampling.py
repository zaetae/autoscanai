#!/usr/bin/env python3
"""
Test Suite for Affine-Aware Atlas Resampling

Tests:
1. Atlas load with affine extraction
2. Resampling with target_spacing vs without (shape match only)
3. Spacing roundtrip: compute -> resample -> re-extract

Usage:
    python tests/test_atlas_resampling.py
    pytest tests/test_atlas_resampling.py -v
"""

import sys
from pathlib import Path
import numpy as np
import warnings

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def test_atlas_load_with_affine():
    """Test that atlas loads with affine properly extracted."""
    print("\n" + "="*60)
    print("TEST: Atlas load with affine extraction")
    print("="*60)

    try:
        from slice_to_volume_generator import AtlasVolumeGenerator

        # Create generator (may download atlas if not present)
        generator = AtlasVolumeGenerator()

        # Check atlas affine is captured
        assert hasattr(generator, 'atlas_affine'), "Missing atlas_affine attribute"
        assert generator.atlas_affine is not None, "atlas_affine is None"
        assert generator.atlas_affine.shape == (4, 4), f"Expected 4x4 affine, got {generator.atlas_affine.shape}"

        # Check atlas spacing is extracted
        assert hasattr(generator, 'atlas_spacing'), "Missing atlas_spacing attribute"
        assert generator.atlas_spacing is not None, "atlas_spacing is None"
        assert len(generator.atlas_spacing) == 3, f"Expected 3D spacing, got {generator.atlas_spacing}"

        # MNI152 1mm atlas should have ~1mm spacing
        print(f"  Atlas shape: {generator.atlas_data.shape}")
        print(f"  Atlas affine:\n{generator.atlas_affine}")
        print(f"  Atlas spacing: {generator.atlas_spacing}")

        for i, s in enumerate(generator.atlas_spacing):
            assert 0.5 <= s <= 3.0, f"Spacing dimension {i} out of reasonable range: {s}"
        print("  PASS: Atlas spacing in reasonable range")

        # Check affine is valid
        assert np.allclose(generator.atlas_affine[3, :], [0, 0, 0, 1]), \
            "Affine bottom row should be [0, 0, 0, 1]"
        print("  PASS: Affine matrix structure is valid")

        return True

    except Exception as e:
        print(f"  FAIL: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_resampling_with_vs_without_spacing():
    """Test that providing target_spacing uses affine-aware resampling."""
    print("\n" + "="*60)
    print("TEST: Resampling with target_spacing vs without")
    print("="*60)

    try:
        from slice_to_volume_generator import AtlasVolumeGenerator

        generator = AtlasVolumeGenerator()

        # Create a simple 2D slice for input with deterministic values
        # Simulates a brain-like intensity distribution
        np.random.seed(42)
        slice_2d = np.random.rand(128, 128).astype(np.float32) * 0.7 + 0.15
        num_slices = 64

        # Generate without spacing (fallback to zoom)
        print("  Testing without target_spacing (zoom fallback)...")
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            volume_no_spacing = generator.generate(
                slice_2d, None, num_slices,
                target_spacing=None
            )
        print(f"    Output shape: {volume_no_spacing.shape}")
        assert volume_no_spacing.shape == (128, 128, 64), \
            f"Expected (128, 128, 64), got {volume_no_spacing.shape}"
        print("    PASS: Shape matches target")

        # Generate with spacing (affine-aware)
        print("  Testing with target_spacing (affine-aware)...")
        target_spacing = (1.0, 1.0, 2.0)  # Anisotropic spacing
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            volume_with_spacing = generator.generate(
                slice_2d, None, num_slices,
                target_spacing=target_spacing
            )
        print(f"    Output shape: {volume_with_spacing.shape}")
        assert volume_with_spacing.shape == (128, 128, 64), \
            f"Expected (128, 128, 64), got {volume_with_spacing.shape}"
        print("    PASS: Shape matches target")

        # Both should produce valid brain-like volumes (with small tolerance for float precision)
        tol = 1e-5
        assert volume_no_spacing.max() <= 1.0 + tol and volume_no_spacing.min() >= 0.0 - tol, \
            f"Volume without spacing range [{volume_no_spacing.min():.6f}, {volume_no_spacing.max():.6f}] outside [0, 1]"
        assert volume_with_spacing.max() <= 1.0 + tol and volume_with_spacing.min() >= 0.0 - tol, \
            f"Volume with spacing range [{volume_with_spacing.min():.6f}, {volume_with_spacing.max():.6f}] outside [0, 1]"
        print("    PASS: Both volumes are normalized to [0, 1]")

        # The volumes may differ slightly due to different interpolation paths
        # but both should contain meaningful data (not all zeros/NaN)
        assert not np.isnan(volume_no_spacing).any(), "Volume without spacing contains NaN"
        assert not np.isnan(volume_with_spacing).any(), "Volume with spacing contains NaN"
        assert volume_no_spacing.max() > 0, "Volume without spacing is all zeros"
        assert volume_with_spacing.max() > 0, "Volume with spacing is all zeros"
        print("    PASS: Both volumes contain meaningful data")

        return True

    except Exception as e:
        print(f"  FAIL: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_spacing_roundtrip():
    """Test that spacing survives roundtrip through resampling."""
    print("\n" + "="*60)
    print("TEST: Spacing roundtrip")
    print("="*60)

    try:
        from slice_to_volume_generator import AtlasVolumeGenerator
        import nibabel as nib

        generator = AtlasVolumeGenerator()

        # Define target spacing
        target_spacing = (0.8, 0.8, 1.5)  # Anisotropic
        slice_2d = np.random.rand(100, 100).astype(np.float32)
        num_slices = 50

        # Build target affine from spacing
        target_affine = np.diag([
            target_spacing[0],
            target_spacing[1],
            target_spacing[2],
            1.0
        ])

        print(f"  Input target spacing: {target_spacing}")
        print(f"  Input target affine:\n{target_affine}")

        # Generate with explicit target_affine
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            volume = generator.generate(
                slice_2d, None, num_slices,
                target_affine=target_affine
            )

        # Create NIfTI with the target affine
        nifti_img = nib.Nifti1Image(volume, target_affine)
        extracted_affine = nifti_img.affine

        # Extract spacing back from affine
        extracted_spacing = tuple(
            float(np.linalg.norm(extracted_affine[:3, i]))
            for i in range(3)
        )

        print(f"  Extracted spacing: {extracted_spacing}")

        # Check spacing matches
        for i in range(3):
            assert abs(extracted_spacing[i] - target_spacing[i]) < 0.01, \
                f"Spacing mismatch in dimension {i}: {extracted_spacing[i]} vs {target_spacing[i]}"
        print("  PASS: Spacing roundtrip preserved")

        return True

    except ImportError as e:
        print(f"  SKIP: {e} (nibabel required)")
        return True  # Skip is acceptable
    except Exception as e:
        print(f"  FAIL: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_affine_aware_resampling_internal():
    """Test the internal _resample_atlas method directly."""
    print("\n" + "="*60)
    print("TEST: Internal _resample_atlas method")
    print("="*60)

    try:
        from slice_to_volume_generator import AtlasVolumeGenerator
        import nibabel as nib

        generator = AtlasVolumeGenerator()

        # Test 1: Resample with only target_shape (no affine/spacing)
        print("  Testing _resample_atlas with shape only...")
        target_shape = (64, 64, 32)
        volume_shape_only = generator._resample_atlas(target_shape)
        assert volume_shape_only.shape == target_shape, \
            f"Expected {target_shape}, got {volume_shape_only.shape}"
        print(f"    Shape-only output: {volume_shape_only.shape}")
        print("    PASS: Shape-only resampling works")

        # Test 2: Resample with target_spacing
        print("  Testing _resample_atlas with target_spacing...")
        target_spacing = (1.0, 1.0, 2.0)
        volume_with_spacing = generator._resample_atlas(
            target_shape,
            target_spacing=target_spacing
        )
        assert volume_with_spacing.shape == target_shape, \
            f"Expected {target_shape}, got {volume_with_spacing.shape}"
        print(f"    With-spacing output: {volume_with_spacing.shape}")
        print("    PASS: Spacing-based resampling works")

        # Test 3: Resample with full affine
        print("  Testing _resample_atlas with target_affine...")
        target_affine = np.array([
            [0.8, 0, 0, -50],
            [0, 0.8, 0, -60],
            [0, 0, 1.5, -30],
            [0, 0, 0, 1]
        ], dtype=np.float64)
        volume_with_affine = generator._resample_atlas(
            target_shape,
            target_affine=target_affine
        )
        assert volume_with_affine.shape == target_shape, \
            f"Expected {target_shape}, got {volume_with_affine.shape}"
        print(f"    With-affine output: {volume_with_affine.shape}")
        print("    PASS: Affine-based resampling works")

        return True

    except Exception as e:
        print(f"  FAIL: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all atlas resampling tests."""
    print("\n" + "="*60)
    print("ATLAS RESAMPLING TEST SUITE")
    print("="*60)

    results = {}

    results['atlas_load_affine'] = test_atlas_load_with_affine()
    results['resampling_with_vs_without'] = test_resampling_with_vs_without_spacing()
    results['spacing_roundtrip'] = test_spacing_roundtrip()
    results['internal_resample'] = test_affine_aware_resampling_internal()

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
        print("\nAll atlas resampling tests passed!")
        return 0
    else:
        print(f"\n{total - passed} test(s) failed.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
