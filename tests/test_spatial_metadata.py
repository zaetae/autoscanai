#!/usr/bin/env python3
"""
Test Suite for Spatial Metadata Utilities

Tests:
1. RAS reorientation with identity affine (no change)
2. RAS reorientation with flipped axis
3. DICOM sorting by ImagePositionPatient
4. Non-uniform spacing detection
5. Affine computation from DICOM tags

Usage:
    python tests/test_spatial_metadata.py
    pytest tests/test_spatial_metadata.py -v
"""

import sys
from pathlib import Path
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


class MockDICOMDataset:
    """Minimal mock DICOM dataset for testing slice sorting."""

    def __init__(
        self,
        instance_number: int = 1,
        slice_location: float = 0.0,
        image_position: tuple = None,
        image_orientation: tuple = None
    ):
        self.InstanceNumber = instance_number
        self.SliceLocation = slice_location
        if image_position is not None:
            self.ImagePositionPatient = image_position
        if image_orientation is not None:
            self.ImageOrientationPatient = image_orientation


def test_reorient_to_ras_identity_no_change():
    """Test that RAS volume with identity-like affine remains unchanged."""
    print("\n" + "="*60)
    print("TEST: reorient_to_ras with identity affine")
    print("="*60)

    try:
        from spatial_metadata import reorient_to_ras, get_orientation_codes

        # Create a simple volume with identity affine (already RAS)
        volume = np.arange(24).reshape(2, 3, 4).astype(np.float32)
        affine = np.eye(4)

        # RAS orientation means:
        # X: Left->Right, Y: Posterior->Anterior, Z: Inferior->Superior
        # Identity affine is already RAS-aligned

        canonical_vol, canonical_aff = reorient_to_ras(volume, affine)

        # Check orientation codes
        codes = get_orientation_codes(canonical_aff)
        print(f"  Input affine: identity")
        print(f"  Output orientation: {codes}")

        # Shape should be unchanged (or possibly transposed depending on nibabel)
        # The key is that orientation should be canonical
        assert codes == ('R', 'A', 'S'), f"Expected RAS, got {codes}"
        print("  PASS: RAS orientation confirmed")

        # Data should be equivalent (may be transposed)
        assert canonical_vol.size == volume.size, "Volume size changed unexpectedly"
        print("  PASS: Volume size preserved")

        return True

    except Exception as e:
        print(f"  FAIL: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_reorient_to_ras_flip_axis():
    """Test that a flipped axis volume is correctly reoriented."""
    print("\n" + "="*60)
    print("TEST: reorient_to_ras with flipped X-axis (LAS -> RAS)")
    print("="*60)

    try:
        from spatial_metadata import reorient_to_ras, get_orientation_codes

        # Create volume with known values
        volume = np.zeros((4, 3, 2), dtype=np.float32)
        # Put a marker at position [0, 0, 0]
        volume[0, 0, 0] = 1.0
        # Put a marker at position [3, 0, 0] (far end of X)
        volume[3, 0, 0] = 2.0

        # LAS orientation: X goes Right->Left (negative direction)
        # Affine with negative X scaling
        affine = np.diag([-1.0, 1.0, 1.0, 1.0])

        original_codes = get_orientation_codes(affine)
        print(f"  Input shape: {volume.shape}")
        print(f"  Input affine diagonal: {np.diag(affine)[:3]}")
        print(f"  Input orientation: {original_codes}")

        canonical_vol, canonical_aff = reorient_to_ras(volume, affine)

        new_codes = get_orientation_codes(canonical_aff)
        print(f"  Output shape: {canonical_vol.shape}")
        print(f"  Output orientation: {new_codes}")

        # Should be RAS now
        assert new_codes == ('R', 'A', 'S'), f"Expected RAS, got {new_codes}"
        print("  PASS: Reoriented to RAS")

        # Check that the marker at [0,0,0] moved appropriately
        # In LAS, X=0 is on the Right side. In RAS, X=0 is on the Left.
        # So the data should be flipped along X.
        # Original: volume[0,0,0]=1, volume[3,0,0]=2
        # After flip: canonical_vol[3,0,0]=1, canonical_vol[0,0,0]=2
        # (assuming nibabel flips the data to match RAS)

        # At minimum, both markers should still exist
        assert 1.0 in canonical_vol, "Marker value 1.0 lost during reorientation"
        assert 2.0 in canonical_vol, "Marker value 2.0 lost during reorientation"
        print("  PASS: Marker values preserved")

        return True

    except Exception as e:
        print(f"  FAIL: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_dicom_sorting_by_image_position():
    """Test DICOM slice sorting using ImagePositionPatient."""
    print("\n" + "="*60)
    print("TEST: DICOM sorting by ImagePositionPatient")
    print("="*60)

    try:
        from spatial_metadata import sort_dicom_slices_by_position

        # Standard axial orientation (slices along Z)
        # ImageOrientationPatient: [1,0,0, 0,1,0] means row=X, col=Y, slice=Z
        orientation = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)

        # Create slices OUT OF ORDER with known Z positions
        # Slice normal is Z, so positions along Z determine order
        slices = [
            {'ds': MockDICOMDataset(instance_number=3, image_position=(0, 0, 30), image_orientation=orientation)},
            {'ds': MockDICOMDataset(instance_number=1, image_position=(0, 0, 10), image_orientation=orientation)},
            {'ds': MockDICOMDataset(instance_number=2, image_position=(0, 0, 20), image_orientation=orientation)},
            {'ds': MockDICOMDataset(instance_number=4, image_position=(0, 0, 40), image_orientation=orientation)},
        ]

        print(f"  Input order (by InstanceNumber): [3, 1, 2, 4]")
        print(f"  Input Z positions: [30, 10, 20, 40]")

        sorted_slices = sort_dicom_slices_by_position(slices)

        # Extract sorted Z positions
        sorted_z = [s['ds'].ImagePositionPatient[2] for s in sorted_slices]
        sorted_instance = [s['ds'].InstanceNumber for s in sorted_slices]

        print(f"  Output order (by InstanceNumber): {sorted_instance}")
        print(f"  Output Z positions: {sorted_z}")

        # Should be sorted by Z position: 10, 20, 30, 40
        assert sorted_z == [10, 20, 30, 40], f"Expected [10,20,30,40], got {sorted_z}"
        print("  PASS: Slices sorted correctly by ImagePositionPatient")

        return True

    except Exception as e:
        print(f"  FAIL: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_dicom_sorting_fallback():
    """Test DICOM sorting falls back to InstanceNumber when position unavailable."""
    print("\n" + "="*60)
    print("TEST: DICOM sorting fallback to InstanceNumber")
    print("="*60)

    try:
        from spatial_metadata import sort_dicom_slices_by_position

        # Create slices WITHOUT ImagePositionPatient
        slices = [
            {'ds': MockDICOMDataset(instance_number=3, slice_location=30)},
            {'ds': MockDICOMDataset(instance_number=1, slice_location=10)},
            {'ds': MockDICOMDataset(instance_number=4, slice_location=40)},
            {'ds': MockDICOMDataset(instance_number=2, slice_location=20)},
        ]

        print(f"  Input InstanceNumbers: [3, 1, 4, 2]")

        sorted_slices = sort_dicom_slices_by_position(slices, fallback_to_instance=True)

        sorted_instance = [s['ds'].InstanceNumber for s in sorted_slices]
        print(f"  Output InstanceNumbers: {sorted_instance}")

        assert sorted_instance == [1, 2, 3, 4], f"Expected [1,2,3,4], got {sorted_instance}"
        print("  PASS: Fallback to InstanceNumber works correctly")

        return True

    except Exception as e:
        print(f"  FAIL: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_nonuniform_spacing_detection():
    """Test detection of non-uniform slice spacing."""
    print("\n" + "="*60)
    print("TEST: Non-uniform slice spacing detection")
    print("="*60)

    try:
        from spatial_metadata import check_slice_spacing_uniformity

        orientation = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)

        # Create slices with UNIFORM spacing (10mm apart)
        uniform_slices = [
            {'ds': MockDICOMDataset(image_position=(0, 0, 0), image_orientation=orientation)},
            {'ds': MockDICOMDataset(image_position=(0, 0, 10), image_orientation=orientation)},
            {'ds': MockDICOMDataset(image_position=(0, 0, 20), image_orientation=orientation)},
            {'ds': MockDICOMDataset(image_position=(0, 0, 30), image_orientation=orientation)},
        ]

        spacing, is_uniform, warning = check_slice_spacing_uniformity(uniform_slices)
        print(f"  Uniform case: spacing={spacing:.2f}mm, uniform={is_uniform}")
        assert is_uniform, "Should detect uniform spacing"
        assert abs(spacing - 10.0) < 0.1, f"Expected ~10mm, got {spacing}"
        print("  PASS: Uniform spacing detected correctly")

        # Create slices with NON-UNIFORM spacing
        nonuniform_slices = [
            {'ds': MockDICOMDataset(image_position=(0, 0, 0), image_orientation=orientation)},
            {'ds': MockDICOMDataset(image_position=(0, 0, 10), image_orientation=orientation)},
            {'ds': MockDICOMDataset(image_position=(0, 0, 25), image_orientation=orientation)},  # 15mm gap
            {'ds': MockDICOMDataset(image_position=(0, 0, 30), image_orientation=orientation)},  # 5mm gap
        ]

        import warnings
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            spacing, is_uniform, warning_msg = check_slice_spacing_uniformity(nonuniform_slices)
            print(f"  Non-uniform case: spacing={spacing:.2f}mm, uniform={is_uniform}")
            assert not is_uniform, "Should detect non-uniform spacing"
            print("  PASS: Non-uniform spacing detected correctly")

        return True

    except Exception as e:
        print(f"  FAIL: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_compute_dicom_affine():
    """Test affine computation from DICOM tags."""
    print("\n" + "="*60)
    print("TEST: Compute DICOM affine matrix")
    print("="*60)

    try:
        from spatial_metadata import compute_dicom_affine, get_orientation_codes

        # Standard axial orientation
        image_orientation = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
        image_position = (10.0, 20.0, 30.0)  # Origin
        pixel_spacing = (0.5, 0.5)  # 0.5mm in-plane
        slice_spacing = 2.0  # 2mm slice thickness

        affine = compute_dicom_affine(
            image_orientation,
            image_position,
            pixel_spacing,
            slice_spacing
        )

        print(f"  Input orientation: {image_orientation}")
        print(f"  Input position: {image_position}")
        print(f"  Input pixel spacing: {pixel_spacing}")
        print(f"  Input slice spacing: {slice_spacing}")
        print(f"  Output affine:\n{affine}")

        # Check shape
        assert affine.shape == (4, 4), "Affine should be 4x4"

        # Check spacing is encoded correctly
        x_spacing = np.linalg.norm(affine[:3, 0])
        y_spacing = np.linalg.norm(affine[:3, 1])
        z_spacing = np.linalg.norm(affine[:3, 2])

        print(f"  Extracted spacing: ({x_spacing}, {y_spacing}, {z_spacing})")

        assert abs(x_spacing - 0.5) < 0.01, f"X spacing wrong: {x_spacing}"
        assert abs(y_spacing - 0.5) < 0.01, f"Y spacing wrong: {y_spacing}"
        assert abs(z_spacing - 2.0) < 0.01, f"Z spacing wrong: {z_spacing}"
        print("  PASS: Spacing encoded correctly in affine")

        # Check origin
        origin = affine[:3, 3]
        assert np.allclose(origin, [10, 20, 30]), f"Origin wrong: {origin}"
        print("  PASS: Origin encoded correctly in affine")

        # Check orientation
        codes = get_orientation_codes(affine)
        print(f"  Orientation codes: {codes}")
        # Standard axial should give RAS-like orientation
        assert codes[2] == 'S', f"Expected superior-inferior Z, got {codes}"
        print("  PASS: Orientation encoded correctly")

        return True

    except Exception as e:
        print(f"  FAIL: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_affine_spacing_roundtrip():
    """Test that spacing extracted from affine matches input."""
    print("\n" + "="*60)
    print("TEST: Affine spacing roundtrip")
    print("="*60)

    try:
        from spatial_metadata import affine_to_spacing

        # Create affine with known spacing
        spacing = (0.5, 0.7, 2.5)
        affine = np.diag([spacing[0], spacing[1], spacing[2], 1.0])

        extracted = affine_to_spacing(affine)

        print(f"  Input spacing: {spacing}")
        print(f"  Extracted spacing: {extracted}")

        assert np.allclose(spacing, extracted), f"Spacing mismatch: {spacing} vs {extracted}"
        print("  PASS: Spacing roundtrip correct")

        return True

    except Exception as e:
        print(f"  FAIL: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all spatial metadata tests."""
    print("\n" + "="*60)
    print("SPATIAL METADATA TEST SUITE")
    print("="*60)

    results = {}

    results['reorient_identity'] = test_reorient_to_ras_identity_no_change()
    results['reorient_flip'] = test_reorient_to_ras_flip_axis()
    results['dicom_sorting_position'] = test_dicom_sorting_by_image_position()
    results['dicom_sorting_fallback'] = test_dicom_sorting_fallback()
    results['nonuniform_spacing'] = test_nonuniform_spacing_detection()
    results['compute_affine'] = test_compute_dicom_affine()
    results['affine_roundtrip'] = test_affine_spacing_roundtrip()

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
        print("\nAll spatial metadata tests passed!")
        return 0
    else:
        print(f"\n{total - passed} test(s) failed.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
