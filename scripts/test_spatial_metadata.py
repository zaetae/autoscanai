#!/usr/bin/env python3
"""
Test script for spatial metadata extraction.

Tests get_spatial_metadata() with various file types:
- NIfTI files (.nii, .nii.gz)
- DICOM files/directories
- 2D images (PNG, JPG)

Usage:
    cd /data/users/zaineb/projects/AutoScanAI2/AutoScanAI
    python scripts/test_spatial_metadata.py

    # Test specific file:
    python scripts/test_spatial_metadata.py --file path/to/scan.nii.gz

    # Verbose output:
    python scripts/test_spatial_metadata.py -v
"""

import sys
import argparse
import logging
from pathlib import Path

# Add src to path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))


def setup_logging(verbose: bool):
    """Configure logging."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(levelname)s: %(message)s'
    )


def test_nifti_file(path: Path) -> dict:
    """Test metadata extraction from NIfTI file."""
    from spatial_metadata import get_spatial_metadata

    print(f"\n{'='*60}")
    print(f"Testing NIfTI: {path.name}")
    print('='*60)

    meta = get_spatial_metadata(path, verbose=True)

    print(f"\nResults:")
    print(f"  Pixel spacing (x,y): {meta.pixel_spacing_mm}")
    print(f"  Slice thickness (z): {meta.slice_thickness_mm}")
    print(f"  Valid for 3D: {meta.valid_for_3d}")
    print(f"  Image size: {meta.image_size}")
    print(f"  Confidence: {meta.confidence}")
    if meta.voxel_volume_mm3:
        print(f"  Voxel volume: {meta.voxel_volume_mm3:.4f} mm³")
    if meta.warnings:
        print(f"  Warnings: {meta.warnings}")

    return {
        'file': str(path),
        'format': 'nifti',
        'pixel_spacing': meta.pixel_spacing_mm,
        'slice_thickness': meta.slice_thickness_mm,
        'valid_for_3d': meta.valid_for_3d,
        'confidence': meta.confidence,
        'passed': meta.valid_for_3d or meta.slice_thickness_mm is not None
    }


def test_dicom_directory(path: Path) -> dict:
    """Test metadata extraction from DICOM directory."""
    from spatial_metadata import get_spatial_metadata

    print(f"\n{'='*60}")
    print(f"Testing DICOM directory: {path.name}")
    print('='*60)

    meta = get_spatial_metadata(path, verbose=True)

    print(f"\nResults:")
    print(f"  Pixel spacing (x,y): {meta.pixel_spacing_mm}")
    print(f"  Slice thickness (z): {meta.slice_thickness_mm}")
    print(f"  Valid for 3D: {meta.valid_for_3d}")
    print(f"  Image size: {meta.image_size}")
    print(f"  Confidence: {meta.confidence}")
    if meta.voxel_volume_mm3:
        print(f"  Voxel volume: {meta.voxel_volume_mm3:.4f} mm³")
    if meta.warnings:
        print(f"  Warnings: {meta.warnings}")
    if 'computed_slice_spacing' in meta.raw_metadata:
        print(f"  Computed spacing: {meta.raw_metadata['computed_slice_spacing']:.4f} mm")

    return {
        'file': str(path),
        'format': 'dicom',
        'pixel_spacing': meta.pixel_spacing_mm,
        'slice_thickness': meta.slice_thickness_mm,
        'valid_for_3d': meta.valid_for_3d,
        'confidence': meta.confidence,
        'passed': meta.valid_for_3d or meta.slice_thickness_mm is not None
    }


def test_image_file(path: Path) -> dict:
    """Test metadata extraction from 2D image."""
    from spatial_metadata import get_spatial_metadata

    print(f"\n{'='*60}")
    print(f"Testing image: {path.name}")
    print('='*60)

    meta = get_spatial_metadata(path, verbose=True)

    print(f"\nResults:")
    print(f"  Pixel spacing: {meta.pixel_spacing_mm}")
    print(f"  Valid for 3D: {meta.valid_for_3d}")
    print(f"  Image size: {meta.image_size}")
    print(f"  Confidence: {meta.confidence}")
    if meta.warnings:
        print(f"  Warnings: {meta.warnings}")

    return {
        'file': str(path),
        'format': 'image',
        'pixel_spacing': meta.pixel_spacing_mm,
        'slice_thickness': meta.slice_thickness_mm,
        'valid_for_3d': meta.valid_for_3d,
        'confidence': meta.confidence,
        'passed': True  # Images don't need 3D validity
    }


def run_unit_tests():
    """Run unit-style tests with synthetic data."""
    from spatial_metadata import get_spatial_metadata, InputSpatialMetadata

    print("\n" + "="*60)
    print("UNIT TESTS")
    print("="*60)

    tests_passed = 0
    tests_failed = 0

    # Test 1: Non-existent file
    print("\n[Test 1] Non-existent file...")
    meta = get_spatial_metadata("/nonexistent/file.nii.gz", verbose=False)
    if meta.source_format == 'unknown' and not meta.valid_for_3d:
        print("  PASS: Correctly handles non-existent file")
        tests_passed += 1
    else:
        print("  FAIL: Should return unknown format")
        tests_failed += 1

    # Test 2: Default values
    print("\n[Test 2] Default values...")
    meta = get_spatial_metadata("/nonexistent/file.nii.gz",
                                default_pixel_spacing=(0.5, 0.5),
                                default_slice_thickness=3.0,
                                verbose=False)
    if meta.pixel_spacing_mm == (0.5, 0.5) and meta.slice_thickness_mm == 3.0:
        print("  PASS: Uses default values correctly")
        tests_passed += 1
    else:
        print("  FAIL: Should use provided defaults")
        tests_failed += 1

    # Test 3: InputSpatialMetadata properties
    print("\n[Test 3] InputSpatialMetadata properties...")
    test_meta = InputSpatialMetadata(
        pixel_spacing_mm=(0.5, 0.5),
        slice_thickness_mm=2.0,
        valid_for_3d=True,
        image_size=(256, 256, 100),
        source_format='nifti',
        source_path='/test/file.nii.gz',
        confidence='high',
        warnings=[]
    )
    expected_voxel_vol = 0.5 * 0.5 * 2.0
    if abs(test_meta.voxel_volume_mm3 - expected_voxel_vol) < 0.001:
        print(f"  PASS: Voxel volume calculation correct ({test_meta.voxel_volume_mm3})")
        tests_passed += 1
    else:
        print(f"  FAIL: Voxel volume should be {expected_voxel_vol}, got {test_meta.voxel_volume_mm3}")
        tests_failed += 1

    # Test 4: to_dict serialization
    print("\n[Test 4] JSON serialization...")
    d = test_meta.to_dict()
    if ('pixel_spacing_mm' in d and 'valid_for_3d' in d and
        'voxel_volume_mm3' in d and d['valid_for_3d'] == True):
        print("  PASS: to_dict() produces valid structure")
        tests_passed += 1
    else:
        print("  FAIL: to_dict() missing required fields")
        tests_failed += 1

    # Test 5: spacing_tuple property
    print("\n[Test 5] spacing_tuple property...")
    spacing = test_meta.spacing_tuple
    if spacing == (0.5, 0.5, 2.0):
        print(f"  PASS: spacing_tuple correct: {spacing}")
        tests_passed += 1
    else:
        print(f"  FAIL: spacing_tuple should be (0.5, 0.5, 2.0), got {spacing}")
        tests_failed += 1

    print("\n" + "-"*40)
    print(f"Unit tests: {tests_passed} passed, {tests_failed} failed")
    return tests_failed == 0


def find_sample_files(root: Path) -> dict:
    """Find sample files for testing."""
    samples = {
        'nifti': [],
        'dicom_dirs': [],
        'images': []
    }

    # Look for NIfTI files in common locations
    nifti_patterns = ['**/*.nii.gz', '**/*.nii']
    for pattern in nifti_patterns:
        for f in root.glob(pattern):
            if f.is_file():
                samples['nifti'].append(f)
                if len(samples['nifti']) >= 5:
                    break
        if len(samples['nifti']) >= 5:
            break

    # Look for DICOM directories
    dicom_patterns = ['**/CT*', '**/MR*', '**/dicom*']
    for pattern in dicom_patterns:
        for d in root.glob(pattern):
            if d.is_dir():
                dcm_files = list(d.glob('*.dcm'))
                if dcm_files:
                    samples['dicom_dirs'].append(d)
                if len(samples['dicom_dirs']) >= 3:
                    break
        if len(samples['dicom_dirs']) >= 3:
            break

    # Look for images
    image_patterns = ['**/*.png', '**/*.jpg']
    for pattern in image_patterns:
        for f in root.glob(pattern):
            if f.is_file() and 'gradcam' in f.name.lower():
                samples['images'].append(f)
                if len(samples['images']) >= 3:
                    break
        if len(samples['images']) >= 3:
            break

    return samples


def main():
    parser = argparse.ArgumentParser(
        description="Test spatial metadata extraction"
    )
    parser.add_argument(
        "--file", "-f", type=str,
        help="Test a specific file"
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="Verbose output"
    )
    parser.add_argument(
        "--unit-only", action="store_true",
        help="Only run unit tests"
    )

    args = parser.parse_args()
    setup_logging(args.verbose)

    print("="*60)
    print("SPATIAL METADATA EXTRACTION TEST")
    print("="*60)

    # Run unit tests first
    unit_ok = run_unit_tests()

    if args.unit_only:
        return 0 if unit_ok else 1

    results = []

    # Test specific file if provided
    if args.file:
        path = Path(args.file)
        if not path.exists():
            print(f"ERROR: File not found: {path}")
            return 1

        if path.is_dir():
            results.append(test_dicom_directory(path))
        elif path.suffix.lower() in ['.nii', '.gz']:
            results.append(test_nifti_file(path))
        elif path.suffix.lower() in ['.png', '.jpg', '.jpeg']:
            results.append(test_image_file(path))
        else:
            # Try as NIfTI
            results.append(test_nifti_file(path))
    else:
        # Find sample files
        print("\nSearching for sample files...")
        samples = find_sample_files(ROOT)

        # Test NIfTI files
        if samples['nifti']:
            print(f"\nFound {len(samples['nifti'])} NIfTI files")
            for nifti_path in samples['nifti'][:3]:
                try:
                    results.append(test_nifti_file(nifti_path))
                except Exception as e:
                    print(f"  ERROR: {e}")
        else:
            print("\nNo NIfTI files found for testing")

        # Test DICOM directories
        if samples['dicom_dirs']:
            print(f"\nFound {len(samples['dicom_dirs'])} DICOM directories")
            for dicom_dir in samples['dicom_dirs'][:2]:
                try:
                    results.append(test_dicom_directory(dicom_dir))
                except Exception as e:
                    print(f"  ERROR: {e}")
        else:
            print("\nNo DICOM directories found for testing")

        # Test images
        if samples['images']:
            print(f"\nFound {len(samples['images'])} image files")
            for img_path in samples['images'][:2]:
                try:
                    results.append(test_image_file(img_path))
                except Exception as e:
                    print(f"  ERROR: {e}")

    # Summary
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)

    passed = sum(1 for r in results if r.get('passed', False))
    total = len(results)

    print(f"\nFile tests: {passed}/{total} passed")

    for r in results:
        status = "PASS" if r.get('passed') else "FAIL"
        print(f"  [{status}] {Path(r['file']).name} ({r['format']})")
        if r.get('valid_for_3d'):
            print(f"         Valid for 3D, spacing: {r.get('pixel_spacing')}, z={r.get('slice_thickness')}")

    overall = unit_ok and (passed == total or total == 0)
    print(f"\nOverall: {'PASS' if overall else 'FAIL'}")

    return 0 if overall else 1


if __name__ == "__main__":
    sys.exit(main())
