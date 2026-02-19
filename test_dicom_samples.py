#!/usr/bin/env python3
"""
Test DICOM Samples for AutoScanAI Pipeline

This script tests the downloaded DICOM samples against the pipeline.
Run: python test_dicom_samples.py
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

DICOM_DIR = Path(__file__).parent / 'sample_data' / 'dicom_samples'


def is_dicom_file(filepath):
    """Check if a file has valid DICOM magic bytes."""
    try:
        with open(filepath, 'rb') as f:
            f.seek(128)
            magic = f.read(4)
            return magic == b'DICM'
    except Exception:
        return False


def get_all_dicom_files(directory, recursive=True):
    """Get all DICOM files in directory (optionally recursive)."""
    import os
    dicom_files = []

    if recursive:
        for root, dirs, files in os.walk(directory):
            for f in files:
                filepath = Path(root) / f
                if filepath.is_file() and is_dicom_file(filepath):
                    dicom_files.append(filepath)
    else:
        for f in directory.iterdir():
            if f.is_file() and is_dicom_file(f):
                dicom_files.append(f)

    return sorted(dicom_files)


def test_dicom_magic_bytes():
    """Test 1: Verify DICOM magic bytes (no pydicom needed)."""
    print("\n" + "="*60)
    print("TEST 1: DICOM Magic Byte Verification (Recursive)")
    print("="*60)

    all_files = get_all_dicom_files(DICOM_DIR, recursive=True)

    # Group by directory
    by_dir = {}
    for f in all_files:
        rel_path = f.relative_to(DICOM_DIR)
        dir_name = rel_path.parent if rel_path.parent != Path('.') else Path('root')
        by_dir.setdefault(str(dir_name), []).append(f)

    print(f"\n  Directory breakdown:")
    for dir_name, files in sorted(by_dir.items()):
        print(f"    {dir_name}: {len(files)} files")

    print(f"\nResult: {len(all_files)} valid DICOM files found")
    return len(all_files) > 0


def test_pydicom_loading():
    """Test 2: Load DICOM files with pydicom."""
    print("\n" + "="*60)
    print("TEST 2: PyDICOM Loading (Recursive)")
    print("="*60)

    try:
        import pydicom
        print(f"  pydicom version: {pydicom.__version__}")
    except ImportError:
        print("  ✗ pydicom not installed")
        print("  Install with: pip install pydicom")
        return False

    all_files = get_all_dicom_files(DICOM_DIR, recursive=True)
    success_count = 0
    failed_count = 0
    modality_counts = {}
    failed_files = []

    print(f"  Loading {len(all_files)} DICOM files...")

    for dcm_file in all_files:
        try:
            ds = pydicom.dcmread(str(dcm_file))
            modality = getattr(ds, 'Modality', 'Unknown')
            success_count += 1
            modality_counts[modality] = modality_counts.get(modality, 0) + 1
        except Exception as e:
            failed_count += 1
            if len(failed_files) < 5:  # Only store first 5 failures
                failed_files.append((dcm_file.name, str(e)[:50]))

    print(f"\n  Modality breakdown:")
    for modality, count in sorted(modality_counts.items()):
        print(f"    {modality}: {count} files")

    if failed_files:
        print(f"\n  Failed files (first 5):")
        for name, err in failed_files:
            print(f"    ✗ {name}: {err}")

    print(f"\nResult: {success_count}/{len(all_files)} files loaded successfully")
    print(f"Brain MRI (MR) files: {modality_counts.get('MR', 0)}")

    return success_count > 0


def test_dicom_loader_module():
    """Test 3: Test the DICOMLoader class."""
    print("\n" + "="*60)
    print("TEST 3: DICOMLoader Module")
    print("="*60)

    try:
        from dicom_loader import DICOMLoader, load_dicom_for_autoscanai
        print("  ✓ DICOMLoader imported successfully")
    except ImportError as e:
        print(f"  ✗ Failed to import DICOMLoader: {e}")
        return False

    # Test loading
    loader = DICOMLoader(verbose=False)

    # Find an MR file (brain scan)
    test_file = DICOM_DIR / 'MRBRAIN.DCM'
    if not test_file.exists():
        test_file = next(DICOM_DIR.glob('MR*.dcm'), None) or next(DICOM_DIR.glob('MR*.DCM'), None)

    if test_file:
        try:
            image, metadata = loader.load_file(test_file)
            print(f"  ✓ Loaded {test_file.name}")
            print(f"    Shape: {image.shape}")
            print(f"    Range: [{image.min():.3f}, {image.max():.3f}]")
            print(f"    Modality: {metadata.modality}")
            print(f"    Pixel Spacing: {metadata.pixel_spacing}")
            return True
        except Exception as e:
            print(f"  ✗ Failed to load {test_file.name}: {e}")
            return False
    else:
        print("  ✗ No MR DICOM files found for testing")
        return False


def test_pipeline_format():
    """Test 4: Convert DICOM to pipeline format."""
    print("\n" + "="*60)
    print("TEST 4: Pipeline Format Conversion")
    print("="*60)

    try:
        from dicom_loader import DICOMLoader
        import cv2
        import numpy as np
    except ImportError as e:
        print(f"  ✗ Missing dependency: {e}")
        return False

    loader = DICOMLoader(verbose=False)

    # Find an MR file
    test_file = DICOM_DIR / 'MRBRAIN.DCM'
    if not test_file.exists():
        test_file = next(DICOM_DIR.glob('MR*.dcm'), None) or next(DICOM_DIR.glob('MR*.DCM'), None)

    if test_file:
        try:
            image, metadata = loader.load_file(test_file)

            # Convert to pipeline format (224x224)
            pipeline_image = loader.to_pipeline_format(image, target_size=(224, 224))

            print(f"  ✓ Converted to pipeline format")
            print(f"    Input shape: {image.shape}")
            print(f"    Output shape: {pipeline_image.shape}")
            print(f"    Target: (224, 224)")

            # Save preview
            preview_path = DICOM_DIR / 'preview_pipeline.png'
            preview_uint8 = (pipeline_image * 255).astype(np.uint8)
            cv2.imwrite(str(preview_path), preview_uint8)
            print(f"    Preview saved: {preview_path}")

            return True
        except Exception as e:
            print(f"  ✗ Conversion failed: {e}")
            return False
    else:
        print("  ✗ No MR DICOM files found")
        return False


def check_dependencies():
    """Check if required dependencies are available."""
    deps = {
        'numpy': False,
        'pydicom': False,
        'cv2': False,
        'torch': False,
    }

    try:
        import numpy
        deps['numpy'] = numpy.__version__
    except ImportError:
        pass

    try:
        import pydicom
        deps['pydicom'] = pydicom.__version__
    except ImportError:
        pass

    try:
        import cv2
        deps['cv2'] = cv2.__version__
    except ImportError:
        pass

    try:
        import torch
        deps['torch'] = torch.__version__
    except ImportError:
        pass

    return deps


def main():
    """Run all tests."""
    print("\n" + "#"*60)
    print("# AutoScanAI DICOM Sample Tests")
    print("#"*60)
    print(f"\nDICOM samples directory: {DICOM_DIR}")

    # Check dependencies
    deps = check_dependencies()
    print("\nDependencies:")
    for name, version in deps.items():
        status = f"✓ {version}" if version else "✗ Not installed"
        print(f"  {name}: {status}")

    missing = [k for k, v in deps.items() if not v]
    if missing:
        print(f"\n⚠ Missing dependencies: {', '.join(missing)}")
        print("Install with: pip install -r requirements.txt")

    if not DICOM_DIR.exists():
        print(f"\n✗ DICOM samples directory not found!")
        print(f"  Expected: {DICOM_DIR}")
        return 1

    # Count files recursively
    import os
    total_files = sum(len(files) for _, _, files in os.walk(DICOM_DIR))
    subdirs = [d for d in DICOM_DIR.iterdir() if d.is_dir()]
    print(f"Found {total_files} files in {len(subdirs) + 1} directories\n")

    # Run tests
    results = []

    results.append(('Magic Bytes', test_dicom_magic_bytes()))
    results.append(('PyDICOM Loading', test_pydicom_loading()))
    results.append(('DICOMLoader Module', test_dicom_loader_module()))
    results.append(('Pipeline Format', test_pipeline_format()))

    # Summary
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)

    passed = 0
    for name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"  {name}: {status}")
        if result:
            passed += 1

    print(f"\n{passed}/{len(results)} tests passed")

    return 0 if passed == len(results) else 1


if __name__ == '__main__':
    sys.exit(main())
