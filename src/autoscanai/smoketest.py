#!/usr/bin/env python3
"""
AutoScanAI Smoke Test CLI

Quick end-to-end validation that DICOM and NIfTI ingestion works.

Usage:
    python -m autoscanai.smoketest --input <path>
    python -m autoscanai.smoketest --generate-synthetic
    python -m autoscanai.smoketest --help

Examples:
    # Test with a DICOM series directory
    python -m autoscanai.smoketest --input /path/to/dicom/series/

    # Test with a single DICOM file
    python -m autoscanai.smoketest --input /path/to/scan.dcm

    # Test with a NIfTI file
    python -m autoscanai.smoketest --input /path/to/brain.nii.gz

    # Generate and test with synthetic data (no real data needed)
    python -m autoscanai.smoketest --generate-synthetic

Author: AutoScanAI Team
"""

import sys
import argparse
import tempfile
import time
from pathlib import Path
from typing import Optional, Dict, Any, Tuple
import traceback

# Add src to path
SRC_PATH = Path(__file__).parent.parent
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))


class SmokeTestResult:
    """Container for smoke test results."""

    def __init__(self, name: str):
        self.name = name
        self.passed = False
        self.duration_ms = 0.0
        self.error: Optional[str] = None
        self.details: Dict[str, Any] = {}

    def __str__(self):
        status = "PASS" if self.passed else "FAIL"
        return f"[{status}] {self.name} ({self.duration_ms:.1f}ms)"


def create_synthetic_dicom_series(output_dir: Path, num_slices: int = 8) -> Path:
    """Create a synthetic DICOM series for testing."""
    try:
        import pydicom
        from pydicom.dataset import Dataset, FileDataset
        from pydicom.uid import generate_uid
        import numpy as np
    except ImportError:
        raise ImportError("pydicom required. Install with: pip install pydicom")

    series_dir = output_dir / "synthetic_dicom"
    series_dir.mkdir(parents=True, exist_ok=True)

    study_uid = generate_uid()
    series_uid = generate_uid()
    rows, cols = 128, 128

    # Create volume with synthetic tumor
    volume = np.zeros((rows, cols, num_slices), dtype=np.uint16)
    y, x = np.ogrid[:rows, :cols]
    brain_mask = ((x - cols//2)**2 / (cols//2.5)**2 +
                  (y - rows//2)**2 / (rows//2.5)**2) < 1

    for z in range(num_slices):
        volume[:, :, z][brain_mask] = 600 + 200 * np.random.rand()

    # Add tumor
    tumor_mask = (x - cols//2 + 15)**2 + (y - rows//2 - 10)**2 < 100
    for z in range(num_slices):
        volume[:, :, z][tumor_mask] = 1100

    # Create DICOM files
    for i in range(num_slices):
        file_meta = Dataset()
        file_meta.MediaStorageSOPClassUID = '1.2.840.10008.5.1.4.1.1.4'
        file_meta.MediaStorageSOPInstanceUID = generate_uid()
        file_meta.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian

        ds = FileDataset(None, {}, file_meta=file_meta, preamble=b'\x00' * 128)
        ds.PatientName = "Smoke^Test"
        ds.PatientID = "SMOKE001"
        ds.Modality = "MR"
        ds.SOPClassUID = '1.2.840.10008.5.1.4.1.1.4'
        ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
        ds.StudyInstanceUID = study_uid
        ds.SeriesInstanceUID = series_uid
        ds.InstanceNumber = i + 1
        ds.SliceLocation = float(i * 2.0)
        ds.ImagePositionPatient = [0.0, 0.0, float(i * 2.0)]
        ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        ds.Rows = rows
        ds.Columns = cols
        ds.PixelSpacing = [1.0, 1.0]
        ds.SliceThickness = 2.0
        ds.BitsAllocated = 16
        ds.BitsStored = 12
        ds.HighBit = 11
        ds.PixelRepresentation = 0
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.RescaleSlope = 1.0
        ds.RescaleIntercept = 0.0
        ds.PixelData = volume[:, :, i].tobytes()

        ds.save_as(str(series_dir / f"slice_{i:04d}.dcm"))

    return series_dir


def create_synthetic_nifti(output_dir: Path) -> Path:
    """Create a synthetic NIfTI volume for testing."""
    try:
        import nibabel as nib
        import numpy as np
    except ImportError:
        raise ImportError("nibabel required. Install with: pip install nibabel")

    output_dir.mkdir(parents=True, exist_ok=True)
    nifti_path = output_dir / "synthetic_brain.nii.gz"

    shape = (64, 64, 32)
    affine = np.diag([1.0, 1.0, 2.0, 1.0])

    volume = np.zeros(shape, dtype=np.float32)
    z, y, x = np.ogrid[:shape[2], :shape[1], :shape[0]]
    center = np.array([shape[0]//2, shape[1]//2, shape[2]//2])

    brain_mask = (
        (x - center[0])**2 / (shape[0]//2.3)**2 +
        (y - center[1])**2 / (shape[1]//2.3)**2 +
        (z - center[2])**2 / (shape[2]//2.3)**2
    ) < 1

    volume[brain_mask.T] = 0.6 + 0.2 * np.random.rand(brain_mask.sum())

    # Add tumor
    tumor_mask = (
        (x - center[0] + 10)**2 +
        (y - center[1] - 8)**2 +
        (z - center[2])**2
    ) < 49
    volume[tumor_mask.T] = 0.9

    nib.save(nib.Nifti1Image(volume, affine), str(nifti_path))
    return nifti_path


def run_dicom_loader_test(dicom_path: Path) -> SmokeTestResult:
    """Test DICOM loading functionality."""
    result = SmokeTestResult("DICOM Loader")
    start = time.time()

    try:
        from dicom_loader import DICOMLoader

        loader = DICOMLoader(verbose=False)

        if not loader._pydicom_available:
            result.error = "pydicom not installed"
            return result

        if dicom_path.is_dir():
            series = loader.load_series(dicom_path)
            result.details['shape'] = series.shape
            result.details['num_slices'] = series.num_slices
            result.details['orientation'] = series.orientation
            result.details['spacing'] = series.spacing
        else:
            image, metadata = loader.load_file(dicom_path)
            result.details['shape'] = image.shape
            result.details['modality'] = metadata.modality

        result.passed = True

    except Exception as e:
        result.error = str(e)

    result.duration_ms = (time.time() - start) * 1000
    return result


def run_nifti_loader_test(nifti_path: Path) -> SmokeTestResult:
    """Test NIfTI loading functionality."""
    result = SmokeTestResult("NIfTI Loader")
    start = time.time()

    try:
        from multi_slice_loader import MultiSliceLoader

        loader = MultiSliceLoader(verbose=False)
        volume, metadata = loader.load_nifti_volume(nifti_path)

        result.details['shape'] = volume.shape
        result.details['spacing'] = metadata.get('spacing')
        result.details['orientation'] = metadata.get('orientation')

        # Test slice extraction
        slices, positions = loader.extract_key_slices(volume, n_slices=3)
        result.details['key_slices_extracted'] = len(slices)

        result.passed = True

    except Exception as e:
        result.error = str(e)

    result.duration_ms = (time.time() - start) * 1000
    return result


def run_preprocessing_test() -> SmokeTestResult:
    """Test Stage 1 preprocessing pipeline."""
    result = SmokeTestResult("Preprocessing Pipeline")
    start = time.time()

    try:
        from stage1_loader import get_stage1_preprocessing, get_class_names
        from PIL import Image
        import numpy as np

        preprocess = get_stage1_preprocessing()
        classes = get_class_names()

        # Create dummy image
        dummy = Image.fromarray(np.random.randint(0, 255, (256, 256), dtype=np.uint8))
        tensor = preprocess(dummy)

        result.details['tensor_shape'] = list(tensor.shape)
        result.details['class_names'] = classes
        result.passed = tensor.shape == (1, 224, 224) and len(classes) == 4

    except Exception as e:
        result.error = str(e)

    result.duration_ms = (time.time() - start) * 1000
    return result


def run_orchestrator_dicom_test(dicom_path: Path, output_dir: Path) -> SmokeTestResult:
    """Test DICOM processing through orchestrator."""
    result = SmokeTestResult("Orchestrator DICOM Processing")
    start = time.time()

    try:
        from app_orchestrator import AutoScanOrchestrator

        orchestrator = AutoScanOrchestrator(
            device='cpu',
            verbose=False,
            output_root=output_dir
        )

        scan_result = orchestrator.process_dicom(
            str(dicom_path),
            options={'export_meshes': False},
            scan_id='smoke_test_dicom'
        )

        result.details['status'] = scan_result.status
        result.details['tumor_mask_shape'] = list(scan_result.tumor_mask_2d.shape)
        result.details['volume_shape'] = list(scan_result.brain_volume_3d.shape)
        result.details['inference_time_ms'] = scan_result.inference_time_ms

        # Pass if we got a result (even with warnings)
        result.passed = scan_result.status in ['success', 'partial']

        if scan_result.warnings:
            result.details['warnings'] = scan_result.warnings

    except Exception as e:
        result.error = f"{str(e)}\n{traceback.format_exc()}"

    result.duration_ms = (time.time() - start) * 1000
    return result


def run_orchestrator_nifti_test(nifti_path: Path, output_dir: Path) -> SmokeTestResult:
    """Test NIfTI processing through orchestrator."""
    result = SmokeTestResult("Orchestrator NIfTI Processing")
    start = time.time()

    try:
        from app_orchestrator import AutoScanOrchestrator

        orchestrator = AutoScanOrchestrator(
            device='cpu',
            verbose=False,
            output_root=output_dir
        )

        scan_result = orchestrator.process_nifti(
            str(nifti_path),
            options={'export_meshes': False},
            scan_id='smoke_test_nifti'
        )

        result.details['status'] = scan_result.status
        result.details['tumor_mask_shape'] = list(scan_result.tumor_mask_2d.shape)
        result.details['has_nifti_metadata'] = 'nifti' in scan_result.metadata

        result.passed = scan_result.status in ['success', 'partial']

    except Exception as e:
        result.error = f"{str(e)}\n{traceback.format_exc()}"

    result.duration_ms = (time.time() - start) * 1000
    return result


def run_output_artifact_test(scan_result) -> SmokeTestResult:
    """Test output artifact generation."""
    result = SmokeTestResult("Output Artifacts")
    start = time.time()

    try:
        # Test to_dict serialization
        result_dict = scan_result.to_dict()

        import json
        json_str = json.dumps(result_dict)

        result.details['json_size_bytes'] = len(json_str)
        result.details['has_outputs'] = 'outputs' in result_dict
        result.details['has_performance'] = 'performance' in result_dict

        result.passed = len(json_str) > 100

    except Exception as e:
        result.error = str(e)

    result.duration_ms = (time.time() - start) * 1000
    return result


def print_results(results: list, verbose: bool = True):
    """Print smoke test results."""
    print("\n" + "=" * 70)
    print("AUTOSCANAI SMOKE TEST RESULTS")
    print("=" * 70)

    passed = sum(1 for r in results if r.passed)
    total = len(results)

    for r in results:
        status = "\033[92mPASS\033[0m" if r.passed else "\033[91mFAIL\033[0m"
        print(f"\n[{status}] {r.name} ({r.duration_ms:.1f}ms)")

        if verbose and r.details:
            for k, v in r.details.items():
                print(f"       {k}: {v}")

        if r.error:
            print(f"       \033[91mError: {r.error}\033[0m")

    print("\n" + "=" * 70)
    overall = "PASS" if passed == total else "FAIL"
    color = "\033[92m" if passed == total else "\033[91m"
    print(f"OVERALL: {color}{overall}\033[0m ({passed}/{total} tests passed)")
    print("=" * 70 + "\n")

    return passed == total


def main():
    parser = argparse.ArgumentParser(
        description="AutoScanAI Smoke Test - Validate DICOM/NIfTI pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )

    parser.add_argument(
        '--input', '-i',
        type=str,
        help='Path to DICOM file/directory or NIfTI file'
    )
    parser.add_argument(
        '--generate-synthetic', '-g',
        action='store_true',
        help='Generate and test with synthetic data (no real data needed)'
    )
    parser.add_argument(
        '--output', '-o',
        type=str,
        default=None,
        help='Output directory for test results'
    )
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Show detailed test output'
    )
    parser.add_argument(
        '--quick', '-q',
        action='store_true',
        help='Quick mode: only run loader tests, skip full pipeline'
    )

    args = parser.parse_args()

    if not args.input and not args.generate_synthetic:
        print("Error: Either --input or --generate-synthetic is required")
        print("Run with --help for usage information")
        sys.exit(1)

    # Setup output directory
    if args.output:
        output_dir = Path(args.output)
    else:
        output_dir = Path(tempfile.mkdtemp(prefix="autoscanai_smoke_"))
    output_dir.mkdir(parents=True, exist_ok=True)

    results = []
    dicom_path = None
    nifti_path = None

    print("\n" + "=" * 70)
    print("AUTOSCANAI SMOKE TEST")
    print("=" * 70)

    # Generate synthetic data if requested
    if args.generate_synthetic:
        print("\n[INFO] Generating synthetic test data...")

        try:
            dicom_path = create_synthetic_dicom_series(output_dir)
            print(f"  Created synthetic DICOM: {dicom_path}")
        except Exception as e:
            print(f"  [WARN] Could not create synthetic DICOM: {e}")

        try:
            nifti_path = create_synthetic_nifti(output_dir)
            print(f"  Created synthetic NIfTI: {nifti_path}")
        except Exception as e:
            print(f"  [WARN] Could not create synthetic NIfTI: {e}")

    # Use provided input
    if args.input:
        input_path = Path(args.input)
        if not input_path.exists():
            print(f"Error: Input path does not exist: {input_path}")
            sys.exit(1)

        # Detect format
        if input_path.is_dir():
            dicom_path = input_path
        elif input_path.suffix.lower() == '.dcm':
            dicom_path = input_path
        elif input_path.suffix.lower() in ['.nii', '.gz']:
            nifti_path = input_path
        else:
            print(f"Unknown format: {input_path.suffix}")
            sys.exit(1)

    print(f"\n[INFO] Output directory: {output_dir}")

    # Run tests
    print("\n[TEST] Running smoke tests...")

    # 1. Preprocessing test (always run)
    results.append(run_preprocessing_test())

    # 2. DICOM tests
    if dicom_path:
        results.append(run_dicom_loader_test(dicom_path))

        if not args.quick:
            results.append(run_orchestrator_dicom_test(dicom_path, output_dir))

    # 3. NIfTI tests
    if nifti_path:
        results.append(run_nifti_loader_test(nifti_path))

        if not args.quick:
            results.append(run_orchestrator_nifti_test(nifti_path, output_dir))

    # Print results
    success = print_results(results, verbose=args.verbose)

    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
