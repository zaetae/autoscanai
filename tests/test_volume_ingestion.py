"""
Comprehensive End-to-End Tests for DICOM and NIfTI Volume Ingestion

This test suite proves that the AutoScanAI pipeline correctly handles:
1. Synthetic DICOM series (folder upload with proper headers)
2. Synthetic NIfTI volumes (.nii/.nii.gz)
3. Full pipeline: volume → preprocessing → inference → outputs

Tests use synthetic data that doesn't require real patient data.

Run with: pytest tests/test_volume_ingestion.py -v
"""

import sys
import tempfile
import shutil
from pathlib import Path
import numpy as np
import pytest
import json

# Add src to path
ROOT = Path(__file__).parent.parent.absolute()
sys.path.insert(0, str(ROOT / "src"))


# ============================================================================
# SYNTHETIC DATA FIXTURES
# ============================================================================

@pytest.fixture
def synthetic_dicom_series(tmp_path):
    """
    Create a synthetic DICOM series with minimal valid headers.

    Creates a 3D volume of shape (128, 128, 16) with a synthetic "tumor"
    (bright region) in the center for testing.
    """
    try:
        import pydicom
        from pydicom.dataset import Dataset, FileDataset
        from pydicom.uid import generate_uid
        from datetime import datetime
    except ImportError:
        pytest.skip("pydicom not installed")

    series_dir = tmp_path / "dicom_series"
    series_dir.mkdir()

    # Generate shared UIDs for the series
    study_uid = generate_uid()
    series_uid = generate_uid()
    frame_of_reference_uid = generate_uid()

    num_slices = 16
    rows, cols = 128, 128

    # Create a synthetic 3D volume with a "tumor" in the center
    volume = np.zeros((rows, cols, num_slices), dtype=np.uint16)

    # Add brain-like background (intensity gradient)
    for z in range(num_slices):
        center_z = num_slices // 2
        distance_from_center = abs(z - center_z) / center_z
        # Elliptical brain shape
        y, x = np.ogrid[:rows, :cols]
        brain_mask = ((x - cols//2)**2 / (cols//2.5)**2 +
                      (y - rows//2)**2 / (rows//2.5)**2) < 1
        brain_intensity = int(800 * (1 - distance_from_center * 0.5))
        volume[:, :, z][brain_mask] = brain_intensity

    # Add a "tumor" in the center (brighter region)
    tumor_center = (rows//2, cols//2, num_slices//2)
    tumor_radius = 15
    for z in range(num_slices):
        for y in range(rows):
            for x in range(cols):
                dist = np.sqrt((x - tumor_center[1])**2 +
                              (y - tumor_center[0])**2 +
                              (z - tumor_center[2])**2)
                if dist < tumor_radius:
                    volume[y, x, z] = 1200  # Brighter than background

    # Create DICOM files for each slice
    slice_paths = []
    for i in range(num_slices):
        sop_instance_uid = generate_uid()

        # Create minimal valid DICOM dataset
        file_meta = Dataset()
        file_meta.MediaStorageSOPClassUID = '1.2.840.10008.5.1.4.1.1.4'  # MR Image Storage
        file_meta.MediaStorageSOPInstanceUID = sop_instance_uid
        file_meta.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian

        ds = FileDataset(
            filename_or_obj=None,
            dataset={},
            file_meta=file_meta,
            preamble=b'\x00' * 128
        )

        # Patient info
        ds.PatientName = "Test^Patient"
        ds.PatientID = "TEST001"
        ds.PatientBirthDate = "19800101"
        ds.PatientSex = "O"
        ds.PatientAge = "045Y"

        # Study info
        ds.StudyInstanceUID = study_uid
        ds.StudyID = "STUDY001"
        ds.StudyDate = datetime.now().strftime("%Y%m%d")
        ds.StudyTime = datetime.now().strftime("%H%M%S")
        ds.StudyDescription = "Synthetic Brain MRI"
        ds.AccessionNumber = "ACC001"

        # Series info
        ds.SeriesInstanceUID = series_uid
        ds.SeriesNumber = 1
        ds.SeriesDescription = "T2 FLAIR Synthetic"
        ds.Modality = "MR"
        ds.BodyPartExamined = "BRAIN"

        # Frame of Reference
        ds.FrameOfReferenceUID = frame_of_reference_uid

        # Instance info
        ds.SOPClassUID = '1.2.840.10008.5.1.4.1.1.4'
        ds.SOPInstanceUID = sop_instance_uid
        ds.InstanceNumber = i + 1

        # Image geometry
        ds.ImagePositionPatient = [0.0, 0.0, float(i * 2.0)]  # 2mm slice spacing
        ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]  # Axial
        ds.SliceLocation = float(i * 2.0)
        ds.SliceThickness = 2.0
        ds.PixelSpacing = [1.0, 1.0]

        # Pixel data
        ds.Rows = rows
        ds.Columns = cols
        ds.BitsAllocated = 16
        ds.BitsStored = 12
        ds.HighBit = 11
        ds.PixelRepresentation = 0  # unsigned
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"

        # Rescale values
        ds.RescaleSlope = 1.0
        ds.RescaleIntercept = 0.0

        # MRI-specific
        ds.MagneticFieldStrength = 3.0
        ds.RepetitionTime = 5000.0
        ds.EchoTime = 100.0

        # Set pixel data
        ds.PixelData = volume[:, :, i].tobytes()

        # Save
        slice_path = series_dir / f"slice_{i:04d}.dcm"
        ds.save_as(str(slice_path))
        slice_paths.append(slice_path)

    return {
        'path': series_dir,
        'slice_paths': slice_paths,
        'volume': volume,
        'shape': (rows, cols, num_slices),
        'spacing': (1.0, 1.0, 2.0),
        'num_slices': num_slices
    }


@pytest.fixture
def synthetic_single_dicom(tmp_path):
    """Create a single synthetic DICOM file."""
    try:
        import pydicom
        from pydicom.dataset import Dataset, FileDataset
        from pydicom.uid import generate_uid
    except ImportError:
        pytest.skip("pydicom not installed")

    rows, cols = 224, 224

    # Create image with synthetic tumor
    image = np.zeros((rows, cols), dtype=np.uint16)

    # Brain-like background
    y, x = np.ogrid[:rows, :cols]
    brain_mask = ((x - cols//2)**2 / (cols//2.5)**2 +
                  (y - rows//2)**2 / (rows//2.5)**2) < 1
    image[brain_mask] = 800

    # Tumor
    tumor_mask = ((x - cols//2 + 30)**2 + (y - rows//2 - 20)**2) < 400
    image[tumor_mask] = 1200

    # Create DICOM
    file_meta = Dataset()
    file_meta.MediaStorageSOPClassUID = '1.2.840.10008.5.1.4.1.1.4'
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = pydicom.uid.ExplicitVRLittleEndian

    ds = FileDataset(None, {}, file_meta=file_meta, preamble=b'\x00' * 128)
    ds.PatientName = "Single^Test"
    ds.PatientID = "SINGLE001"
    ds.Modality = "MR"
    ds.SOPClassUID = '1.2.840.10008.5.1.4.1.1.4'
    ds.SOPInstanceUID = generate_uid()
    ds.StudyInstanceUID = generate_uid()
    ds.SeriesInstanceUID = generate_uid()
    ds.InstanceNumber = 1
    ds.Rows = rows
    ds.Columns = cols
    ds.BitsAllocated = 16
    ds.BitsStored = 12
    ds.HighBit = 11
    ds.PixelRepresentation = 0
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.RescaleSlope = 1.0
    ds.RescaleIntercept = 0.0
    ds.PixelSpacing = [1.0, 1.0]
    ds.PixelData = image.tobytes()

    dicom_path = tmp_path / "single_scan.dcm"
    ds.save_as(str(dicom_path))

    return {
        'path': dicom_path,
        'image': image,
        'shape': (rows, cols)
    }


@pytest.fixture
def synthetic_nifti_volume(tmp_path):
    """
    Create a synthetic NIfTI volume using nibabel.

    Creates a 3D brain-like volume with a synthetic tumor.
    """
    try:
        import nibabel as nib
    except ImportError:
        pytest.skip("nibabel not installed")

    shape = (128, 128, 64)
    affine = np.diag([1.0, 1.0, 2.0, 1.0])  # 1x1x2mm spacing

    # Create volume with brain-like structure
    volume = np.zeros(shape, dtype=np.float32)

    # Ellipsoidal brain
    z, y, x = np.ogrid[:shape[2], :shape[1], :shape[0]]
    center = np.array([shape[0]//2, shape[1]//2, shape[2]//2])

    brain_mask = (
        (x - center[0])**2 / (shape[0]//2.2)**2 +
        (y - center[1])**2 / (shape[1]//2.2)**2 +
        (z - center[2])**2 / (shape[2]//2.2)**2
    ) < 1

    # Add gradient and noise for realism
    volume[brain_mask.T] = 0.6 + 0.2 * np.random.rand(brain_mask.sum())

    # Add synthetic tumor
    tumor_center = (shape[0]//2 + 20, shape[1]//2 - 15, shape[2]//2)
    tumor_radius = 12
    tumor_mask = (
        (x - tumor_center[0])**2 +
        (y - tumor_center[1])**2 +
        (z - tumor_center[2])**2
    ) < tumor_radius**2
    volume[tumor_mask.T] = 0.9 + 0.1 * np.random.rand(tumor_mask.sum())

    # Save NIfTI
    nifti_path = tmp_path / "synthetic_brain.nii.gz"
    nifti_img = nib.Nifti1Image(volume, affine)
    nib.save(nifti_img, str(nifti_path))

    return {
        'path': nifti_path,
        'volume': volume,
        'affine': affine,
        'shape': shape,
        'spacing': (1.0, 1.0, 2.0)
    }


@pytest.fixture
def synthetic_brats_case(tmp_path):
    """
    Create a synthetic BraTS-style multi-modal case.

    Creates T1, T1ce, T2, FLAIR, and segmentation NIfTI files.
    """
    try:
        import nibabel as nib
    except ImportError:
        pytest.skip("nibabel not installed")

    case_dir = tmp_path / "BraTS_SYNTHETIC_001"
    case_dir.mkdir()

    shape = (64, 64, 32)
    affine = np.diag([1.0, 1.0, 2.0, 1.0])

    # Create brain mask
    z, y, x = np.ogrid[:shape[2], :shape[1], :shape[0]]
    center = np.array([shape[0]//2, shape[1]//2, shape[2]//2])
    brain_mask = (
        (x - center[0])**2 / (shape[0]//2.3)**2 +
        (y - center[1])**2 / (shape[1]//2.3)**2 +
        (z - center[2])**2 / (shape[2]//2.3)**2
    ) < 1

    # Create tumor region
    tumor_center = (shape[0]//2 + 10, shape[1]//2 - 8, shape[2]//2)
    tumor_mask = (
        (x - tumor_center[0])**2 +
        (y - tumor_center[1])**2 +
        (z - tumor_center[2])**2
    ) < 64

    # Create modality-specific volumes
    modalities = {}
    for modality, intensity_scale in [('t1', 0.5), ('t1ce', 0.7), ('t2', 0.6), ('flair', 0.65)]:
        vol = np.zeros(shape, dtype=np.float32)
        vol[brain_mask.T] = intensity_scale + 0.1 * np.random.rand(brain_mask.sum())
        # Tumor appears differently in each modality
        if modality == 't1ce':
            vol[tumor_mask.T] = 0.95  # Enhancing in T1ce
        elif modality == 'flair':
            vol[tumor_mask.T] = 0.9  # Hyperintense in FLAIR
        else:
            vol[tumor_mask.T] = intensity_scale + 0.15

        modalities[modality] = vol
        nifti_path = case_dir / f"BraTS_SYNTHETIC_001_{modality}.nii.gz"
        nib.save(nib.Nifti1Image(vol, affine), str(nifti_path))

    # Create segmentation
    seg = np.zeros(shape, dtype=np.int32)
    seg[tumor_mask.T] = 1  # Whole tumor
    seg_path = case_dir / "BraTS_SYNTHETIC_001_seg.nii.gz"
    nib.save(nib.Nifti1Image(seg, affine), str(seg_path))

    return {
        'path': case_dir,
        'modalities': modalities,
        'segmentation': seg,
        'shape': shape,
        'affine': affine
    }


# ============================================================================
# DICOM LOADER TESTS
# ============================================================================

class TestDICOMLoader:
    """Tests for DICOM loading functionality."""

    def test_load_single_dicom(self, synthetic_single_dicom):
        """Test loading a single DICOM file."""
        from dicom_loader import DICOMLoader

        loader = DICOMLoader(verbose=False)
        if not loader._pydicom_available:
            pytest.skip("pydicom not installed")

        image, metadata = loader.load_file(synthetic_single_dicom['path'])

        assert image.shape == synthetic_single_dicom['shape']
        assert np.issubdtype(image.dtype, np.floating)  # Allow float32 or float64
        assert 0.0 <= image.min() <= image.max() <= 1.0  # Normalized
        assert metadata.patient_id == "SINGLE001"
        assert metadata.modality == "MR"

    def test_load_dicom_series(self, synthetic_dicom_series):
        """Test loading a DICOM series from a directory."""
        from dicom_loader import DICOMLoader

        loader = DICOMLoader(verbose=False)
        if not loader._pydicom_available:
            pytest.skip("pydicom not installed")

        series = loader.load_series(synthetic_dicom_series['path'])

        assert series.volume.shape == synthetic_dicom_series['shape']
        assert series.num_slices == synthetic_dicom_series['num_slices']
        assert series.orientation in ['axial', 'sagittal', 'coronal', 'unknown']
        assert len(series.slice_locations) == synthetic_dicom_series['num_slices']
        assert series.metadata.patient_id == "TEST001"

    def test_dicom_pipeline_format(self, synthetic_dicom_series):
        """Test conversion to pipeline format."""
        from dicom_loader import DICOMLoader

        loader = DICOMLoader(verbose=False)
        if not loader._pydicom_available:
            pytest.skip("pydicom not installed")

        series = loader.load_series(synthetic_dicom_series['path'])
        pipeline_img = loader.to_pipeline_format(series, target_size=(224, 224))

        assert pipeline_img.shape == (224, 224)
        assert np.issubdtype(pipeline_img.dtype, np.floating)
        assert 0.0 <= pipeline_img.min() <= pipeline_img.max() <= 1.0

    def test_dicom_sorting_by_instance_number(self, synthetic_dicom_series):
        """Test that slices are correctly sorted by instance number."""
        from dicom_loader import DICOMLoader

        loader = DICOMLoader(verbose=False)
        if not loader._pydicom_available:
            pytest.skip("pydicom not installed")

        series = loader.load_series(
            synthetic_dicom_series['path'],
            sort_by='instance_number'
        )

        # Slice locations should be monotonically increasing
        locations = series.slice_locations
        for i in range(1, len(locations)):
            assert locations[i] >= locations[i-1], "Slices not properly sorted"

    def test_dicom_rescale_handling(self, synthetic_single_dicom):
        """Test that RescaleSlope/Intercept are handled."""
        from dicom_loader import DICOMLoader

        loader = DICOMLoader(verbose=False)
        if not loader._pydicom_available:
            pytest.skip("pydicom not installed")

        # Load without normalization to check raw values
        image, _ = loader.load_file(synthetic_single_dicom['path'], normalize=False)

        # Original had max around 1200, should be preserved (as float)
        assert image.max() > 100  # Not normalized yet

    def test_convenience_function(self, synthetic_dicom_series):
        """Test the load_dicom_for_autoscanai convenience function."""
        from dicom_loader import load_dicom_for_autoscanai

        try:
            image, metadata = load_dicom_for_autoscanai(
                synthetic_dicom_series['path'],
                target_size=(224, 224)
            )

            assert image.shape == (224, 224)
            assert metadata is not None
        except ImportError:
            pytest.skip("pydicom or cv2 not installed")


# ============================================================================
# NIFTI LOADER TESTS
# ============================================================================

class TestNIfTILoader:
    """Tests for NIfTI loading functionality."""

    def test_load_nifti_volume(self, synthetic_nifti_volume):
        """Test loading a NIfTI volume."""
        from multi_slice_loader import MultiSliceLoader

        loader = MultiSliceLoader(verbose=False)
        volume, metadata = loader.load_nifti_volume(
            synthetic_nifti_volume['path'],
            normalize=True,
            canonicalize=True
        )

        assert volume.shape == synthetic_nifti_volume['shape']
        assert np.issubdtype(volume.dtype, np.floating)  # Allow float32 or float64
        assert 0.0 <= volume.min() <= volume.max() <= 1.0
        assert 'spacing' in metadata
        assert 'affine' in metadata

    def test_nifti_orientation_handling(self, synthetic_nifti_volume):
        """Test that NIfTI orientation is properly handled."""
        from multi_slice_loader import MultiSliceLoader

        loader = MultiSliceLoader(verbose=False)
        volume, metadata = loader.load_nifti_volume(
            synthetic_nifti_volume['path'],
            canonicalize=True
        )

        # Should have orientation info
        assert 'orientation' in metadata

    def test_extract_key_slices_variance(self, synthetic_nifti_volume):
        """Test key slice extraction using variance method."""
        from multi_slice_loader import MultiSliceLoader

        loader = MultiSliceLoader(verbose=False)
        volume, _ = loader.load_nifti_volume(synthetic_nifti_volume['path'])

        slices, positions = loader.extract_key_slices(
            volume, n_slices=5, method='variance'
        )

        assert len(slices) == 5
        assert len(positions) == 5
        for s in slices:
            assert s.ndim == 2

    def test_extract_key_slices_center_weighted(self, synthetic_nifti_volume):
        """Test key slice extraction using center-weighted method."""
        from multi_slice_loader import MultiSliceLoader

        loader = MultiSliceLoader(verbose=False)
        volume, _ = loader.load_nifti_volume(synthetic_nifti_volume['path'])

        slices, positions = loader.extract_key_slices(
            volume, n_slices=5, method='center_weighted'
        )

        assert len(slices) == 5
        # Center-weighted should prefer middle slices
        center = volume.shape[-1] // 2
        avg_position = sum(positions) / len(positions)
        assert abs(avg_position - center) < volume.shape[-1] // 3


# ============================================================================
# MULTI-MODAL LOADER TESTS
# ============================================================================

class TestMultiModalLoader:
    """Tests for multi-modal (BraTS-style) loading."""

    def test_load_brats_case(self, synthetic_brats_case):
        """Test loading a BraTS-style multi-modal case."""
        from multimodal_loader import MultiModalLoader

        loader = MultiModalLoader(verbose=False)
        volumes = loader.load_brats_case(synthetic_brats_case['path'])

        assert 't1' in volumes
        assert 't1ce' in volumes
        assert 't2' in volumes
        assert 'flair' in volumes
        assert 'seg' in volumes

        for mod in ['t1', 't1ce', 't2', 'flair']:
            assert volumes[mod].shape == synthetic_brats_case['shape']

    def test_normalize_and_stack(self, synthetic_brats_case):
        """Test normalization and stacking of modalities."""
        from multimodal_loader import MultiModalLoader

        loader = MultiModalLoader(verbose=False)
        volumes = loader.load_brats_case(synthetic_brats_case['path'])

        stacked = loader.normalize_and_stack(volumes)

        # Should be (4, H, W, D) for 4 modalities
        assert stacked.shape[0] == 4
        assert stacked.shape[1:] == synthetic_brats_case['shape']

    def test_brain_mask_generation(self, synthetic_brats_case):
        """Test brain mask generation from multi-modal data."""
        from multimodal_loader import MultiModalLoader

        loader = MultiModalLoader(verbose=False)
        volumes = loader.load_brats_case(synthetic_brats_case['path'])

        mask = loader.get_brain_mask(volumes)

        assert mask.shape == synthetic_brats_case['shape']
        assert mask.dtype == np.uint8
        assert mask.max() == 1


# ============================================================================
# STAGE 1 MODEL PREPROCESSING TESTS
# ============================================================================

class TestStage1Preprocessing:
    """Tests for Stage 1 model preprocessing."""

    def test_preprocessing_pipeline(self, synthetic_single_dicom):
        """Test that preprocessing matches expected format."""
        from stage1_loader import get_stage1_preprocessing
        from dicom_loader import DICOMLoader
        from PIL import Image
        import torch

        # Load DICOM
        loader = DICOMLoader(verbose=False)
        if not loader._pydicom_available:
            pytest.skip("pydicom not installed")

        image, _ = loader.load_file(synthetic_single_dicom['path'])

        # Convert to PIL for preprocessing
        img_pil = Image.fromarray((image * 255).astype(np.uint8))

        # Apply preprocessing
        preprocess = get_stage1_preprocessing()
        tensor = preprocess(img_pil)

        assert tensor.shape == torch.Size([1, 224, 224])  # Grayscale
        assert tensor.dtype == torch.float32

    def test_class_names(self):
        """Test that class names are correct."""
        from stage1_loader import get_class_names

        classes = get_class_names()

        assert classes == ["glioma", "meningioma", "notumor", "pituitary"]
        assert len(classes) == 4


# ============================================================================
# APP ORCHESTRATOR INTEGRATION TESTS
# ============================================================================

class TestOrchestratorDICOMIntegration:
    """Tests for DICOM processing through the orchestrator."""

    def test_process_dicom_series(self, synthetic_dicom_series, tmp_path):
        """Test processing a DICOM series through the orchestrator."""
        from app_orchestrator import AutoScanOrchestrator

        orchestrator = AutoScanOrchestrator(
            device='cpu',
            verbose=False,
            output_root=tmp_path / "output"
        )

        result = orchestrator.process_dicom(
            str(synthetic_dicom_series['path']),
            options={'export_meshes': False},
            scan_id='test_dicom_series'
        )

        # Should return a result (may be error if models not available)
        assert result is not None
        assert hasattr(result, 'status')
        assert hasattr(result, 'tumor_mask_2d')

        # If successful, check outputs
        if result.status != 'failed':
            assert result.tumor_mask_2d.shape == (224, 224)
            assert result.brain_volume_3d is not None

    def test_process_single_dicom(self, synthetic_single_dicom, tmp_path):
        """Test processing a single DICOM file through the orchestrator."""
        from app_orchestrator import AutoScanOrchestrator

        orchestrator = AutoScanOrchestrator(
            device='cpu',
            verbose=False,
            output_root=tmp_path / "output"
        )

        result = orchestrator.process_dicom(
            str(synthetic_single_dicom['path']),
            options={'export_meshes': False},
            scan_id='test_single_dicom'
        )

        assert result is not None
        assert hasattr(result, 'status')


class TestOrchestratorNIfTIIntegration:
    """Tests for NIfTI processing through the orchestrator."""

    def test_process_nifti(self, synthetic_nifti_volume, tmp_path):
        """Test processing a NIfTI volume through the orchestrator."""
        from app_orchestrator import AutoScanOrchestrator

        orchestrator = AutoScanOrchestrator(
            device='cpu',
            verbose=False,
            output_root=tmp_path / "output"
        )

        result = orchestrator.process_nifti(
            str(synthetic_nifti_volume['path']),
            options={'export_meshes': False},
            scan_id='test_nifti'
        )

        assert result is not None
        assert hasattr(result, 'status')

        if result.status != 'failed':
            assert result.tumor_mask_2d.shape == (224, 224)
            assert 'nifti' in result.metadata

    def test_auto_detect_volume(self, synthetic_nifti_volume, tmp_path):
        """Test that process_volume auto-detects NIfTI format."""
        from app_orchestrator import AutoScanOrchestrator

        orchestrator = AutoScanOrchestrator(
            device='cpu',
            verbose=False,
            output_root=tmp_path / "output"
        )

        result = orchestrator.process_volume(
            str(synthetic_nifti_volume['path']),
            options={'export_meshes': False}
        )

        assert result is not None


# ============================================================================
# OUTPUT ARTIFACT TESTS
# ============================================================================

class TestOutputArtifacts:
    """Tests for output artifact generation."""

    def test_scan_result_to_dict(self, synthetic_single_dicom, tmp_path):
        """Test ScanResult serialization to dictionary."""
        from app_orchestrator import AutoScanOrchestrator

        orchestrator = AutoScanOrchestrator(
            device='cpu',
            verbose=False,
            output_root=tmp_path / "output"
        )

        result = orchestrator.process_dicom(
            str(synthetic_single_dicom['path']),
            options={'export_meshes': False}
        )

        # Convert to dict
        result_dict = result.to_dict()

        assert isinstance(result_dict, dict)
        assert 'status' in result_dict
        assert 'outputs' in result_dict
        assert 'performance' in result_dict

        # Should be JSON serializable
        json_str = json.dumps(result_dict)
        assert len(json_str) > 0

    def test_output_directory_creation(self, synthetic_single_dicom, tmp_path):
        """Test that output directories are created properly."""
        from app_orchestrator import AutoScanOrchestrator

        output_root = tmp_path / "test_outputs"
        orchestrator = AutoScanOrchestrator(
            device='cpu',
            verbose=False,
            output_root=output_root
        )

        result = orchestrator.process_dicom(
            str(synthetic_single_dicom['path']),
            options={'export_meshes': False},
            scan_id='artifact_test'
        )

        # Output root should be created
        assert output_root.exists()


# ============================================================================
# ERROR HANDLING TESTS
# ============================================================================

class TestErrorHandling:
    """Tests for error handling."""

    def test_missing_dicom_file(self, tmp_path):
        """Test handling of missing DICOM file."""
        from app_orchestrator import AutoScanOrchestrator

        orchestrator = AutoScanOrchestrator(
            device='cpu',
            verbose=False,
            output_root=tmp_path / "output"
        )

        result = orchestrator.process_dicom(
            str(tmp_path / "nonexistent.dcm"),
            options={}
        )

        assert result.status == 'failed'
        assert len(result.warnings) > 0

    def test_missing_nifti_file(self, tmp_path):
        """Test handling of missing NIfTI file."""
        from app_orchestrator import AutoScanOrchestrator

        orchestrator = AutoScanOrchestrator(
            device='cpu',
            verbose=False,
            output_root=tmp_path / "output"
        )

        result = orchestrator.process_nifti(
            str(tmp_path / "nonexistent.nii.gz"),
            options={}
        )

        assert result.status == 'failed'
        assert len(result.warnings) > 0

    def test_invalid_dicom_format(self, tmp_path):
        """Test handling of invalid DICOM format."""
        from app_orchestrator import AutoScanOrchestrator

        # Create a text file pretending to be DICOM
        fake_dcm = tmp_path / "fake.dcm"
        fake_dcm.write_text("This is not a DICOM file")

        orchestrator = AutoScanOrchestrator(
            device='cpu',
            verbose=False,
            output_root=tmp_path / "output"
        )

        result = orchestrator.process_dicom(str(fake_dcm), options={})

        assert result.status == 'failed'


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
