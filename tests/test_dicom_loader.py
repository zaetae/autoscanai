"""
Tests for DICOM Loader module.

Tests cover:
- Module imports and initialization
- Metadata extraction
- Pipeline format conversion
- Error handling
"""

import sys
from pathlib import Path
import numpy as np
import pytest

# Add src to path
ROOT = Path(__file__).parent.parent.absolute()
sys.path.insert(0, str(ROOT / "src"))


class TestDICOMLoaderImports:
    """Test that DICOM loader module can be imported."""

    def test_import_dicom_loader(self):
        """Test basic import."""
        from dicom_loader import DICOMLoader
        assert DICOMLoader is not None

    def test_import_dicom_metadata(self):
        """Test metadata class import."""
        from dicom_loader import DICOMMetadata
        assert DICOMMetadata is not None

    def test_import_dicom_series(self):
        """Test series class import."""
        from dicom_loader import DICOMSeries
        assert DICOMSeries is not None

    def test_import_convenience_function(self):
        """Test convenience function import."""
        from dicom_loader import load_dicom_for_autoscanai
        assert load_dicom_for_autoscanai is not None


class TestDICOMMetadata:
    """Test DICOMMetadata dataclass."""

    def test_create_empty_metadata(self):
        """Test creating metadata with defaults."""
        from dicom_loader import DICOMMetadata

        metadata = DICOMMetadata()
        assert metadata.patient_id is None
        assert metadata.modality is None

    def test_create_metadata_with_values(self):
        """Test creating metadata with values."""
        from dicom_loader import DICOMMetadata

        metadata = DICOMMetadata(
            patient_id="TEST001",
            patient_name="Test Patient",
            modality="MR",
            series_description="T2 FLAIR"
        )

        assert metadata.patient_id == "TEST001"
        assert metadata.modality == "MR"

    def test_metadata_to_dict(self):
        """Test metadata serialization to dictionary."""
        from dicom_loader import DICOMMetadata

        metadata = DICOMMetadata(
            patient_id="TEST001",
            modality="MR"
        )

        d = metadata.to_dict()

        assert isinstance(d, dict)
        assert d['patient']['id'] == "TEST001"
        assert d['series']['modality'] == "MR"

    def test_metadata_anonymize(self):
        """Test metadata anonymization."""
        from dicom_loader import DICOMMetadata

        metadata = DICOMMetadata(
            patient_id="REAL_ID_123",
            patient_name="Real Patient Name",
            patient_age="045Y",
            modality="MR",
            slice_thickness=2.0
        )

        anon = metadata.anonymize()

        # Should be anonymized
        assert anon.patient_id == "ANON"
        assert anon.patient_name == "ANONYMOUS"
        assert anon.patient_birth_date is None

        # Should be preserved
        assert anon.patient_age == "045Y"
        assert anon.modality == "MR"
        assert anon.slice_thickness == 2.0


class TestDICOMLoader:
    """Test DICOMLoader class."""

    def test_loader_initialization(self):
        """Test loader initialization."""
        from dicom_loader import DICOMLoader

        loader = DICOMLoader(verbose=False)
        assert loader is not None
        assert loader.verbose is False

    def test_loader_pydicom_check(self):
        """Test pydicom availability check."""
        from dicom_loader import DICOMLoader

        loader = DICOMLoader(verbose=False)
        # Should be True if pydicom is installed
        assert isinstance(loader._pydicom_available, bool)

    def test_loader_missing_file_error(self):
        """Test error on missing file."""
        from dicom_loader import DICOMLoader

        loader = DICOMLoader(verbose=False)

        if not loader._pydicom_available:
            pytest.skip("pydicom not installed")

        with pytest.raises(FileNotFoundError):
            loader.load_file("/nonexistent/path/to/file.dcm")

    def test_loader_missing_directory_error(self):
        """Test error on missing directory."""
        from dicom_loader import DICOMLoader

        loader = DICOMLoader(verbose=False)

        if not loader._pydicom_available:
            pytest.skip("pydicom not installed")

        with pytest.raises(FileNotFoundError):
            loader.load_series("/nonexistent/directory/")


class TestPipelineConversion:
    """Test conversion to pipeline format."""

    def test_to_pipeline_format_2d(self):
        """Test 2D image conversion."""
        from dicom_loader import DICOMLoader

        loader = DICOMLoader(verbose=False)

        # Create dummy 2D array
        dummy_image = np.random.rand(512, 512).astype(np.float32)

        result = loader.to_pipeline_format(dummy_image, target_size=(224, 224))

        assert result.shape == (224, 224)
        assert result.dtype == np.float32
        assert result.min() >= 0.0
        assert result.max() <= 1.0

    def test_to_pipeline_format_3d(self):
        """Test 3D volume conversion."""
        from dicom_loader import DICOMLoader, DICOMSeries, DICOMMetadata

        loader = DICOMLoader(verbose=False)

        # Create dummy 3D volume
        dummy_volume = np.random.rand(256, 256, 32).astype(np.float32)
        metadata = DICOMMetadata()

        series = DICOMSeries(
            volume=dummy_volume,
            metadata=metadata,
            slice_locations=[float(i) for i in range(32)],
            file_paths=[Path(f"slice_{i}.dcm") for i in range(32)],
            spacing=(1.0, 1.0, 2.0),
            orientation='axial'
        )

        result = loader.to_pipeline_format(series, target_size=(224, 224))

        assert result.shape == (224, 224)
        assert result.dtype == np.float32

    def test_to_pipeline_format_specific_slice(self):
        """Test extraction of specific slice."""
        from dicom_loader import DICOMLoader

        loader = DICOMLoader(verbose=False)

        # Create dummy 3D volume
        dummy_volume = np.random.rand(256, 256, 32).astype(np.float32)
        # Mark slice 10 distinctly
        dummy_volume[:, :, 10] = 0.5

        result = loader.to_pipeline_format(
            dummy_volume,
            target_size=(224, 224),
            slice_index=10
        )

        assert result.shape == (224, 224)
        # Should be close to 0.5 since that slice was uniform
        assert 0.4 < result.mean() < 0.6


class TestDICOMSeries:
    """Test DICOMSeries dataclass."""

    def test_series_creation(self):
        """Test series creation."""
        from dicom_loader import DICOMSeries, DICOMMetadata

        volume = np.zeros((256, 256, 16), dtype=np.float32)
        metadata = DICOMMetadata(modality="MR")

        series = DICOMSeries(
            volume=volume,
            metadata=metadata,
            slice_locations=[float(i) for i in range(16)],
            file_paths=[Path(f"slice_{i}.dcm") for i in range(16)],
            spacing=(1.0, 1.0, 2.0),
            orientation='axial'
        )

        assert series.shape == (256, 256, 16)
        assert series.num_slices == 16
        assert series.orientation == 'axial'

    def test_series_properties(self):
        """Test series properties."""
        from dicom_loader import DICOMSeries, DICOMMetadata

        volume = np.ones((128, 128, 8), dtype=np.float32)
        metadata = DICOMMetadata()

        series = DICOMSeries(
            volume=volume,
            metadata=metadata,
            slice_locations=[0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0],
            file_paths=[Path(f"s{i}.dcm") for i in range(8)],
            spacing=(0.5, 0.5, 2.0),
            orientation='sagittal'
        )

        assert series.num_slices == 8
        assert series.spacing == (0.5, 0.5, 2.0)


class TestOrientationDetection:
    """Test orientation detection logic."""

    def test_determine_orientation_axial(self):
        """Test axial orientation detection."""
        from dicom_loader import DICOMLoader

        loader = DICOMLoader(verbose=False)

        # Axial: row along x, col along y, normal along z
        # [1, 0, 0, 0, 1, 0] -> normal = [0, 0, 1] -> axial

        class MockDCM:
            ImageOrientationPatient = [1, 0, 0, 0, 1, 0]

        orientation = loader._determine_orientation(MockDCM())
        assert orientation == 'axial'

    def test_determine_orientation_sagittal(self):
        """Test sagittal orientation detection."""
        from dicom_loader import DICOMLoader

        loader = DICOMLoader(verbose=False)

        # Sagittal: row along y, col along z, normal along x
        # [0, 1, 0, 0, 0, 1] -> normal = [1, 0, 0] -> sagittal

        class MockDCM:
            ImageOrientationPatient = [0, 1, 0, 0, 0, 1]

        orientation = loader._determine_orientation(MockDCM())
        assert orientation == 'sagittal'

    def test_determine_orientation_coronal(self):
        """Test coronal orientation detection."""
        from dicom_loader import DICOMLoader

        loader = DICOMLoader(verbose=False)

        # Coronal: row along x, col along z, normal along y
        # [1, 0, 0, 0, 0, 1] -> normal = [0, -1, 0] -> coronal

        class MockDCM:
            ImageOrientationPatient = [1, 0, 0, 0, 0, 1]

        orientation = loader._determine_orientation(MockDCM())
        assert orientation == 'coronal'

    def test_determine_orientation_missing(self):
        """Test handling of missing orientation."""
        from dicom_loader import DICOMLoader

        loader = DICOMLoader(verbose=False)

        class MockDCM:
            pass  # No ImageOrientationPatient

        orientation = loader._determine_orientation(MockDCM())
        assert orientation == 'unknown'


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
