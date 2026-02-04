"""
DICOM Loader for AutoScanAI

Provides comprehensive DICOM support for medical imaging workflows:
- Single DICOM file loading
- Multi-slice DICOM series loading
- Metadata extraction
- Conversion to numpy arrays for pipeline processing
- NIfTI export capability

Author: AutoScanAI Team
"""

import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple, Union
from dataclasses import dataclass, field
import warnings
import logging

# Setup logging
logger = logging.getLogger(__name__)


@dataclass
class DICOMMetadata:
    """
    Structured DICOM metadata container.

    Contains patient info, study info, series info, and acquisition parameters.
    Sensitive fields can be anonymized.
    """
    # Patient Info
    patient_id: Optional[str] = None
    patient_name: Optional[str] = None
    patient_age: Optional[str] = None
    patient_sex: Optional[str] = None
    patient_birth_date: Optional[str] = None

    # Study Info
    study_id: Optional[str] = None
    study_date: Optional[str] = None
    study_time: Optional[str] = None
    study_description: Optional[str] = None
    accession_number: Optional[str] = None
    referring_physician: Optional[str] = None

    # Series Info
    series_number: Optional[int] = None
    series_description: Optional[str] = None
    modality: Optional[str] = None
    body_part: Optional[str] = None

    # Acquisition Parameters
    slice_thickness: Optional[float] = None
    pixel_spacing: Optional[Tuple[float, float]] = None
    image_position: Optional[Tuple[float, float, float]] = None
    image_orientation: Optional[Tuple[float, ...]] = None
    rows: Optional[int] = None
    columns: Optional[int] = None
    bits_allocated: Optional[int] = None
    bits_stored: Optional[int] = None

    # MRI-specific
    magnetic_field_strength: Optional[float] = None
    sequence_name: Optional[str] = None
    repetition_time: Optional[float] = None
    echo_time: Optional[float] = None
    flip_angle: Optional[float] = None

    # Manufacturer Info
    manufacturer: Optional[str] = None
    manufacturer_model: Optional[str] = None
    station_name: Optional[str] = None
    software_version: Optional[str] = None

    # Additional metadata
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            'patient': {
                'id': self.patient_id,
                'name': self.patient_name,
                'age': self.patient_age,
                'sex': self.patient_sex,
                'birth_date': self.patient_birth_date,
            },
            'study': {
                'id': self.study_id,
                'date': self.study_date,
                'time': self.study_time,
                'description': self.study_description,
                'accession_number': self.accession_number,
                'referring_physician': self.referring_physician,
            },
            'series': {
                'number': self.series_number,
                'description': self.series_description,
                'modality': self.modality,
                'body_part': self.body_part,
            },
            'acquisition': {
                'slice_thickness': self.slice_thickness,
                'pixel_spacing': self.pixel_spacing,
                'rows': self.rows,
                'columns': self.columns,
                'bits_allocated': self.bits_allocated,
            },
            'mri': {
                'field_strength': self.magnetic_field_strength,
                'sequence': self.sequence_name,
                'tr': self.repetition_time,
                'te': self.echo_time,
                'flip_angle': self.flip_angle,
            },
            'device': {
                'manufacturer': self.manufacturer,
                'model': self.manufacturer_model,
                'station': self.station_name,
                'software': self.software_version,
            },
            'extra': self.extra
        }

    def anonymize(self) -> 'DICOMMetadata':
        """Return anonymized copy with patient identifiers removed."""
        return DICOMMetadata(
            # Anonymized patient info
            patient_id="ANON",
            patient_name="ANONYMOUS",
            patient_age=self.patient_age,  # Age is often useful clinically
            patient_sex=self.patient_sex,
            patient_birth_date=None,

            # Study info (anonymized)
            study_id="ANON_STUDY",
            study_date=self.study_date,  # Date may be needed for temporal analysis
            study_time=None,
            study_description=self.study_description,
            accession_number=None,
            referring_physician=None,

            # Series info (keep)
            series_number=self.series_number,
            series_description=self.series_description,
            modality=self.modality,
            body_part=self.body_part,

            # Acquisition parameters (keep all)
            slice_thickness=self.slice_thickness,
            pixel_spacing=self.pixel_spacing,
            image_position=self.image_position,
            image_orientation=self.image_orientation,
            rows=self.rows,
            columns=self.columns,
            bits_allocated=self.bits_allocated,
            bits_stored=self.bits_stored,

            # MRI-specific (keep all)
            magnetic_field_strength=self.magnetic_field_strength,
            sequence_name=self.sequence_name,
            repetition_time=self.repetition_time,
            echo_time=self.echo_time,
            flip_angle=self.flip_angle,

            # Manufacturer info (keep)
            manufacturer=self.manufacturer,
            manufacturer_model=self.manufacturer_model,
            station_name=None,
            software_version=self.software_version,

            extra=self.extra
        )


@dataclass
class DICOMSeries:
    """
    Container for a DICOM series (multi-slice volume).
    """
    volume: np.ndarray  # 3D array (H, W, D) or (D, H, W)
    metadata: DICOMMetadata
    slice_locations: List[float]
    file_paths: List[Path]
    spacing: Tuple[float, float, float]  # (row, col, slice) in mm
    orientation: str  # 'axial', 'sagittal', 'coronal', or 'oblique'

    @property
    def shape(self) -> Tuple[int, ...]:
        return self.volume.shape

    @property
    def num_slices(self) -> int:
        return self.volume.shape[-1] if len(self.volume.shape) == 3 else 1


class DICOMLoader:
    """
    DICOM file loader with comprehensive format support.

    Features:
    - Load single DICOM files
    - Load DICOM series from directory
    - Extract comprehensive metadata
    - Support for common MRI sequences
    - Graceful error handling

    Usage:
        loader = DICOMLoader()

        # Load single file
        image, metadata = loader.load_file("scan.dcm")

        # Load series from directory
        series = loader.load_series("dicom_folder/")

        # Convert to pipeline format
        numpy_array = loader.to_pipeline_format(series)
    """

    def __init__(self, verbose: bool = True):
        """
        Initialize DICOM loader.

        Args:
            verbose: Print progress messages
        """
        self.verbose = verbose
        self._pydicom_available = self._check_pydicom()

    def _check_pydicom(self) -> bool:
        """Check if pydicom is available."""
        try:
            import pydicom
            return True
        except ImportError:
            if self.verbose:
                logger.warning(
                    "pydicom not installed. Install with: pip install pydicom"
                )
            return False

    def load_file(
        self,
        file_path: Union[str, Path],
        normalize: bool = True
    ) -> Tuple[np.ndarray, DICOMMetadata]:
        """
        Load a single DICOM file.

        Args:
            file_path: Path to DICOM file
            normalize: Normalize pixel values to [0, 1]

        Returns:
            Tuple of (image_array, metadata)

        Raises:
            ImportError: If pydicom is not installed
            FileNotFoundError: If file doesn't exist
            ValueError: If file is not valid DICOM
        """
        if not self._pydicom_available:
            raise ImportError(
                "pydicom is required for DICOM support. "
                "Install with: pip install pydicom"
            )

        import pydicom
        from pydicom.pixel_data_handlers.util import apply_modality_lut, apply_voi_lut

        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"DICOM file not found: {file_path}")

        if self.verbose:
            logger.info(f"Loading DICOM file: {file_path}")

        # Read DICOM file
        try:
            dcm = pydicom.dcmread(str(file_path))
        except Exception as e:
            raise ValueError(f"Failed to read DICOM file: {e}")

        # Extract pixel data
        try:
            pixel_array = dcm.pixel_array.astype(np.float32)

            # Apply modality LUT (Rescale Slope/Intercept)
            try:
                pixel_array = apply_modality_lut(pixel_array, dcm)
            except Exception:
                pass  # Use raw values if LUT fails

            # Apply VOI LUT (Window Center/Width)
            try:
                pixel_array = apply_voi_lut(pixel_array, dcm)
            except Exception:
                pass  # Use raw values if LUT fails

        except Exception as e:
            raise ValueError(f"Failed to extract pixel data: {e}")

        # Normalize if requested
        if normalize:
            pixel_min = pixel_array.min()
            pixel_max = pixel_array.max()
            if pixel_max > pixel_min:
                pixel_array = (pixel_array - pixel_min) / (pixel_max - pixel_min)
            else:
                pixel_array = np.zeros_like(pixel_array)

        # Extract metadata
        metadata = self._extract_metadata(dcm)

        return pixel_array, metadata

    def load_series(
        self,
        directory: Union[str, Path],
        pattern: str = "*.dcm",
        normalize: bool = True,
        sort_by: str = "instance_number"
    ) -> DICOMSeries:
        """
        Load a DICOM series from a directory.

        Args:
            directory: Directory containing DICOM files
            pattern: Glob pattern for DICOM files (default: *.dcm)
            normalize: Normalize pixel values to [0, 1]
            sort_by: Sort slices by 'instance_number', 'slice_location', or 'filename'

        Returns:
            DICOMSeries object with volume and metadata
        """
        if not self._pydicom_available:
            raise ImportError(
                "pydicom is required for DICOM support. "
                "Install with: pip install pydicom"
            )

        import pydicom

        directory = Path(directory)
        if not directory.exists():
            raise FileNotFoundError(f"Directory not found: {directory}")

        # Find DICOM files
        dicom_files = list(directory.glob(pattern))

        # Also try without extension (common in DICOM)
        if not dicom_files:
            dicom_files = [
                f for f in directory.iterdir()
                if f.is_file() and not f.suffix.lower() in ['.txt', '.xml', '.json', '.md']
            ]

        if not dicom_files:
            raise ValueError(f"No DICOM files found in {directory}")

        if self.verbose:
            logger.info(f"Found {len(dicom_files)} DICOM files in {directory}")

        # Load all slices
        slices_data = []
        for file_path in dicom_files:
            try:
                dcm = pydicom.dcmread(str(file_path))
                if hasattr(dcm, 'pixel_array'):
                    slices_data.append({
                        'dcm': dcm,
                        'path': file_path,
                        'instance_number': getattr(dcm, 'InstanceNumber', 0),
                        'slice_location': getattr(dcm, 'SliceLocation', 0.0),
                    })
            except Exception as e:
                if self.verbose:
                    logger.warning(f"Skipping {file_path}: {e}")

        if not slices_data:
            raise ValueError("No valid DICOM slices found")

        # Sort slices
        if sort_by == 'instance_number':
            slices_data.sort(key=lambda x: x['instance_number'])
        elif sort_by == 'slice_location':
            slices_data.sort(key=lambda x: x['slice_location'])
        elif sort_by == 'filename':
            slices_data.sort(key=lambda x: x['path'].name)

        # Stack into volume
        pixel_arrays = []
        slice_locations = []
        file_paths = []

        for slice_info in slices_data:
            dcm = slice_info['dcm']
            pixel_array = dcm.pixel_array.astype(np.float32)
            pixel_arrays.append(pixel_array)
            slice_locations.append(slice_info['slice_location'])
            file_paths.append(slice_info['path'])

        volume = np.stack(pixel_arrays, axis=-1)  # (H, W, D)

        # Normalize if requested
        if normalize:
            vol_min = volume.min()
            vol_max = volume.max()
            if vol_max > vol_min:
                volume = (volume - vol_min) / (vol_max - vol_min)

        # Extract metadata from first slice
        first_dcm = slices_data[0]['dcm']
        metadata = self._extract_metadata(first_dcm)

        # Calculate spacing
        pixel_spacing = getattr(first_dcm, 'PixelSpacing', [1.0, 1.0])
        slice_thickness = getattr(first_dcm, 'SliceThickness', 1.0)

        if len(slice_locations) > 1:
            # Calculate actual slice spacing from locations
            slice_spacing = abs(slice_locations[1] - slice_locations[0])
        else:
            slice_spacing = float(slice_thickness) if slice_thickness else 1.0

        spacing = (float(pixel_spacing[0]), float(pixel_spacing[1]), slice_spacing)

        # Determine orientation
        orientation = self._determine_orientation(first_dcm)

        return DICOMSeries(
            volume=volume,
            metadata=metadata,
            slice_locations=slice_locations,
            file_paths=file_paths,
            spacing=spacing,
            orientation=orientation
        )

    def _extract_metadata(self, dcm) -> DICOMMetadata:
        """Extract metadata from a DICOM dataset."""

        def safe_get(attr, default=None):
            """Safely get attribute from DICOM dataset."""
            try:
                value = getattr(dcm, attr, default)
                if value is not None:
                    # Convert to string if PersonName
                    if hasattr(value, 'family_name'):
                        return str(value)
                    return value
                return default
            except Exception:
                return default

        # Extract pixel spacing as tuple
        pixel_spacing = safe_get('PixelSpacing')
        if pixel_spacing is not None:
            try:
                pixel_spacing = (float(pixel_spacing[0]), float(pixel_spacing[1]))
            except Exception:
                pixel_spacing = None

        # Extract image position as tuple
        image_position = safe_get('ImagePositionPatient')
        if image_position is not None:
            try:
                image_position = tuple(float(x) for x in image_position)
            except Exception:
                image_position = None

        # Extract image orientation as tuple
        image_orientation = safe_get('ImageOrientationPatient')
        if image_orientation is not None:
            try:
                image_orientation = tuple(float(x) for x in image_orientation)
            except Exception:
                image_orientation = None

        return DICOMMetadata(
            # Patient Info
            patient_id=safe_get('PatientID'),
            patient_name=safe_get('PatientName'),
            patient_age=safe_get('PatientAge'),
            patient_sex=safe_get('PatientSex'),
            patient_birth_date=safe_get('PatientBirthDate'),

            # Study Info
            study_id=safe_get('StudyID'),
            study_date=safe_get('StudyDate'),
            study_time=safe_get('StudyTime'),
            study_description=safe_get('StudyDescription'),
            accession_number=safe_get('AccessionNumber'),
            referring_physician=safe_get('ReferringPhysicianName'),

            # Series Info
            series_number=safe_get('SeriesNumber'),
            series_description=safe_get('SeriesDescription'),
            modality=safe_get('Modality'),
            body_part=safe_get('BodyPartExamined'),

            # Acquisition Parameters
            slice_thickness=safe_get('SliceThickness'),
            pixel_spacing=pixel_spacing,
            image_position=image_position,
            image_orientation=image_orientation,
            rows=safe_get('Rows'),
            columns=safe_get('Columns'),
            bits_allocated=safe_get('BitsAllocated'),
            bits_stored=safe_get('BitsStored'),

            # MRI-specific
            magnetic_field_strength=safe_get('MagneticFieldStrength'),
            sequence_name=safe_get('SequenceName'),
            repetition_time=safe_get('RepetitionTime'),
            echo_time=safe_get('EchoTime'),
            flip_angle=safe_get('FlipAngle'),

            # Manufacturer Info
            manufacturer=safe_get('Manufacturer'),
            manufacturer_model=safe_get('ManufacturerModelName'),
            station_name=safe_get('StationName'),
            software_version=safe_get('SoftwareVersions'),
        )

    def _determine_orientation(self, dcm) -> str:
        """Determine slice orientation from ImageOrientationPatient."""
        orientation = getattr(dcm, 'ImageOrientationPatient', None)

        if orientation is None:
            return 'unknown'

        try:
            # ImageOrientationPatient contains direction cosines
            # First 3 values: row direction, Last 3 values: column direction
            row_cosine = np.array([float(x) for x in orientation[:3]])
            col_cosine = np.array([float(x) for x in orientation[3:]])

            # Normal to the slice plane
            slice_normal = np.cross(row_cosine, col_cosine)

            # Determine which axis is most aligned with slice normal
            abs_normal = np.abs(slice_normal)
            max_idx = np.argmax(abs_normal)

            if max_idx == 2:  # Z-axis (superior-inferior)
                return 'axial'
            elif max_idx == 0:  # X-axis (left-right)
                return 'sagittal'
            elif max_idx == 1:  # Y-axis (anterior-posterior)
                return 'coronal'
            else:
                return 'oblique'

        except Exception:
            return 'unknown'

    def to_pipeline_format(
        self,
        data: Union[np.ndarray, DICOMSeries],
        target_size: Tuple[int, int] = (224, 224),
        slice_index: Optional[int] = None
    ) -> np.ndarray:
        """
        Convert DICOM data to AutoScanAI pipeline format.

        Args:
            data: DICOM image array or DICOMSeries
            target_size: Target size for resizing (default 224x224)
            slice_index: Specific slice to extract (for 3D volumes)
                        If None, uses middle slice

        Returns:
            Numpy array ready for pipeline (H, W) normalized to [0, 1]
        """
        import cv2

        if isinstance(data, DICOMSeries):
            volume = data.volume
        else:
            volume = data

        # Handle 3D volumes
        if volume.ndim == 3:
            if slice_index is None:
                slice_index = volume.shape[-1] // 2
            image = volume[:, :, slice_index]
        else:
            image = volume

        # Ensure float32
        image = image.astype(np.float32)

        # Normalize to [0, 1] if not already
        if image.max() > 1.0:
            image = (image - image.min()) / (image.max() - image.min() + 1e-8)

        # Resize to target size
        if image.shape[:2] != target_size:
            image = cv2.resize(image, target_size, interpolation=cv2.INTER_LINEAR)

        return image

    def to_nifti(
        self,
        series: DICOMSeries,
        output_path: Union[str, Path],
        compress: bool = True
    ) -> Path:
        """
        Export DICOM series to NIfTI format.

        Args:
            series: DICOMSeries to export
            output_path: Output path for NIfTI file
            compress: Use gzip compression (.nii.gz)

        Returns:
            Path to saved NIfTI file
        """
        try:
            import nibabel as nib
        except ImportError:
            raise ImportError(
                "nibabel is required for NIfTI export. "
                "Install with: pip install nibabel"
            )

        output_path = Path(output_path)

        # Ensure correct extension
        if compress and not output_path.suffix == '.gz':
            output_path = output_path.with_suffix('.nii.gz')
        elif not compress and output_path.suffix != '.nii':
            output_path = output_path.with_suffix('.nii')

        # Create affine matrix from spacing
        spacing = series.spacing
        affine = np.diag([spacing[0], spacing[1], spacing[2], 1.0])

        # Create NIfTI image
        nifti_img = nib.Nifti1Image(series.volume, affine)

        # Save
        nib.save(nifti_img, str(output_path))

        if self.verbose:
            logger.info(f"Saved NIfTI to: {output_path}")

        return output_path


def load_dicom_for_autoscanai(
    path: Union[str, Path],
    target_size: Tuple[int, int] = (224, 224)
) -> Tuple[np.ndarray, DICOMMetadata]:
    """
    Convenience function to load DICOM and prepare for AutoScanAI pipeline.

    Args:
        path: Path to DICOM file or directory
        target_size: Target size for output image

    Returns:
        Tuple of (image_array, metadata)

    Example:
        image, metadata = load_dicom_for_autoscanai("scan.dcm")
        # Now pass image to orchestrator
    """
    loader = DICOMLoader(verbose=False)
    path = Path(path)

    if path.is_file():
        # Single file
        image, metadata = loader.load_file(path)
    elif path.is_dir():
        # Directory (series)
        series = loader.load_series(path)
        image = loader.to_pipeline_format(series, target_size)
        metadata = series.metadata
    else:
        raise FileNotFoundError(f"Path not found: {path}")

    # Resize to target size
    if image.shape[:2] != target_size:
        import cv2
        image = cv2.resize(image, target_size, interpolation=cv2.INTER_LINEAR)

    return image, metadata


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == "__main__":
    print("DICOM Loader for AutoScanAI")
    print("="*60)

    # Example 1: Load single file
    print("\nExample 1: Load single DICOM file")
    print("-" * 40)
    print("""
    from dicom_loader import DICOMLoader

    loader = DICOMLoader()
    image, metadata = loader.load_file("scan.dcm")

    print(f"Image shape: {image.shape}")
    print(f"Patient ID: {metadata.patient_id}")
    print(f"Modality: {metadata.modality}")
    """)

    # Example 2: Load series
    print("\nExample 2: Load DICOM series from directory")
    print("-" * 40)
    print("""
    from dicom_loader import DICOMLoader

    loader = DICOMLoader()
    series = loader.load_series("dicom_folder/")

    print(f"Volume shape: {series.shape}")
    print(f"Spacing: {series.spacing}")
    print(f"Orientation: {series.orientation}")

    # Export to NIfTI
    loader.to_nifti(series, "output.nii.gz")
    """)

    # Example 3: Integration with AutoScanAI
    print("\nExample 3: Integration with AutoScanAI pipeline")
    print("-" * 40)
    print("""
    from dicom_loader import load_dicom_for_autoscanai
    from app_orchestrator import AutoScanOrchestrator

    # Load DICOM
    image, metadata = load_dicom_for_autoscanai("scan.dcm")

    # Save as temporary PNG for pipeline
    from PIL import Image
    img_pil = Image.fromarray((image * 255).astype(np.uint8))
    img_pil.save("temp_scan.png")

    # Run through pipeline
    orchestrator = AutoScanOrchestrator()
    result = orchestrator.process_mri_scan(
        "temp_scan.png",
        options={'predicted_class': 'glioma'}
    )
    """)

    print("\n[INFO] Install pydicom with: pip install pydicom")
