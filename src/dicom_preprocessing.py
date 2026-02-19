#!/usr/bin/env python3
"""
DICOM Preprocessing Pipeline
=============================

Standardized DICOM preprocessing with proper handling of:
- Windowing (window center/width from DICOM tags or auto-detection)
- Rescale slope/intercept (Modality LUT)
- Photometric interpretation (MONOCHROME1 vs MONOCHROME2)
- Orientation (patient position, image orientation)
- Series normalization (consistent processing across slices)

Normalization Methods:
1. histeq   - Standard histogram equalization (global)
2. clahe    - Contrast Limited Adaptive Histogram Equalization (local)
3. p2p98    - Percentile 2-98 clipping with linear scaling

Automatic method selection based on image domain characteristics.

Author: AutoScanAI Team
"""

import logging
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union
import numpy as np
import cv2

logger = logging.getLogger(__name__)


# =============================================================================
# Constants and Enums
# =============================================================================

class NormalizationMethod(Enum):
    """Available normalization methods."""
    HISTEQ = "histeq"      # Global histogram equalization
    CLAHE = "clahe"        # Contrast Limited Adaptive Histogram Equalization
    P2P98 = "p2p98"        # Percentile 2-98 normalization
    AUTO = "auto"          # Automatic selection based on domain score


class PhotometricInterpretation(Enum):
    """DICOM photometric interpretation values."""
    MONOCHROME1 = "MONOCHROME1"  # 0 = white (inverted)
    MONOCHROME2 = "MONOCHROME2"  # 0 = black (standard)
    RGB = "RGB"
    PALETTE_COLOR = "PALETTE COLOR"
    YBR_FULL = "YBR_FULL"
    UNKNOWN = "UNKNOWN"


class PatientPosition(Enum):
    """Common patient positions."""
    HFS = "HFS"  # Head First Supine
    HFP = "HFP"  # Head First Prone
    FFS = "FFS"  # Feet First Supine
    FFP = "FFP"  # Feet First Prone
    UNKNOWN = "UNKNOWN"


# Default brain window settings (Hounsfield Units)
BRAIN_WINDOW_CENTER = 40
BRAIN_WINDOW_WIDTH = 80

# Subdural window (for detecting bleeds)
SUBDURAL_WINDOW_CENTER = 75
SUBDURAL_WINDOW_WIDTH = 215

# Bone window
BONE_WINDOW_CENTER = 600
BONE_WINDOW_WIDTH = 2800

# CLAHE parameters
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID_SIZE = (8, 8)


# =============================================================================
# Data Classes
# =============================================================================

@dataclass
class DICOMMetadata:
    """Extracted DICOM metadata relevant to preprocessing."""
    # Pixel value transformation
    rescale_slope: float = 1.0
    rescale_intercept: float = 0.0

    # Windowing
    window_center: Optional[float] = None
    window_width: Optional[float] = None

    # Photometric
    photometric_interpretation: PhotometricInterpretation = PhotometricInterpretation.MONOCHROME2
    bits_allocated: int = 16
    bits_stored: int = 12
    high_bit: int = 11
    pixel_representation: int = 0  # 0 = unsigned, 1 = signed

    # Orientation
    patient_position: PatientPosition = PatientPosition.UNKNOWN
    image_orientation_patient: Optional[List[float]] = None
    image_position_patient: Optional[List[float]] = None
    slice_location: Optional[float] = None

    # Series info
    series_instance_uid: Optional[str] = None
    instance_number: Optional[int] = None
    slice_thickness: Optional[float] = None
    pixel_spacing: Optional[Tuple[float, float]] = None

    # Modality
    modality: str = "MR"

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for logging."""
        return {
            "rescale_slope": self.rescale_slope,
            "rescale_intercept": self.rescale_intercept,
            "window_center": self.window_center,
            "window_width": self.window_width,
            "photometric_interpretation": self.photometric_interpretation.value,
            "bits_allocated": self.bits_allocated,
            "bits_stored": self.bits_stored,
            "pixel_representation": self.pixel_representation,
            "patient_position": self.patient_position.value,
            "modality": self.modality,
            "slice_thickness": self.slice_thickness,
            "pixel_spacing": self.pixel_spacing,
        }


@dataclass
class DomainScore:
    """Domain characteristics score for automatic method selection."""
    # Image statistics
    mean_intensity: float = 0.0
    std_intensity: float = 0.0
    intensity_range: float = 0.0
    histogram_entropy: float = 0.0

    # Contrast metrics
    michelson_contrast: float = 0.0
    rms_contrast: float = 0.0

    # Spatial metrics
    edge_density: float = 0.0
    high_freq_energy: float = 0.0

    # Noise estimation
    estimated_noise: float = 0.0
    snr_estimate: float = 0.0

    # Recommended method
    recommended_method: NormalizationMethod = NormalizationMethod.CLAHE
    confidence: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for logging."""
        return {
            "mean_intensity": round(self.mean_intensity, 4),
            "std_intensity": round(self.std_intensity, 4),
            "intensity_range": round(self.intensity_range, 4),
            "histogram_entropy": round(self.histogram_entropy, 4),
            "michelson_contrast": round(self.michelson_contrast, 4),
            "rms_contrast": round(self.rms_contrast, 4),
            "edge_density": round(self.edge_density, 4),
            "estimated_noise": round(self.estimated_noise, 4),
            "snr_estimate": round(self.snr_estimate, 4),
            "recommended_method": self.recommended_method.value,
            "confidence": round(self.confidence, 4),
        }


@dataclass
class PreprocessingResult:
    """Result of DICOM preprocessing."""
    # Output image
    image: np.ndarray

    # Method used
    normalization_method: NormalizationMethod

    # Metadata
    dicom_metadata: Optional[DICOMMetadata] = None
    domain_score: Optional[DomainScore] = None

    # Processing log
    processing_steps: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    # Source info
    source_path: Optional[str] = None
    original_shape: Optional[Tuple[int, int]] = None
    original_dtype: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for logging."""
        return {
            "normalization_method": self.normalization_method.value,
            "source_path": self.source_path,
            "original_shape": self.original_shape,
            "original_dtype": self.original_dtype,
            "processing_steps": self.processing_steps,
            "warnings": self.warnings,
            "dicom_metadata": self.dicom_metadata.to_dict() if self.dicom_metadata else None,
            "domain_score": self.domain_score.to_dict() if self.domain_score else None,
        }


# =============================================================================
# DICOM Metadata Extraction
# =============================================================================

def extract_dicom_metadata(ds) -> DICOMMetadata:
    """
    Extract preprocessing-relevant metadata from a pydicom dataset.

    Args:
        ds: pydicom.Dataset object

    Returns:
        DICOMMetadata with extracted values
    """
    meta = DICOMMetadata()

    # Rescale slope/intercept (Modality LUT)
    meta.rescale_slope = float(getattr(ds, 'RescaleSlope', 1.0))
    meta.rescale_intercept = float(getattr(ds, 'RescaleIntercept', 0.0))

    # Window center/width (may be multi-valued)
    wc = getattr(ds, 'WindowCenter', None)
    ww = getattr(ds, 'WindowWidth', None)
    if wc is not None:
        meta.window_center = float(wc[0]) if hasattr(wc, '__iter__') and not isinstance(wc, str) else float(wc)
    if ww is not None:
        meta.window_width = float(ww[0]) if hasattr(ww, '__iter__') and not isinstance(ww, str) else float(ww)

    # Photometric interpretation
    pi = getattr(ds, 'PhotometricInterpretation', 'MONOCHROME2')
    try:
        meta.photometric_interpretation = PhotometricInterpretation(pi)
    except ValueError:
        meta.photometric_interpretation = PhotometricInterpretation.UNKNOWN
        logger.warning(f"Unknown photometric interpretation: {pi}")

    # Bit depth
    meta.bits_allocated = int(getattr(ds, 'BitsAllocated', 16))
    meta.bits_stored = int(getattr(ds, 'BitsStored', 12))
    meta.high_bit = int(getattr(ds, 'HighBit', meta.bits_stored - 1))
    meta.pixel_representation = int(getattr(ds, 'PixelRepresentation', 0))

    # Patient position
    pp = getattr(ds, 'PatientPosition', None)
    if pp:
        try:
            meta.patient_position = PatientPosition(pp)
        except ValueError:
            meta.patient_position = PatientPosition.UNKNOWN

    # Image orientation
    iop = getattr(ds, 'ImageOrientationPatient', None)
    if iop is not None:
        meta.image_orientation_patient = [float(x) for x in iop]

    ipp = getattr(ds, 'ImagePositionPatient', None)
    if ipp is not None:
        meta.image_position_patient = [float(x) for x in ipp]

    meta.slice_location = float(getattr(ds, 'SliceLocation', 0)) if hasattr(ds, 'SliceLocation') else None

    # Series info
    meta.series_instance_uid = str(getattr(ds, 'SeriesInstanceUID', ''))
    meta.instance_number = int(getattr(ds, 'InstanceNumber', 0)) if hasattr(ds, 'InstanceNumber') else None
    meta.slice_thickness = float(getattr(ds, 'SliceThickness', 0)) if hasattr(ds, 'SliceThickness') else None

    ps = getattr(ds, 'PixelSpacing', None)
    if ps is not None:
        meta.pixel_spacing = (float(ps[0]), float(ps[1]))

    # Modality
    meta.modality = str(getattr(ds, 'Modality', 'MR'))

    return meta


def load_dicom_with_metadata(dicom_path: Union[str, Path]) -> Tuple[np.ndarray, DICOMMetadata]:
    """
    Load DICOM file and extract metadata.

    Args:
        dicom_path: Path to DICOM file

    Returns:
        Tuple of (pixel_array, metadata)
    """
    try:
        import pydicom
    except ImportError:
        raise ImportError("pydicom is required for DICOM processing. Install with: pip install pydicom")

    dicom_path = Path(dicom_path)
    ds = pydicom.dcmread(str(dicom_path))

    # Extract pixel array
    pixel_array = ds.pixel_array.astype(np.float32)

    # Extract metadata
    metadata = extract_dicom_metadata(ds)

    return pixel_array, metadata


# =============================================================================
# Pixel Value Transformations
# =============================================================================

def apply_rescale(
    pixel_array: np.ndarray,
    slope: float,
    intercept: float
) -> np.ndarray:
    """
    Apply rescale slope and intercept (Modality LUT).

    Converts stored pixel values to output units (e.g., Hounsfield Units for CT).
    Formula: output = pixel_value * slope + intercept

    Args:
        pixel_array: Raw pixel values
        slope: Rescale slope (default 1.0)
        intercept: Rescale intercept (default 0.0)

    Returns:
        Rescaled pixel array
    """
    if slope == 1.0 and intercept == 0.0:
        return pixel_array

    return pixel_array.astype(np.float32) * slope + intercept


def apply_windowing(
    pixel_array: np.ndarray,
    window_center: float,
    window_width: float
) -> np.ndarray:
    """
    Apply window/level (VOI LUT) transformation.

    Maps a range of pixel values to display range [0, 255].
    Values outside the window are clipped.

    Args:
        pixel_array: Input pixel values (typically in HU for CT)
        window_center: Window center (level)
        window_width: Window width

    Returns:
        Windowed image in range [0, 255] as uint8
    """
    # Calculate window bounds
    lower = window_center - window_width / 2
    upper = window_center + window_width / 2

    # Apply windowing with clipping
    windowed = np.clip(pixel_array, lower, upper)

    # Normalize to 0-255
    windowed = ((windowed - lower) / (upper - lower) * 255).astype(np.uint8)

    return windowed


def auto_window(pixel_array: np.ndarray, percentile_low: float = 1, percentile_high: float = 99) -> Tuple[float, float]:
    """
    Automatically determine window center/width from image statistics.

    Args:
        pixel_array: Input pixel values
        percentile_low: Lower percentile for window (default 1)
        percentile_high: Upper percentile for window (default 99)

    Returns:
        Tuple of (window_center, window_width)
    """
    p_low = np.percentile(pixel_array, percentile_low)
    p_high = np.percentile(pixel_array, percentile_high)

    window_width = p_high - p_low
    window_center = p_low + window_width / 2

    return window_center, window_width


def apply_photometric_correction(
    pixel_array: np.ndarray,
    photometric: PhotometricInterpretation
) -> np.ndarray:
    """
    Correct for photometric interpretation.

    MONOCHROME1: 0 = white (needs inversion)
    MONOCHROME2: 0 = black (standard, no change needed)

    Args:
        pixel_array: Input pixel array
        photometric: Photometric interpretation

    Returns:
        Corrected pixel array
    """
    if photometric == PhotometricInterpretation.MONOCHROME1:
        # Invert: 0 should be black, max should be white
        if pixel_array.dtype == np.uint8:
            return 255 - pixel_array
        else:
            return pixel_array.max() - pixel_array

    return pixel_array


# =============================================================================
# Orientation Handling
# =============================================================================

def get_orientation_transform(
    image_orientation_patient: Optional[List[float]],
    patient_position: PatientPosition
) -> Optional[str]:
    """
    Determine required orientation transform based on DICOM orientation tags.

    Args:
        image_orientation_patient: Direction cosines [row_x, row_y, row_z, col_x, col_y, col_z]
        patient_position: Patient position (HFS, HFP, etc.)

    Returns:
        Transform name ('flip_lr', 'flip_ud', 'rotate_90', etc.) or None
    """
    if image_orientation_patient is None:
        return None

    # Extract direction cosines
    row_cosines = np.array(image_orientation_patient[:3])
    col_cosines = np.array(image_orientation_patient[3:6])

    # Determine primary axes
    # Standard axial: row=[1,0,0] (L->R), col=[0,1,0] (P->A)
    row_axis = np.argmax(np.abs(row_cosines))
    col_axis = np.argmax(np.abs(col_cosines))

    transforms = []

    # Check if left-right flip needed
    if row_axis == 0 and row_cosines[0] < 0:
        transforms.append('flip_lr')

    # Check if anterior-posterior flip needed
    if col_axis == 1 and col_cosines[1] < 0:
        transforms.append('flip_ud')

    # Handle non-axial orientations (sagittal/coronal)
    if row_axis == 1 and col_axis == 2:
        # Sagittal
        transforms.append('sagittal')
    elif row_axis == 0 and col_axis == 2:
        # Coronal
        transforms.append('coronal')

    return transforms if transforms else None


def apply_orientation_transform(
    image: np.ndarray,
    transforms: Optional[List[str]]
) -> np.ndarray:
    """
    Apply orientation transforms to standardize image orientation.

    Args:
        image: Input image
        transforms: List of transforms to apply

    Returns:
        Transformed image
    """
    if transforms is None:
        return image

    result = image.copy()

    for transform in transforms:
        if transform == 'flip_lr':
            result = np.fliplr(result)
        elif transform == 'flip_ud':
            result = np.flipud(result)
        elif transform == 'rotate_90':
            result = np.rot90(result, k=1)
        elif transform == 'rotate_180':
            result = np.rot90(result, k=2)
        elif transform == 'rotate_270':
            result = np.rot90(result, k=3)
        elif transform in ('sagittal', 'coronal'):
            # For non-axial views, we might want to rotate
            # but this depends on the application
            pass

    return result


# =============================================================================
# Domain Score Computation
# =============================================================================

def compute_domain_score(image: np.ndarray) -> DomainScore:
    """
    Compute domain characteristics for automatic normalization method selection.

    Analyzes image statistics, contrast, noise, and spatial characteristics
    to recommend the best normalization method.

    Args:
        image: Input grayscale image (uint8 or float)

    Returns:
        DomainScore with metrics and recommendation
    """
    score = DomainScore()

    # Ensure uint8 for consistent analysis
    if image.dtype != np.uint8:
        img = ((image - image.min()) / (image.max() - image.min() + 1e-8) * 255).astype(np.uint8)
    else:
        img = image

    # Basic statistics
    score.mean_intensity = float(np.mean(img))
    score.std_intensity = float(np.std(img))
    score.intensity_range = float(img.max() - img.min())

    # Histogram entropy
    hist, _ = np.histogram(img.flatten(), bins=256, range=(0, 256))
    hist = hist / hist.sum() + 1e-10
    score.histogram_entropy = float(-np.sum(hist * np.log2(hist)))

    # Michelson contrast: (max - min) / (max + min)
    i_max, i_min = float(img.max()), float(img.min())
    score.michelson_contrast = (i_max - i_min) / (i_max + i_min + 1e-8)

    # RMS contrast
    score.rms_contrast = float(np.std(img) / (np.mean(img) + 1e-8))

    # Edge density (using Sobel)
    sobel_x = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
    edge_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
    score.edge_density = float(np.mean(edge_magnitude > np.percentile(edge_magnitude, 90)))

    # High frequency energy (using Laplacian)
    laplacian = cv2.Laplacian(img, cv2.CV_64F)
    score.high_freq_energy = float(np.var(laplacian))

    # Noise estimation (median absolute deviation in flat regions)
    # Use the Laplacian to identify flat regions
    flat_mask = np.abs(laplacian) < np.percentile(np.abs(laplacian), 25)
    if flat_mask.sum() > 100:
        flat_region = img[flat_mask]
        score.estimated_noise = float(np.median(np.abs(flat_region - np.median(flat_region))) * 1.4826)
    else:
        score.estimated_noise = float(np.std(img) * 0.1)  # Fallback estimate

    # SNR estimate
    signal = score.std_intensity
    noise = score.estimated_noise + 1e-8
    score.snr_estimate = signal / noise

    # Determine recommended method based on metrics
    score.recommended_method, score.confidence = _select_normalization_method(score)

    return score


def _select_normalization_method(score: DomainScore) -> Tuple[NormalizationMethod, float]:
    """
    Select best normalization method based on domain score.

    Decision logic:
    - High noise / low SNR -> CLAHE (preserves local contrast, reduces noise impact)
    - Low contrast / narrow histogram -> HISTEQ (global enhancement)
    - Already good contrast -> P2P98 (minimal modification)
    - High edge density -> CLAHE (preserves edges)

    Args:
        score: Computed domain score

    Returns:
        Tuple of (recommended_method, confidence)
    """
    # Scoring for each method
    method_scores = {
        NormalizationMethod.HISTEQ: 0.0,
        NormalizationMethod.CLAHE: 0.0,
        NormalizationMethod.P2P98: 0.0,
    }

    # Low contrast images benefit from histogram equalization
    if score.michelson_contrast < 0.3:
        method_scores[NormalizationMethod.HISTEQ] += 2.0
        method_scores[NormalizationMethod.CLAHE] += 1.5
    elif score.michelson_contrast < 0.5:
        method_scores[NormalizationMethod.HISTEQ] += 1.0
        method_scores[NormalizationMethod.CLAHE] += 1.5
    else:
        # Already good contrast
        method_scores[NormalizationMethod.P2P98] += 2.0

    # Low entropy (narrow histogram) -> needs equalization
    if score.histogram_entropy < 5.0:
        method_scores[NormalizationMethod.HISTEQ] += 1.5
        method_scores[NormalizationMethod.CLAHE] += 1.0
    elif score.histogram_entropy > 7.0:
        # Wide histogram, preserve it
        method_scores[NormalizationMethod.P2P98] += 1.5

    # High edge density -> CLAHE preserves local structure
    if score.edge_density > 0.15:
        method_scores[NormalizationMethod.CLAHE] += 2.0
        method_scores[NormalizationMethod.HISTEQ] -= 0.5  # Global eq can blur edges

    # Noisy images -> CLAHE handles noise better
    if score.snr_estimate < 5.0:
        method_scores[NormalizationMethod.CLAHE] += 1.5
        method_scores[NormalizationMethod.HISTEQ] -= 1.0  # Can amplify noise
    elif score.snr_estimate > 15.0:
        # Clean image
        method_scores[NormalizationMethod.P2P98] += 1.0

    # High frequency content -> CLAHE preserves detail
    if score.high_freq_energy > 500:
        method_scores[NormalizationMethod.CLAHE] += 1.0

    # Find best method
    best_method = max(method_scores, key=method_scores.get)
    best_score = method_scores[best_method]
    total_score = sum(method_scores.values())

    # Confidence is relative score
    confidence = best_score / (total_score + 1e-8)

    return best_method, confidence


# =============================================================================
# Normalization Methods
# =============================================================================

def normalize_histeq(image: np.ndarray) -> np.ndarray:
    """
    Apply global histogram equalization.

    Redistributes pixel intensities to achieve a uniform histogram.
    Good for globally enhancing contrast in low-contrast images.

    Args:
        image: Input grayscale image (uint8)

    Returns:
        Histogram-equalized image
    """
    if image.dtype != np.uint8:
        image = ((image - image.min()) / (image.max() - image.min() + 1e-8) * 255).astype(np.uint8)

    return cv2.equalizeHist(image)


def normalize_clahe(
    image: np.ndarray,
    clip_limit: float = CLAHE_CLIP_LIMIT,
    tile_grid_size: Tuple[int, int] = CLAHE_TILE_GRID_SIZE
) -> np.ndarray:
    """
    Apply Contrast Limited Adaptive Histogram Equalization.

    Performs local histogram equalization with contrast limiting.
    Better than global histeq for preserving local structure and handling noise.

    Args:
        image: Input grayscale image (uint8)
        clip_limit: Contrast limiting threshold (default 2.0)
        tile_grid_size: Size of grid for local regions (default 8x8)

    Returns:
        CLAHE-processed image
    """
    if image.dtype != np.uint8:
        image = ((image - image.min()) / (image.max() - image.min() + 1e-8) * 255).astype(np.uint8)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(image)


def normalize_p2p98(image: np.ndarray) -> np.ndarray:
    """
    Apply percentile 2-98 normalization.

    Clips extreme values at 2nd and 98th percentiles, then scales to [0, 255].
    Minimal modification, good for already well-contrasted images.

    Args:
        image: Input grayscale image

    Returns:
        Percentile-normalized image (uint8)
    """
    img_float = image.astype(np.float32)

    p2 = np.percentile(img_float, 2)
    p98 = np.percentile(img_float, 98)

    # Clip and scale
    clipped = np.clip(img_float, p2, p98)
    normalized = ((clipped - p2) / (p98 - p2 + 1e-8) * 255).astype(np.uint8)

    return normalized


NORMALIZATION_FUNCTIONS = {
    NormalizationMethod.HISTEQ: normalize_histeq,
    NormalizationMethod.CLAHE: normalize_clahe,
    NormalizationMethod.P2P98: normalize_p2p98,
}


# =============================================================================
# Series Normalization
# =============================================================================

class SeriesNormalizer:
    """
    Normalizes a series of DICOM slices consistently.

    Ensures all slices in a series use the same preprocessing parameters
    for consistent appearance across the volume.
    """

    def __init__(
        self,
        method: NormalizationMethod = NormalizationMethod.AUTO,
        use_series_statistics: bool = True,
    ):
        """
        Initialize series normalizer.

        Args:
            method: Normalization method to use (or AUTO for automatic selection)
            use_series_statistics: Whether to compute statistics across entire series
        """
        self.method = method
        self.use_series_statistics = use_series_statistics

        # Series-level statistics (computed from first pass if use_series_statistics=True)
        self._series_min: Optional[float] = None
        self._series_max: Optional[float] = None
        self._series_p2: Optional[float] = None
        self._series_p98: Optional[float] = None
        self._series_method: Optional[NormalizationMethod] = None
        self._initialized: bool = False

        # Processing log
        self.slice_logs: List[Dict[str, Any]] = []

    def initialize_from_series(self, slices: List[np.ndarray]):
        """
        Initialize normalizer from all slices in series.

        Computes series-wide statistics for consistent normalization.

        Args:
            slices: List of 2D numpy arrays (all slices in series)
        """
        if not slices:
            return

        # Stack all slices
        all_values = np.concatenate([s.flatten() for s in slices])

        self._series_min = float(all_values.min())
        self._series_max = float(all_values.max())
        self._series_p2 = float(np.percentile(all_values, 2))
        self._series_p98 = float(np.percentile(all_values, 98))

        # Determine method from middle slice (most representative)
        middle_idx = len(slices) // 2
        if self.method == NormalizationMethod.AUTO:
            domain_score = compute_domain_score(slices[middle_idx])
            self._series_method = domain_score.recommended_method
        else:
            self._series_method = self.method

        self._initialized = True

        logger.info(f"Series normalized: method={self._series_method.value}, "
                   f"range=[{self._series_min:.1f}, {self._series_max:.1f}], "
                   f"p2/p98=[{self._series_p2:.1f}, {self._series_p98:.1f}]")

    def normalize_slice(
        self,
        image: np.ndarray,
        slice_index: Optional[int] = None
    ) -> Tuple[np.ndarray, NormalizationMethod]:
        """
        Normalize a single slice using series-consistent parameters.

        Args:
            image: 2D slice array
            slice_index: Optional slice index for logging

        Returns:
            Tuple of (normalized_image, method_used)
        """
        # Determine method
        if self._initialized and self._series_method:
            method = self._series_method
        elif self.method == NormalizationMethod.AUTO:
            domain_score = compute_domain_score(image)
            method = domain_score.recommended_method
        else:
            method = self.method

        # Apply series-consistent preprocessing if available
        if self._initialized and self.use_series_statistics:
            # Use series-wide percentiles for p2p98
            if method == NormalizationMethod.P2P98:
                img_float = image.astype(np.float32)
                clipped = np.clip(img_float, self._series_p2, self._series_p98)
                normalized = ((clipped - self._series_p2) /
                            (self._series_p98 - self._series_p2 + 1e-8) * 255).astype(np.uint8)
            else:
                # For histeq/CLAHE, first scale to series range
                img_float = image.astype(np.float32)
                scaled = ((img_float - self._series_min) /
                         (self._series_max - self._series_min + 1e-8) * 255).astype(np.uint8)
                normalized = NORMALIZATION_FUNCTIONS[method](scaled)
        else:
            # Per-slice normalization
            normalized = NORMALIZATION_FUNCTIONS[method](image)

        # Log
        self.slice_logs.append({
            "slice_index": slice_index,
            "method": method.value,
            "input_range": [float(image.min()), float(image.max())],
            "output_range": [float(normalized.min()), float(normalized.max())],
        })

        return normalized, method

    def get_log(self) -> Dict[str, Any]:
        """Get normalization log for the series."""
        return {
            "series_initialized": self._initialized,
            "series_method": self._series_method.value if self._series_method else None,
            "series_min": self._series_min,
            "series_max": self._series_max,
            "series_p2": self._series_p2,
            "series_p98": self._series_p98,
            "slice_count": len(self.slice_logs),
            "slice_logs": self.slice_logs,
        }


# =============================================================================
# Main Preprocessing Pipeline
# =============================================================================

class DICOMPreprocessor:
    """
    Complete DICOM preprocessing pipeline.

    Handles:
    - Rescale slope/intercept (Modality LUT)
    - Windowing (VOI LUT)
    - Photometric interpretation correction
    - Orientation standardization
    - Normalization (histeq/CLAHE/p2p98/auto)
    - Logging of all processing steps

    Example:
        >>> preprocessor = DICOMPreprocessor(method=NormalizationMethod.AUTO)
        >>> result = preprocessor.process_file("/path/to/dicom.dcm")
        >>> print(f"Method used: {result.normalization_method.value}")
        >>> print(f"Processing steps: {result.processing_steps}")
    """

    def __init__(
        self,
        method: NormalizationMethod = NormalizationMethod.AUTO,
        target_size: Optional[Tuple[int, int]] = (224, 224),
        use_dicom_window: bool = True,
        fallback_window: Tuple[float, float] = (BRAIN_WINDOW_CENTER, BRAIN_WINDOW_WIDTH),
        apply_orientation: bool = True,
        log_level: str = "INFO",
    ):
        """
        Initialize preprocessor.

        Args:
            method: Normalization method (HISTEQ, CLAHE, P2P98, or AUTO)
            target_size: Output image size (None to keep original)
            use_dicom_window: Use window/level from DICOM tags if available
            fallback_window: Fallback (center, width) if not in DICOM
            apply_orientation: Apply orientation corrections
            log_level: Logging level for processing steps
        """
        self.method = method
        self.target_size = target_size
        self.use_dicom_window = use_dicom_window
        self.fallback_window = fallback_window
        self.apply_orientation = apply_orientation

        # Configure logging
        logging.getLogger(__name__).setLevel(getattr(logging, log_level))

        # Processing statistics
        self.processed_count = 0
        self.method_counts = {m: 0 for m in NormalizationMethod if m != NormalizationMethod.AUTO}

    def process_file(self, dicom_path: Union[str, Path]) -> PreprocessingResult:
        """
        Process a single DICOM file.

        Args:
            dicom_path: Path to DICOM file

        Returns:
            PreprocessingResult with processed image and metadata
        """
        dicom_path = Path(dicom_path)
        steps = []
        warnings = []

        # Load DICOM
        try:
            pixel_array, metadata = load_dicom_with_metadata(dicom_path)
            steps.append(f"Loaded DICOM: {pixel_array.shape}, dtype={pixel_array.dtype}")
        except Exception as e:
            raise ValueError(f"Failed to load DICOM {dicom_path}: {e}")

        original_shape = pixel_array.shape
        original_dtype = str(pixel_array.dtype)

        # Process
        image, method_used, proc_steps, proc_warnings = self._process_array(
            pixel_array, metadata
        )

        steps.extend(proc_steps)
        warnings.extend(proc_warnings)

        # Compute domain score
        domain_score = compute_domain_score(image)

        # Update statistics
        self.processed_count += 1
        self.method_counts[method_used] += 1

        # Log
        logger.info(f"Processed {dicom_path.name}: method={method_used.value}, "
                   f"domain_confidence={domain_score.confidence:.2f}")

        return PreprocessingResult(
            image=image,
            normalization_method=method_used,
            dicom_metadata=metadata,
            domain_score=domain_score,
            processing_steps=steps,
            warnings=warnings,
            source_path=str(dicom_path),
            original_shape=original_shape,
            original_dtype=original_dtype,
        )

    def process_array(
        self,
        pixel_array: np.ndarray,
        metadata: Optional[DICOMMetadata] = None
    ) -> PreprocessingResult:
        """
        Process a raw pixel array.

        Args:
            pixel_array: Raw pixel array
            metadata: Optional DICOM metadata

        Returns:
            PreprocessingResult
        """
        if metadata is None:
            metadata = DICOMMetadata()

        original_shape = pixel_array.shape
        original_dtype = str(pixel_array.dtype)

        image, method_used, steps, warnings = self._process_array(pixel_array, metadata)

        domain_score = compute_domain_score(image)

        self.processed_count += 1
        self.method_counts[method_used] += 1

        return PreprocessingResult(
            image=image,
            normalization_method=method_used,
            dicom_metadata=metadata,
            domain_score=domain_score,
            processing_steps=steps,
            warnings=warnings,
            original_shape=original_shape,
            original_dtype=original_dtype,
        )

    def _process_array(
        self,
        pixel_array: np.ndarray,
        metadata: DICOMMetadata
    ) -> Tuple[np.ndarray, NormalizationMethod, List[str], List[str]]:
        """
        Internal processing logic.

        Returns:
            Tuple of (image, method_used, steps, warnings)
        """
        steps = []
        warnings = []
        image = pixel_array.astype(np.float32)

        # 1. Apply rescale slope/intercept
        if metadata.rescale_slope != 1.0 or metadata.rescale_intercept != 0.0:
            image = apply_rescale(image, metadata.rescale_slope, metadata.rescale_intercept)
            steps.append(f"Applied rescale: slope={metadata.rescale_slope}, intercept={metadata.rescale_intercept}")

        # 2. Apply windowing
        if self.use_dicom_window and metadata.window_center is not None and metadata.window_width is not None:
            wc, ww = metadata.window_center, metadata.window_width
            steps.append(f"Applied DICOM window: center={wc}, width={ww}")
        else:
            # Auto-window or use fallback
            if metadata.modality == "CT":
                wc, ww = self.fallback_window
                steps.append(f"Applied fallback window (CT): center={wc}, width={ww}")
            else:
                # For MR, use auto-windowing
                wc, ww = auto_window(image)
                steps.append(f"Applied auto-window: center={wc:.1f}, width={ww:.1f}")

        image = apply_windowing(image, wc, ww)

        # 3. Photometric correction
        if metadata.photometric_interpretation == PhotometricInterpretation.MONOCHROME1:
            image = apply_photometric_correction(image, metadata.photometric_interpretation)
            steps.append("Applied MONOCHROME1 inversion")

        # 4. Orientation correction
        if self.apply_orientation:
            transforms = get_orientation_transform(
                metadata.image_orientation_patient,
                metadata.patient_position
            )
            if transforms:
                image = apply_orientation_transform(image, transforms)
                steps.append(f"Applied orientation transforms: {transforms}")

        # 5. Resize
        if self.target_size is not None:
            original_size = image.shape[:2]
            image = cv2.resize(image, self.target_size)
            steps.append(f"Resized: {original_size} -> {self.target_size}")

        # 6. Determine normalization method
        if self.method == NormalizationMethod.AUTO:
            domain_score = compute_domain_score(image)
            method_used = domain_score.recommended_method
            steps.append(f"Auto-selected normalization: {method_used.value} "
                        f"(confidence={domain_score.confidence:.2f})")
        else:
            method_used = self.method

        # 7. Apply normalization
        image = NORMALIZATION_FUNCTIONS[method_used](image)
        steps.append(f"Applied {method_used.value} normalization")

        return image, method_used, steps, warnings

    def get_statistics(self) -> Dict[str, Any]:
        """Get processing statistics."""
        return {
            "total_processed": self.processed_count,
            "method_counts": {m.value: c for m, c in self.method_counts.items()},
            "method_distribution": {
                m.value: c / max(self.processed_count, 1)
                for m, c in self.method_counts.items()
            },
        }


# =============================================================================
# Convenience Functions
# =============================================================================

def preprocess_dicom(
    dicom_path: Union[str, Path],
    method: Union[str, NormalizationMethod] = "auto",
    target_size: Tuple[int, int] = (224, 224),
) -> PreprocessingResult:
    """
    Convenience function to preprocess a single DICOM file.

    Args:
        dicom_path: Path to DICOM file
        method: Normalization method ("histeq", "clahe", "p2p98", "auto")
        target_size: Output image size

    Returns:
        PreprocessingResult
    """
    if isinstance(method, str):
        method = NormalizationMethod(method.lower())

    preprocessor = DICOMPreprocessor(
        method=method,
        target_size=target_size,
    )

    return preprocessor.process_file(dicom_path)


def preprocess_image(
    image: np.ndarray,
    method: Union[str, NormalizationMethod] = "auto",
    target_size: Optional[Tuple[int, int]] = (224, 224),
) -> PreprocessingResult:
    """
    Convenience function to preprocess a numpy image array.

    Args:
        image: Grayscale image array
        method: Normalization method ("histeq", "clahe", "p2p98", "auto")
        target_size: Output image size (None to keep original)

    Returns:
        PreprocessingResult
    """
    if isinstance(method, str):
        method = NormalizationMethod(method.lower())

    preprocessor = DICOMPreprocessor(
        method=method,
        target_size=target_size,
    )

    return preprocessor.process_array(image)


def batch_preprocess_series(
    dicom_paths: List[Union[str, Path]],
    method: Union[str, NormalizationMethod] = "auto",
    target_size: Tuple[int, int] = (224, 224),
    use_series_normalization: bool = True,
) -> List[PreprocessingResult]:
    """
    Preprocess a series of DICOM files with consistent normalization.

    Args:
        dicom_paths: List of paths to DICOM files
        method: Normalization method
        target_size: Output image size
        use_series_normalization: Use series-consistent normalization

    Returns:
        List of PreprocessingResult objects
    """
    if isinstance(method, str):
        method = NormalizationMethod(method.lower())

    results = []

    if use_series_normalization:
        # First pass: load all slices
        slices = []
        metadatas = []

        for path in dicom_paths:
            try:
                pixel_array, metadata = load_dicom_with_metadata(path)
                slices.append(pixel_array)
                metadatas.append(metadata)
            except Exception as e:
                logger.warning(f"Failed to load {path}: {e}")
                slices.append(None)
                metadatas.append(None)

        # Initialize series normalizer
        valid_slices = [s for s in slices if s is not None]
        normalizer = SeriesNormalizer(method=method, use_series_statistics=True)
        normalizer.initialize_from_series(valid_slices)

        # Second pass: process with series-consistent parameters
        preprocessor = DICOMPreprocessor(
            method=normalizer._series_method or method,
            target_size=target_size,
        )

        for i, (path, pixel_array, metadata) in enumerate(zip(dicom_paths, slices, metadatas)):
            if pixel_array is None:
                continue

            result = preprocessor.process_array(pixel_array, metadata)
            result.source_path = str(path)
            result.processing_steps.insert(0, f"Series normalization: slice {i+1}/{len(dicom_paths)}")
            results.append(result)

    else:
        # Independent processing
        preprocessor = DICOMPreprocessor(
            method=method,
            target_size=target_size,
        )

        for path in dicom_paths:
            try:
                result = preprocessor.process_file(path)
                results.append(result)
            except Exception as e:
                logger.warning(f"Failed to process {path}: {e}")

    return results


# =============================================================================
# CLI Interface
# =============================================================================

def main():
    """Command-line interface for DICOM preprocessing."""
    import argparse

    parser = argparse.ArgumentParser(
        description="DICOM preprocessing pipeline with automatic method selection",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Process single DICOM with auto method selection
    python dicom_preprocessing.py input.dcm -o output.png

    # Process with specific method
    python dicom_preprocessing.py input.dcm -o output.png --method clahe

    # Process entire directory
    python dicom_preprocessing.py /path/to/dicoms/ -o /path/to/output/ --method auto

    # Show domain analysis only
    python dicom_preprocessing.py input.dcm --analyze-only
        """
    )

    parser.add_argument("input", help="Input DICOM file or directory")
    parser.add_argument("-o", "--output", help="Output file or directory")
    parser.add_argument("--method", choices=["histeq", "clahe", "p2p98", "auto"],
                       default="auto", help="Normalization method (default: auto)")
    parser.add_argument("--size", type=int, nargs=2, default=[224, 224],
                       help="Output size (default: 224 224)")
    parser.add_argument("--analyze-only", action="store_true",
                       help="Only analyze and print domain scores")
    parser.add_argument("--verbose", "-v", action="store_true",
                       help="Verbose output")

    args = parser.parse_args()

    # Setup logging
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format='%(asctime)s | %(levelname)s | %(message)s',
        datefmt='%H:%M:%S'
    )

    input_path = Path(args.input)

    if not input_path.exists():
        print(f"Error: Input not found: {input_path}")
        return 1

    preprocessor = DICOMPreprocessor(
        method=NormalizationMethod(args.method),
        target_size=tuple(args.size),
    )

    if input_path.is_file():
        # Single file
        result = preprocessor.process_file(input_path)

        print(f"\n{'='*60}")
        print(f"DICOM Preprocessing Result")
        print(f"{'='*60}")
        print(f"Source: {result.source_path}")
        print(f"Original: {result.original_shape}, {result.original_dtype}")
        print(f"Output: {result.image.shape}, {result.image.dtype}")
        print(f"\nMethod: {result.normalization_method.value}")
        print(f"\nProcessing Steps:")
        for step in result.processing_steps:
            print(f"  - {step}")

        if result.domain_score:
            print(f"\nDomain Score:")
            for key, value in result.domain_score.to_dict().items():
                print(f"  {key}: {value}")

        if not args.analyze_only and args.output:
            cv2.imwrite(args.output, result.image)
            print(f"\nSaved to: {args.output}")

    else:
        # Directory
        dicom_files = list(input_path.glob("**/*.dcm")) + list(input_path.glob("**/*.DCM"))
        print(f"Found {len(dicom_files)} DICOM files")

        if args.output:
            output_dir = Path(args.output)
            output_dir.mkdir(parents=True, exist_ok=True)

        for dcm_path in dicom_files:
            try:
                result = preprocessor.process_file(dcm_path)
                print(f"  {dcm_path.name}: {result.normalization_method.value}")

                if not args.analyze_only and args.output:
                    out_path = output_dir / (dcm_path.stem + ".png")
                    cv2.imwrite(str(out_path), result.image)
            except Exception as e:
                print(f"  {dcm_path.name}: ERROR - {e}")

        print(f"\nStatistics:")
        stats = preprocessor.get_statistics()
        print(f"  Total processed: {stats['total_processed']}")
        print(f"  Method distribution:")
        for method, pct in stats['method_distribution'].items():
            print(f"    {method}: {pct:.1%}")

    return 0


if __name__ == "__main__":
    exit(main())
