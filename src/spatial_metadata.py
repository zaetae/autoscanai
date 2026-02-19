#!/usr/bin/env python3
"""
Spatial Metadata Utilities for 3D Medical Imaging

Provides robust handling of:
- DICOM slice ordering (using ImagePositionPatient)
- Affine matrix construction from DICOM tags
- Canonical RAS orientation for NIfTI volumes
- Non-uniform spacing detection
- Input metadata extraction (pixel spacing, slice thickness)

This module ensures clinical correctness when loading DICOM series
and exporting to NIfTI format.

Author: AutoScanAI Team
"""

import logging
import numpy as np
import warnings
from pathlib import Path
from typing import Tuple, List, Dict, Any, Optional, Union
from dataclasses import dataclass, field

# Configure logging
logger = logging.getLogger(__name__)


# =============================================================================
# INPUT METADATA EXTRACTION (pixel spacing, slice thickness, valid_for_3d)
# =============================================================================

@dataclass
class InputSpatialMetadata:
    """
    Spatial metadata extracted from input files (DICOM/NIfTI/images).

    This is the simple metadata needed for volume calculations and 3D validity.
    All measurements are in millimeters (mm).
    """
    # Core spacing values
    pixel_spacing_mm: Tuple[float, float]  # (x, y) in-plane spacing
    slice_thickness_mm: Optional[float]  # z spacing (None if unknown)

    # Validity flags
    valid_for_3d: bool  # True if all spacing is known and reliable

    # Image info
    image_size: Tuple[int, ...]  # (width, height) or (width, height, depth)
    source_format: str  # 'dicom', 'nifti', 'image', 'unknown'
    source_path: str

    # Confidence and warnings
    confidence: str  # 'high', 'medium', 'low', 'unknown'
    warnings: List[str] = field(default_factory=list)

    # Raw metadata for debugging
    raw_metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def voxel_volume_mm3(self) -> Optional[float]:
        """Compute voxel volume in mm³ if all spacing is known."""
        if self.slice_thickness_mm is None:
            return None
        return self.pixel_spacing_mm[0] * self.pixel_spacing_mm[1] * self.slice_thickness_mm

    @property
    def spacing_tuple(self) -> Tuple[float, float, Optional[float]]:
        """Get (x, y, z) spacing as tuple."""
        return (self.pixel_spacing_mm[0], self.pixel_spacing_mm[1], self.slice_thickness_mm)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            'pixel_spacing_mm': list(self.pixel_spacing_mm),
            'slice_thickness_mm': self.slice_thickness_mm,
            'valid_for_3d': self.valid_for_3d,
            'image_size': list(self.image_size),
            'source_format': self.source_format,
            'confidence': self.confidence,
            'warnings': self.warnings,
            'voxel_volume_mm3': self.voxel_volume_mm3,
        }

    def get_summary(self) -> str:
        """Get human-readable summary."""
        lines = [
            f"=== Spatial Metadata ===",
            f"  Source: {self.source_format} ({Path(self.source_path).name})",
            f"  Pixel spacing (x,y): {self.pixel_spacing_mm[0]:.4f} x {self.pixel_spacing_mm[1]:.4f} mm",
        ]
        if self.slice_thickness_mm is not None:
            lines.append(f"  Slice thickness (z): {self.slice_thickness_mm:.4f} mm")
        else:
            lines.append(f"  Slice thickness (z): UNKNOWN")
        lines.extend([
            f"  Image size: {self.image_size}",
            f"  Valid for 3D: {self.valid_for_3d}",
            f"  Confidence: {self.confidence}",
        ])
        if self.warnings:
            lines.append(f"  Warnings: {'; '.join(self.warnings)}")
        return "\n".join(lines)


def get_spatial_metadata(
    path: Union[str, Path],
    default_pixel_spacing: Tuple[float, float] = None,
    default_slice_thickness: Optional[float] = None,
    verbose: bool = True,
    use_config_defaults: bool = True
) -> InputSpatialMetadata:
    """
    Extract spatial metadata from a medical imaging file.

    Supports DICOM files/directories and NIfTI files (.nii, .nii.gz).
    Returns pixel spacing (x,y), slice thickness (z), and validity flags.

    Args:
        path: Path to DICOM file/directory or NIfTI file
        default_pixel_spacing: Default (x, y) spacing if not found (mm).
            If None and use_config_defaults=True, uses config.DEFAULT_PIXEL_SPACING
        default_slice_thickness: Default z spacing if not found (mm).
            If None and use_config_defaults=True, uses config.DEFAULT_SLICE_THICKNESS
        verbose: If True, log extracted metadata
        use_config_defaults: If True, use config defaults when explicit defaults not provided

    Returns:
        InputSpatialMetadata with extracted or default values

    Example:
        >>> meta = get_spatial_metadata("scan.nii.gz")
        >>> print(f"Pixel spacing: {meta.pixel_spacing_mm}")
        >>> print(f"Valid for 3D: {meta.valid_for_3d}")
    """
    # Apply config defaults if not explicitly provided
    if use_config_defaults:
        try:
            from . import config
            if default_pixel_spacing is None:
                ps = config.DEFAULT_PIXEL_SPACING
                default_pixel_spacing = (ps, ps) if ps > 0 else (1.0, 1.0)
            if default_slice_thickness is None and config.DEFAULT_SLICE_THICKNESS > 0:
                default_slice_thickness = config.DEFAULT_SLICE_THICKNESS
        except ImportError:
            pass

    # Fallback if still None
    if default_pixel_spacing is None:
        default_pixel_spacing = (1.0, 1.0)
    path = Path(path)

    if verbose:
        logger.info(f"Extracting spatial metadata from: {path}")

    if not path.exists():
        logger.warning(f"Path does not exist: {path}")
        return _make_unknown_metadata(str(path), default_pixel_spacing, default_slice_thickness,
                                      ["File not found"])

    # Determine file type
    if path.is_dir():
        return _extract_dicom_dir_metadata(path, default_pixel_spacing, default_slice_thickness, verbose)

    suffix = path.suffix.lower()
    suffixes = ''.join(path.suffixes).lower()

    if suffix == '.dcm' or _check_dicom_magic(path):
        return _extract_single_dicom_metadata(path, default_pixel_spacing, default_slice_thickness, verbose)
    elif suffixes.endswith('.nii.gz') or suffix == '.nii':
        return _extract_nifti_file_metadata(path, default_pixel_spacing, default_slice_thickness, verbose)
    elif suffix in ['.png', '.jpg', '.jpeg', '.tif', '.tiff']:
        return _extract_2d_image_metadata(path, default_pixel_spacing, default_slice_thickness, verbose)
    else:
        # Try NIfTI first (common), then DICOM
        try:
            return _extract_nifti_file_metadata(path, default_pixel_spacing, default_slice_thickness, verbose)
        except Exception:
            try:
                return _extract_single_dicom_metadata(path, default_pixel_spacing, default_slice_thickness, verbose)
            except Exception:
                return _make_unknown_metadata(str(path), default_pixel_spacing, default_slice_thickness,
                                              ["Could not determine file format"])


def _check_dicom_magic(path: Path) -> bool:
    """Check if file has DICOM magic bytes."""
    try:
        with open(path, 'rb') as f:
            f.seek(128)
            return f.read(4) == b'DICM'
    except Exception:
        return False


def _extract_nifti_file_metadata(
    path: Path,
    default_pixel_spacing: Tuple[float, float],
    default_slice_thickness: Optional[float],
    verbose: bool
) -> InputSpatialMetadata:
    """Extract metadata from NIfTI file."""
    warnings_list = []
    raw_metadata = {}

    try:
        import nibabel as nib

        img = nib.load(str(path))
        header = img.header
        shape = img.shape

        # pixdim[1:4] contains x, y, z spacing
        pixdim = header.get_zooms()
        raw_metadata['pixdim'] = list(pixdim)
        raw_metadata['shape'] = list(shape)

        if verbose:
            logger.info(f"NIfTI pixdim={pixdim}, shape={shape}")

        # Extract spacing
        if len(pixdim) >= 2 and pixdim[0] > 0 and pixdim[1] > 0:
            pixel_spacing = (float(pixdim[0]), float(pixdim[1]))
        else:
            pixel_spacing = default_pixel_spacing
            warnings_list.append("Invalid/missing pixel spacing in NIfTI header")

        if len(pixdim) >= 3 and pixdim[2] > 0:
            slice_thickness = float(pixdim[2])
        else:
            slice_thickness = default_slice_thickness
            warnings_list.append("Invalid/missing slice thickness in NIfTI header")

        # Image size
        image_size = tuple(int(d) for d in shape)

        # Validate and determine confidence
        confidence = 'high'
        valid_for_3d = True

        # Check for unit spacing (often indicates uncalibrated data)
        if pixel_spacing == (1.0, 1.0):
            if slice_thickness is None or slice_thickness == 1.0:
                warnings_list.append("Unit spacing detected - may be uncalibrated")
                confidence = 'low'

        # Check for suspicious values
        if pixel_spacing[0] > 10 or pixel_spacing[1] > 10:
            warnings_list.append(f"Large pixel spacing: {pixel_spacing} mm")
            confidence = 'medium' if confidence == 'high' else confidence

        if slice_thickness and slice_thickness > 20:
            warnings_list.append(f"Large slice thickness: {slice_thickness} mm")
            confidence = 'medium' if confidence == 'high' else confidence

        # Check anisotropy
        if slice_thickness and pixel_spacing[0] > 0:
            anisotropy = slice_thickness / pixel_spacing[0]
            if anisotropy > 10 or anisotropy < 0.1:
                warnings_list.append(f"Highly anisotropic (ratio: {anisotropy:.1f})")

        # Missing slice thickness means not valid for 3D (unless we have a config default)
        if slice_thickness is None:
            valid_for_3d = False
        elif slice_thickness == default_slice_thickness and default_slice_thickness is not None:
            # Using fallback value - still valid but note in warnings
            warnings_list.append(f"Using fallback slice thickness: {slice_thickness:.2f}mm")
            confidence = 'medium' if confidence == 'high' else confidence

        result = InputSpatialMetadata(
            pixel_spacing_mm=pixel_spacing,
            slice_thickness_mm=slice_thickness,
            valid_for_3d=valid_for_3d,
            image_size=image_size,
            source_format='nifti',
            source_path=str(path),
            confidence=confidence,
            warnings=warnings_list,
            raw_metadata=raw_metadata
        )

        if verbose:
            logger.info(result.get_summary())

        return result

    except ImportError:
        logger.error("nibabel not installed")
        return _make_unknown_metadata(str(path), default_pixel_spacing, default_slice_thickness,
                                      ["nibabel not installed"])
    except Exception as e:
        logger.error(f"Error reading NIfTI: {e}")
        return _make_unknown_metadata(str(path), default_pixel_spacing, default_slice_thickness,
                                      [f"NIfTI read error: {str(e)}"])


def _extract_single_dicom_metadata(
    path: Path,
    default_pixel_spacing: Tuple[float, float],
    default_slice_thickness: Optional[float],
    verbose: bool
) -> InputSpatialMetadata:
    """Extract metadata from a single DICOM file."""
    warnings_list = []
    raw_metadata = {}

    try:
        import pydicom

        ds = pydicom.dcmread(str(path), stop_before_pixels=True)

        # Extract pixel spacing
        pixel_spacing = default_pixel_spacing
        if hasattr(ds, 'PixelSpacing') and ds.PixelSpacing:
            try:
                # PixelSpacing is [row_spacing, col_spacing] = [y, x]
                pixel_spacing = (float(ds.PixelSpacing[1]), float(ds.PixelSpacing[0]))
                raw_metadata['PixelSpacing'] = [float(x) for x in ds.PixelSpacing]
                if verbose:
                    logger.info(f"DICOM PixelSpacing: {ds.PixelSpacing}")
            except Exception as e:
                warnings_list.append(f"Could not parse PixelSpacing: {e}")
        elif hasattr(ds, 'ImagerPixelSpacing') and ds.ImagerPixelSpacing:
            try:
                pixel_spacing = (float(ds.ImagerPixelSpacing[1]), float(ds.ImagerPixelSpacing[0]))
                raw_metadata['ImagerPixelSpacing'] = [float(x) for x in ds.ImagerPixelSpacing]
                warnings_list.append("Using ImagerPixelSpacing (less reliable than PixelSpacing)")
            except Exception as e:
                warnings_list.append(f"Could not parse ImagerPixelSpacing: {e}")
        else:
            warnings_list.append("No pixel spacing found in DICOM")

        # Extract slice thickness
        slice_thickness = default_slice_thickness
        if hasattr(ds, 'SliceThickness') and ds.SliceThickness:
            try:
                slice_thickness = float(ds.SliceThickness)
                raw_metadata['SliceThickness'] = slice_thickness
                if verbose:
                    logger.info(f"DICOM SliceThickness: {slice_thickness}")
            except Exception as e:
                warnings_list.append(f"Could not parse SliceThickness: {e}")
        else:
            warnings_list.append("No slice thickness in DICOM")

        # Also check SpacingBetweenSlices
        if hasattr(ds, 'SpacingBetweenSlices') and ds.SpacingBetweenSlices:
            raw_metadata['SpacingBetweenSlices'] = float(ds.SpacingBetweenSlices)
            if slice_thickness and abs(float(ds.SpacingBetweenSlices) - slice_thickness) > 0.01:
                warnings_list.append(f"SpacingBetweenSlices ({ds.SpacingBetweenSlices}) differs from SliceThickness")

        # Image dimensions
        rows = int(getattr(ds, 'Rows', 0))
        cols = int(getattr(ds, 'Columns', 0))
        image_size = (cols, rows)
        raw_metadata['Rows'] = rows
        raw_metadata['Columns'] = cols

        # Additional useful metadata
        for tag in ['Modality', 'Manufacturer', 'SeriesDescription']:
            if hasattr(ds, tag):
                raw_metadata[tag] = str(getattr(ds, tag))

        # Determine confidence
        confidence = 'high'
        if pixel_spacing == default_pixel_spacing:
            confidence = 'low'
        elif 'ImagerPixelSpacing' in raw_metadata:
            confidence = 'medium'

        valid_for_3d = slice_thickness is not None and pixel_spacing != default_pixel_spacing

        result = InputSpatialMetadata(
            pixel_spacing_mm=pixel_spacing,
            slice_thickness_mm=slice_thickness,
            valid_for_3d=valid_for_3d,
            image_size=image_size,
            source_format='dicom',
            source_path=str(path),
            confidence=confidence,
            warnings=warnings_list,
            raw_metadata=raw_metadata
        )

        if verbose:
            logger.info(result.get_summary())

        return result

    except ImportError:
        logger.error("pydicom not installed")
        return _make_unknown_metadata(str(path), default_pixel_spacing, default_slice_thickness,
                                      ["pydicom not installed"])
    except Exception as e:
        logger.error(f"Error reading DICOM: {e}")
        return _make_unknown_metadata(str(path), default_pixel_spacing, default_slice_thickness,
                                      [f"DICOM read error: {str(e)}"])


def _extract_dicom_dir_metadata(
    path: Path,
    default_pixel_spacing: Tuple[float, float],
    default_slice_thickness: Optional[float],
    verbose: bool
) -> InputSpatialMetadata:
    """Extract metadata from a DICOM directory."""
    # Find DICOM files
    dicom_files = list(path.glob('*.dcm'))
    if not dicom_files:
        dicom_files = [f for f in path.iterdir() if f.is_file() and _check_dicom_magic(f)]

    if not dicom_files:
        return _make_unknown_metadata(str(path), default_pixel_spacing, default_slice_thickness,
                                      ["No DICOM files found in directory"])

    if verbose:
        logger.info(f"Found {len(dicom_files)} DICOM files in directory")

    # Get metadata from first file
    meta = _extract_single_dicom_metadata(dicom_files[0], default_pixel_spacing, default_slice_thickness, verbose)

    # If multiple files, try to compute actual slice spacing from ImagePositionPatient
    if len(dicom_files) > 1:
        computed_spacing = _compute_slice_spacing_from_positions(dicom_files[:20], verbose)
        if computed_spacing is not None:
            meta.raw_metadata['computed_slice_spacing'] = computed_spacing
            # Use computed if we didn't have one or it differs significantly
            if meta.slice_thickness_mm is None:
                meta = InputSpatialMetadata(
                    pixel_spacing_mm=meta.pixel_spacing_mm,
                    slice_thickness_mm=computed_spacing,
                    valid_for_3d=True,
                    image_size=meta.image_size + (len(dicom_files),),
                    source_format='dicom',
                    source_path=str(path),
                    confidence='medium',
                    warnings=meta.warnings + ["Slice spacing computed from ImagePositionPatient"],
                    raw_metadata=meta.raw_metadata
                )
            elif abs(computed_spacing - meta.slice_thickness_mm) > 0.1:
                meta.warnings.append(
                    f"Computed spacing ({computed_spacing:.3f}) differs from header ({meta.slice_thickness_mm:.3f})"
                )

    # Update image size with depth
    if len(dicom_files) > 1 and len(meta.image_size) == 2:
        meta = InputSpatialMetadata(
            pixel_spacing_mm=meta.pixel_spacing_mm,
            slice_thickness_mm=meta.slice_thickness_mm,
            valid_for_3d=meta.valid_for_3d,
            image_size=meta.image_size + (len(dicom_files),),
            source_format=meta.source_format,
            source_path=str(path),
            confidence=meta.confidence,
            warnings=meta.warnings,
            raw_metadata=meta.raw_metadata
        )

    return meta


def _compute_slice_spacing_from_positions(dicom_files: List[Path], verbose: bool) -> Optional[float]:
    """Compute slice spacing from ImagePositionPatient."""
    try:
        import pydicom

        positions = []
        orientation = None

        for dcm_path in sorted(dicom_files):
            ds = pydicom.dcmread(str(dcm_path), stop_before_pixels=True)

            if orientation is None and hasattr(ds, 'ImageOrientationPatient'):
                orientation = [float(x) for x in ds.ImageOrientationPatient]

            if hasattr(ds, 'ImagePositionPatient'):
                pos = [float(x) for x in ds.ImagePositionPatient]
                positions.append(pos)

        if len(positions) < 2:
            return None

        # Compute slice normal from orientation
        if orientation:
            row_cos = np.array(orientation[:3])
            col_cos = np.array(orientation[3:6])
            normal = np.cross(row_cos, col_cos)
            normal = normal / (np.linalg.norm(normal) + 1e-8)

            # Project positions onto normal
            projected = [np.dot(np.array(p), normal) for p in positions]
            projected.sort()

            # Compute spacing
            spacings = [projected[i+1] - projected[i] for i in range(len(projected)-1)]
            avg_spacing = abs(sum(spacings) / len(spacings))

            if verbose:
                logger.info(f"Computed slice spacing from positions: {avg_spacing:.4f} mm")

            return avg_spacing
        else:
            # Just use Z positions
            z_positions = [p[2] for p in positions]
            z_positions.sort()
            spacings = [z_positions[i+1] - z_positions[i] for i in range(len(z_positions)-1)]
            return abs(sum(spacings) / len(spacings))

    except Exception as e:
        if verbose:
            logger.debug(f"Could not compute slice spacing from positions: {e}")
        return None


def _extract_2d_image_metadata(
    path: Path,
    default_pixel_spacing: Tuple[float, float],
    default_slice_thickness: Optional[float],
    verbose: bool
) -> InputSpatialMetadata:
    """Extract metadata from 2D image (PNG, JPG, etc.)."""
    warnings_list = ["2D image - no native spacing metadata"]
    raw_metadata = {}

    # Try to get image dimensions
    try:
        from PIL import Image
        with Image.open(path) as img:
            image_size = img.size  # (width, height)
            raw_metadata['format'] = img.format
            raw_metadata['mode'] = img.mode
    except ImportError:
        warnings_list.append("PIL not installed")
        image_size = (0, 0)
    except Exception as e:
        warnings_list.append(f"Could not read image: {e}")
        image_size = (0, 0)

    # Check for sidecar JSON
    sidecar_path = path.with_suffix('.json')
    pixel_spacing = default_pixel_spacing
    slice_thickness = default_slice_thickness
    confidence = 'unknown'

    if sidecar_path.exists():
        try:
            import json
            with open(sidecar_path) as f:
                sidecar = json.load(f)
            raw_metadata['sidecar'] = sidecar

            if 'pixel_spacing' in sidecar:
                ps = sidecar['pixel_spacing']
                if isinstance(ps, (list, tuple)) and len(ps) >= 2:
                    pixel_spacing = (float(ps[0]), float(ps[1]))
                    confidence = 'high'
            if 'slice_thickness' in sidecar:
                slice_thickness = float(sidecar['slice_thickness'])

        except Exception as e:
            warnings_list.append(f"Could not read sidecar: {e}")

    return InputSpatialMetadata(
        pixel_spacing_mm=pixel_spacing,
        slice_thickness_mm=slice_thickness,
        valid_for_3d=False,  # Single 2D image
        image_size=image_size,
        source_format='image',
        source_path=str(path),
        confidence=confidence,
        warnings=warnings_list,
        raw_metadata=raw_metadata
    )


def _make_unknown_metadata(
    path: str,
    default_pixel_spacing: Tuple[float, float],
    default_slice_thickness: Optional[float],
    warnings_list: List[str]
) -> InputSpatialMetadata:
    """Create metadata with default/unknown values."""
    # Valid for 3D if we have a fallback slice thickness from config
    valid_for_3d = (
        default_slice_thickness is not None and
        default_slice_thickness > 0 and
        default_pixel_spacing[0] > 0 and
        default_pixel_spacing[1] > 0
    )
    if valid_for_3d:
        warnings_list.append(f"Using fallback spatial metadata (spacing: {default_pixel_spacing}, thickness: {default_slice_thickness}mm)")

    return InputSpatialMetadata(
        pixel_spacing_mm=default_pixel_spacing,
        slice_thickness_mm=default_slice_thickness,
        valid_for_3d=valid_for_3d,
        image_size=(0, 0),
        source_format='unknown',
        source_path=path,
        confidence='low' if valid_for_3d else 'unknown',
        warnings=warnings_list,
        raw_metadata={}
    )


# =============================================================================
# ORIGINAL SPATIAL METADATA (for affine/orientation)
# =============================================================================

@dataclass
class SpatialMetadata:
    """Container for spatial metadata extracted from medical images."""
    affine: np.ndarray  # 4x4 affine transformation matrix
    spacing: Tuple[float, float, float]  # Voxel spacing (x, y, z) in mm
    orientation: str  # 'RAS', 'LAS', 'axial', etc.
    shape: Tuple[int, ...]  # Volume dimensions
    is_canonical: bool = False  # True if already in RAS orientation


def compute_slice_normal(image_orientation: Tuple[float, ...]) -> np.ndarray:
    """
    Compute slice normal vector from ImageOrientationPatient.

    Args:
        image_orientation: 6-element tuple (row_cosines + col_cosines)

    Returns:
        3D unit normal vector perpendicular to slice plane
    """
    row_cosine = np.array(image_orientation[:3])
    col_cosine = np.array(image_orientation[3:6])
    normal = np.cross(row_cosine, col_cosine)
    # Normalize to unit vector
    norm = np.linalg.norm(normal)
    if norm > 0:
        normal = normal / norm
    return normal


def sort_dicom_slices_by_position(
    slices_data: List[Dict[str, Any]],
    fallback_to_instance: bool = True
) -> List[Dict[str, Any]]:
    """
    Sort DICOM slices by ImagePositionPatient projected onto slice normal.

    This is the most robust sorting method for DICOM series. It handles:
    - Oblique acquisitions
    - Out-of-order InstanceNumber
    - Missing SliceLocation

    Algorithm:
    1. Get ImageOrientationPatient from first slice to compute slice normal
    2. Project each slice's ImagePositionPatient onto slice normal
    3. Sort by projected position
    4. Fallback to InstanceNumber if position data unavailable

    Args:
        slices_data: List of dicts with 'ds' key containing pydicom Dataset
        fallback_to_instance: If True, fall back to InstanceNumber when
                             ImagePositionPatient unavailable

    Returns:
        Sorted list of slice dicts
    """
    if not slices_data:
        return slices_data

    first_ds = slices_data[0]['ds']

    # Try to get orientation for computing slice normal
    image_orientation = getattr(first_ds, 'ImageOrientationPatient', None)

    if image_orientation is not None:
        try:
            slice_normal = compute_slice_normal(tuple(float(x) for x in image_orientation))

            # Project each slice position onto normal
            positions = []
            for slice_info in slices_data:
                ds = slice_info['ds']
                image_position = getattr(ds, 'ImagePositionPatient', None)

                if image_position is not None:
                    pos = np.array([float(x) for x in image_position])
                    # Project onto slice normal to get position along stack
                    projected = np.dot(pos, slice_normal)
                    positions.append((projected, slice_info))
                else:
                    # Missing ImagePositionPatient - mark for fallback
                    positions.append((None, slice_info))

            # Check if all positions are valid
            if all(p[0] is not None for p in positions):
                # Sort by projected position
                positions.sort(key=lambda x: x[0])
                return [p[1] for p in positions]

        except Exception as e:
            warnings.warn(
                f"[SPATIAL] Failed to compute slice positions from ImageOrientationPatient: {e}. "
                f"Falling back to InstanceNumber sorting.",
                UserWarning
            )

    # Fallback: sort by InstanceNumber or SliceLocation
    if fallback_to_instance:
        def get_sort_key(slice_info):
            ds = slice_info['ds']
            if hasattr(ds, 'InstanceNumber'):
                return (0, int(ds.InstanceNumber))
            elif hasattr(ds, 'SliceLocation'):
                return (1, float(ds.SliceLocation))
            else:
                return (2, 0)

        return sorted(slices_data, key=get_sort_key)

    return slices_data


def check_slice_spacing_uniformity(
    slices_data: List[Dict[str, Any]],
    tolerance: float = 0.1
) -> Tuple[float, bool, Optional[str]]:
    """
    Check if slice spacing is uniform and compute actual spacing.

    Args:
        slices_data: Sorted list of slice dicts
        tolerance: Relative tolerance for spacing variation (default 10%)

    Returns:
        Tuple of:
        - computed_spacing: Average slice spacing
        - is_uniform: True if spacing is uniform within tolerance
        - warning_msg: Warning message if non-uniform, None otherwise
    """
    if len(slices_data) < 2:
        # Can't compute spacing with single slice
        first_ds = slices_data[0]['ds'] if slices_data else None
        thickness = float(getattr(first_ds, 'SliceThickness', 1.0)) if first_ds else 1.0
        return thickness, True, None

    # Get image orientation for computing actual positions
    first_ds = slices_data[0]['ds']
    image_orientation = getattr(first_ds, 'ImageOrientationPatient', None)

    spacings = []

    if image_orientation is not None:
        try:
            slice_normal = compute_slice_normal(tuple(float(x) for x in image_orientation))

            prev_position = None
            for slice_info in slices_data:
                ds = slice_info['ds']
                image_position = getattr(ds, 'ImagePositionPatient', None)

                if image_position is not None:
                    pos = np.array([float(x) for x in image_position])
                    projected = np.dot(pos, slice_normal)

                    if prev_position is not None:
                        spacing = abs(projected - prev_position)
                        spacings.append(spacing)
                    prev_position = projected
        except Exception:
            pass

    # Fallback to SliceLocation if position-based failed
    if not spacings:
        prev_loc = None
        for slice_info in slices_data:
            ds = slice_info['ds']
            loc = getattr(ds, 'SliceLocation', None)
            if loc is not None:
                if prev_loc is not None:
                    spacings.append(abs(float(loc) - float(prev_loc)))
                prev_loc = float(loc)

    if not spacings:
        # Can't compute - use SliceThickness
        thickness = float(getattr(first_ds, 'SliceThickness', 1.0))
        return thickness, True, None

    avg_spacing = float(np.mean(spacings))
    std_spacing = float(np.std(spacings))

    # Check uniformity
    if avg_spacing > 0:
        relative_std = std_spacing / avg_spacing
        is_uniform = relative_std < tolerance
    else:
        is_uniform = True
        relative_std = 0

    warning_msg = None
    if not is_uniform:
        warning_msg = (
            f"[SPATIAL WARNING] Non-uniform slice spacing detected. "
            f"Mean spacing: {avg_spacing:.3f}mm, Std: {std_spacing:.3f}mm "
            f"(relative std: {relative_std*100:.1f}%). "
            f"This may cause interpolation artifacts."
        )
        warnings.warn(warning_msg, UserWarning)

    return avg_spacing, is_uniform, warning_msg


def compute_dicom_affine(
    image_orientation: Optional[Tuple[float, ...]],
    image_position: Optional[Tuple[float, ...]],
    pixel_spacing: Tuple[float, float],
    slice_spacing: float
) -> np.ndarray:
    """
    Compute NIfTI-style affine matrix from DICOM tags.

    The affine transforms voxel indices (i, j, k) to patient coordinates (x, y, z).

    Args:
        image_orientation: ImageOrientationPatient (6 floats) or None
        image_position: ImagePositionPatient of first slice (3 floats) or None
        pixel_spacing: (row_spacing, col_spacing) in mm
        slice_spacing: Spacing between slices in mm

    Returns:
        4x4 affine transformation matrix
    """
    # Default to identity-like affine if orientation unavailable
    if image_orientation is None:
        affine = np.diag([pixel_spacing[0], pixel_spacing[1], slice_spacing, 1.0])
        warnings.warn(
            "[SPATIAL WARNING] ImageOrientationPatient not available. "
            "Using diagonal affine from spacing only. Orientation may be incorrect.",
            UserWarning
        )
        return affine.astype(np.float64)

    # Extract direction cosines
    row_cosine = np.array(image_orientation[:3])
    col_cosine = np.array(image_orientation[3:6])

    # Slice direction (perpendicular to row and column)
    slice_cosine = np.cross(row_cosine, col_cosine)
    # Normalize
    slice_norm = np.linalg.norm(slice_cosine)
    if slice_norm > 0:
        slice_cosine = slice_cosine / slice_norm

    # Build rotation/scaling matrix
    # Columns are: row direction, column direction, slice direction
    affine = np.eye(4, dtype=np.float64)

    # Apply spacing to direction cosines
    affine[:3, 0] = row_cosine * pixel_spacing[0]
    affine[:3, 1] = col_cosine * pixel_spacing[1]
    affine[:3, 2] = slice_cosine * slice_spacing

    # Set origin from ImagePositionPatient
    if image_position is not None:
        affine[:3, 3] = np.array(image_position)

    return affine


def reorient_to_ras(
    volume: np.ndarray,
    affine: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Reorient volume and affine to canonical RAS+ orientation.

    RAS+ means:
    - X axis: Left to Right
    - Y axis: Posterior to Anterior
    - Z axis: Inferior to Superior

    Uses nibabel's as_closest_canonical() which finds the closest
    canonical orientation and reorders/flips axes accordingly.

    Args:
        volume: 3D numpy array
        affine: 4x4 affine transformation matrix

    Returns:
        Tuple of (canonical_volume, canonical_affine)
    """
    try:
        import nibabel as nib
        from nibabel.orientations import aff2axcodes, io_orientation, ornt_transform
    except ImportError:
        warnings.warn(
            "[SPATIAL] nibabel not available for RAS reorientation. "
            "Returning original volume/affine.",
            UserWarning
        )
        return volume, affine

    # Get current orientation
    current_ornt = io_orientation(affine)
    current_codes = aff2axcodes(affine)

    # Check if already RAS
    if current_codes == ('R', 'A', 'S'):
        return volume, affine

    # Create NIfTI image
    img = nib.Nifti1Image(volume.astype(np.float32), affine)

    # Convert to closest canonical (RAS+)
    canonical_img = nib.as_closest_canonical(img)

    canonical_volume = np.asarray(canonical_img.dataobj)
    canonical_affine = canonical_img.affine

    # Get new orientation for logging
    new_codes = aff2axcodes(canonical_affine)

    if current_codes != new_codes:
        print(f"[SPATIAL] Reoriented volume: {current_codes} -> {new_codes}")

    return canonical_volume, canonical_affine


def get_orientation_codes(affine: np.ndarray) -> Tuple[str, str, str]:
    """
    Get orientation axis codes from affine matrix.

    Args:
        affine: 4x4 affine matrix

    Returns:
        Tuple of 3 single-character codes (e.g., ('R', 'A', 'S'))
    """
    try:
        from nibabel.orientations import aff2axcodes
        return aff2axcodes(affine)
    except ImportError:
        return ('?', '?', '?')


def affine_to_spacing(affine: np.ndarray) -> Tuple[float, float, float]:
    """
    Extract voxel spacing from affine matrix.

    Args:
        affine: 4x4 affine matrix

    Returns:
        Tuple of (x_spacing, y_spacing, z_spacing) in mm
    """
    # Spacing is the magnitude of each column vector
    spacing = tuple(
        float(np.linalg.norm(affine[:3, i]))
        for i in range(3)
    )
    return spacing


def validate_affine(affine: np.ndarray) -> bool:
    """
    Validate that an affine matrix is reasonable.

    Checks:
    - Shape is 4x4
    - Bottom row is [0, 0, 0, 1]
    - Spacing is positive and reasonable (0.1mm - 100mm)
    - No NaN or Inf values

    Args:
        affine: Matrix to validate

    Returns:
        True if valid, False otherwise
    """
    if affine.shape != (4, 4):
        return False

    if not np.allclose(affine[3, :], [0, 0, 0, 1]):
        return False

    if np.any(np.isnan(affine)) or np.any(np.isinf(affine)):
        return False

    spacing = affine_to_spacing(affine)
    for s in spacing:
        if s < 0.1 or s > 100:
            return False

    return True


# Convenience function for loading with canonical orientation
def load_and_canonicalize_nifti(
    path: str,
    normalize: bool = True
) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float, float]]:
    """
    Load NIfTI file and ensure canonical RAS orientation.

    Args:
        path: Path to NIfTI file
        normalize: If True, normalize intensities to [0, 1]

    Returns:
        Tuple of (volume, affine, spacing)
    """
    import nibabel as nib

    img = nib.load(path)
    volume = img.get_fdata().astype(np.float32)
    affine = img.affine

    # Reorient to RAS
    volume, affine = reorient_to_ras(volume, affine)

    # Get spacing from affine
    spacing = affine_to_spacing(affine)

    # Normalize if requested
    if normalize:
        mask = volume > 0
        if mask.sum() > 0:
            p1, p99 = np.percentile(volume[mask], [1, 99])
            volume = np.clip(volume, p1, p99)
            volume = (volume - p1) / (p99 - p1 + 1e-8)

    return volume, affine, spacing
