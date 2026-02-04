#!/usr/bin/env python3
"""
Spatial Metadata Utilities for 3D Medical Imaging

Provides robust handling of:
- DICOM slice ordering (using ImagePositionPatient)
- Affine matrix construction from DICOM tags
- Canonical RAS orientation for NIfTI volumes
- Non-uniform spacing detection

This module ensures clinical correctness when loading DICOM series
and exporting to NIfTI format.

Author: AutoScanAI Team
"""

import numpy as np
import warnings
from typing import Tuple, List, Dict, Any, Optional, Union
from dataclasses import dataclass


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
