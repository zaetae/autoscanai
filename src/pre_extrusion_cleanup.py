#!/usr/bin/env python3
"""
Pre-Extrusion Cleanup Module
=============================

Preprocessing steps applied to CAM volumes before 3D extrusion.
Ensures smooth, anatomically plausible volumes for mesh generation.

Steps performed:
1. Slice-to-slice CAM smoothing (temporal/z-axis coherence)
2. Remove isolated components (3D connected component filtering)
3. Enforce monotonic shape change across z (no sudden expansions)
4. Save before/after volumes for inspection and debugging

Usage:
    from pre_extrusion_cleanup import cleanup_volume_for_extrusion

    result = cleanup_volume_for_extrusion(
        cam_volume,
        output_dir="debug_volumes/",
        save_debug=True
    )

    if result.success:
        cleaned_volume = result.cleaned_volume
        # Proceed with 3D extrusion
    else:
        print(f"Cleanup failed: {result.error_message}")

Author: AutoScanAI Team
"""

import logging
import numpy as np
from pathlib import Path
from dataclasses import dataclass, field
from typing import Tuple, List, Dict, Any, Optional, Union
from datetime import datetime

logger = logging.getLogger(__name__)


# =============================================================================
# CONSTANTS
# =============================================================================

DEFAULT_Z_SMOOTH_SIGMA = 1.0  # Gaussian sigma for z-axis smoothing
DEFAULT_MIN_COMPONENT_SIZE = 50  # Minimum voxels for a component
DEFAULT_MAIN_COMPONENT_RATIO = 0.1  # Min ratio of main vs total to keep others
DEFAULT_MAX_AREA_CHANGE_RATIO = 1.5  # Max allowed area ratio between adjacent slices
DEFAULT_MONOTONIC_WINDOW = 3  # Window for monotonic enforcement


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class CleanupConfig:
    """Configuration for pre-extrusion cleanup."""
    # Z-axis smoothing
    z_smooth_sigma: float = DEFAULT_Z_SMOOTH_SIGMA
    apply_z_smoothing: bool = True

    # Connected component filtering
    remove_isolated: bool = True
    min_component_size: int = DEFAULT_MIN_COMPONENT_SIZE
    keep_only_largest: bool = False  # If True, only keep largest component
    main_component_ratio: float = DEFAULT_MAIN_COMPONENT_RATIO

    # Monotonic shape enforcement
    enforce_monotonic: bool = True
    max_area_change_ratio: float = DEFAULT_MAX_AREA_CHANGE_RATIO
    monotonic_window: int = DEFAULT_MONOTONIC_WINDOW

    # Debug output
    save_debug_volumes: bool = False
    debug_output_dir: Optional[str] = None


@dataclass
class SliceStats:
    """Statistics for a single slice."""
    index: int
    area_pixels: int
    area_ratio_to_prev: Optional[float]
    num_components: int
    largest_component_size: int
    was_modified: bool
    modification_reason: Optional[str] = None


@dataclass
class CleanupResult:
    """Result of pre-extrusion cleanup."""
    success: bool
    cleaned_volume: Optional[np.ndarray]
    original_volume: Optional[np.ndarray]  # Stored if save_debug=True
    error_message: Optional[str] = None

    # Statistics
    original_voxel_count: int = 0
    cleaned_voxel_count: int = 0
    voxels_removed: int = 0
    removal_percentage: float = 0.0

    # Per-slice statistics
    slice_stats: List[SliceStats] = field(default_factory=list)

    # Component statistics
    original_components: int = 0
    final_components: int = 0
    components_removed: int = 0

    # Monotonic enforcement stats
    slices_modified_monotonic: int = 0
    max_area_reduction: float = 0.0

    # Debug paths
    debug_paths: Dict[str, str] = field(default_factory=dict)

    # Timing
    processing_time_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            'success': self.success,
            'error_message': self.error_message,
            'original_voxel_count': self.original_voxel_count,
            'cleaned_voxel_count': self.cleaned_voxel_count,
            'voxels_removed': self.voxels_removed,
            'removal_percentage': self.removal_percentage,
            'original_components': self.original_components,
            'final_components': self.final_components,
            'components_removed': self.components_removed,
            'slices_modified_monotonic': self.slices_modified_monotonic,
            'max_area_reduction': self.max_area_reduction,
            'debug_paths': self.debug_paths,
            'processing_time_ms': self.processing_time_ms,
            'slice_stats': [
                {
                    'index': s.index,
                    'area_pixels': s.area_pixels,
                    'area_ratio_to_prev': s.area_ratio_to_prev,
                    'num_components': s.num_components,
                    'was_modified': s.was_modified,
                    'modification_reason': s.modification_reason
                }
                for s in self.slice_stats
            ]
        }


# =============================================================================
# CORE FUNCTIONS
# =============================================================================

def apply_slice_to_slice_smoothing(
    volume: np.ndarray,
    sigma: float = DEFAULT_Z_SMOOTH_SIGMA,
    preserve_binary: bool = True,
    threshold: float = 0.5
) -> np.ndarray:
    """
    Apply Gaussian smoothing along the z-axis (slice direction).

    This creates temporal coherence between adjacent slices, reducing
    flickering artifacts and ensuring smooth transitions.

    Args:
        volume: 3D array (D, H, W) where D is the z/slice dimension
        sigma: Gaussian kernel sigma along z-axis
        preserve_binary: If True, re-threshold after smoothing
        threshold: Threshold for binary conversion

    Returns:
        Smoothed volume (same shape as input)
    """
    from scipy.ndimage import gaussian_filter1d

    if sigma <= 0:
        return volume.copy()

    # Convert to float for smoothing
    vol_float = volume.astype(np.float32)

    # Apply 1D Gaussian filter along z-axis (axis 0)
    smoothed = gaussian_filter1d(vol_float, sigma=sigma, axis=0, mode='nearest')

    # Optionally re-threshold to binary
    if preserve_binary:
        smoothed = (smoothed >= threshold).astype(np.uint8)

    logger.debug(f"Applied z-axis smoothing with sigma={sigma}")
    return smoothed


def remove_isolated_components_3d(
    volume: np.ndarray,
    min_size: int = DEFAULT_MIN_COMPONENT_SIZE,
    keep_only_largest: bool = False,
    main_component_ratio: float = DEFAULT_MAIN_COMPONENT_RATIO
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Remove isolated/small connected components from 3D volume.

    Uses 6-connectivity (face-adjacent voxels only) for component detection.

    Args:
        volume: 3D binary array
        min_size: Minimum voxels for a component to be kept
        keep_only_largest: If True, only keep the single largest component
        main_component_ratio: Components smaller than this ratio of the
                             largest component are removed

    Returns:
        Tuple of (cleaned_volume, stats_dict)
    """
    from scipy.ndimage import label, generate_binary_structure

    stats = {
        'original_voxels': int(np.sum(volume > 0)),
        'num_components_before': 0,
        'num_components_after': 0,
        'components_removed': 0,
        'voxels_removed': 0,
        'component_sizes': []
    }

    if np.sum(volume > 0) == 0:
        logger.debug("Volume is empty, skipping component filtering")
        return volume.copy(), stats

    # Label connected components (6-connectivity)
    struct = generate_binary_structure(3, 1)
    labeled, num_components = label(volume.astype(bool), structure=struct)

    stats['num_components_before'] = num_components

    if num_components == 0:
        return volume.copy(), stats

    # Get component sizes
    component_sizes = []
    for i in range(1, num_components + 1):
        size = int(np.sum(labeled == i))
        component_sizes.append((i, size))

    # Sort by size descending
    component_sizes.sort(key=lambda x: x[1], reverse=True)
    stats['component_sizes'] = [s[1] for s in component_sizes]

    largest_size = component_sizes[0][1]

    # Determine which components to keep
    components_to_keep = []
    for label_id, size in component_sizes:
        if keep_only_largest:
            # Only keep the largest
            if label_id == component_sizes[0][0]:
                components_to_keep.append(label_id)
        else:
            # Keep if large enough AND significant relative to largest
            if size >= min_size:
                ratio = size / largest_size
                if ratio >= main_component_ratio or label_id == component_sizes[0][0]:
                    components_to_keep.append(label_id)

    # Create cleaned volume
    cleaned = np.zeros_like(volume)
    for label_id in components_to_keep:
        cleaned[labeled == label_id] = 1

    stats['num_components_after'] = len(components_to_keep)
    stats['components_removed'] = num_components - len(components_to_keep)
    stats['voxels_removed'] = stats['original_voxels'] - int(np.sum(cleaned > 0))

    logger.debug(
        f"Component filtering: {num_components} -> {len(components_to_keep)} components, "
        f"{stats['voxels_removed']} voxels removed"
    )

    return cleaned.astype(np.uint8), stats


def compute_slice_areas(volume: np.ndarray) -> np.ndarray:
    """
    Compute the area (pixel count) of mask in each slice.

    Args:
        volume: 3D binary array (D, H, W)

    Returns:
        1D array of length D with area per slice
    """
    return np.sum(volume > 0, axis=(1, 2))


def enforce_monotonic_shape_change(
    volume: np.ndarray,
    max_change_ratio: float = DEFAULT_MAX_AREA_CHANGE_RATIO,
    window_size: int = DEFAULT_MONOTONIC_WINDOW,
    center_slice: Optional[int] = None
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Enforce monotonic (or near-monotonic) shape change across z-axis.

    Tumors should generally grow or shrink smoothly across slices.
    Sudden large expansions are biologically implausible and likely
    indicate CAM artifacts or misalignment.

    This function:
    1. Identifies the slice with maximum area (or uses provided center)
    2. Moving away from center, ensures each slice's area doesn't
       exceed max_change_ratio of the previous slice's area
    3. If a slice is too large, it's eroded to match the constraint

    Args:
        volume: 3D binary array (D, H, W)
        max_change_ratio: Maximum allowed ratio of area[z+1]/area[z]
        window_size: Number of slices for running average (smooths constraints)
        center_slice: Optional center slice index. If None, uses max area slice.

    Returns:
        Tuple of (processed_volume, stats_dict)
    """
    from scipy.ndimage import distance_transform_edt, binary_erosion

    stats = {
        'center_slice': 0,
        'slices_modified': 0,
        'max_area_reduction': 0.0,
        'modifications': []
    }

    num_slices = volume.shape[0]
    if num_slices < 2:
        return volume.copy(), stats

    # Find center slice (maximum area)
    areas = compute_slice_areas(volume)
    if center_slice is None:
        center_slice = int(np.argmax(areas))
    stats['center_slice'] = center_slice

    result = volume.copy().astype(np.float32)

    def constrain_slice(z_idx: int, reference_area: float, direction: str) -> float:
        """Constrain a single slice based on reference area."""
        nonlocal result

        current_area = np.sum(result[z_idx] > 0)
        if current_area == 0:
            return 0.0

        max_allowed_area = reference_area * max_change_ratio
        if current_area <= max_allowed_area:
            return float(current_area)

        # Need to erode this slice
        reduction_needed = current_area - max_allowed_area
        reduction_ratio = reduction_needed / current_area

        # Use distance transform to erode from boundary
        mask_2d = result[z_idx] > 0
        if not np.any(mask_2d):
            return 0.0

        # Compute distance from boundary (inside mask)
        dist = distance_transform_edt(mask_2d)
        max_dist = dist.max()

        if max_dist < 1:
            # Can't erode meaningfully
            return float(current_area)

        # Find threshold that removes approximately the right amount
        # Binary search for erosion threshold
        low, high = 0.0, max_dist
        target_area = max_allowed_area

        for _ in range(20):  # Binary search iterations
            mid = (low + high) / 2
            eroded_area = np.sum(dist > mid)
            if eroded_area > target_area:
                low = mid
            else:
                high = mid

        # Apply erosion
        eroded_mask = (dist > low).astype(np.float32)
        new_area = np.sum(eroded_mask > 0)

        result[z_idx] = eroded_mask

        stats['slices_modified'] += 1
        area_reduction = (current_area - new_area) / current_area * 100
        stats['max_area_reduction'] = max(stats['max_area_reduction'], area_reduction)
        stats['modifications'].append({
            'slice': z_idx,
            'direction': direction,
            'original_area': int(current_area),
            'constrained_area': int(new_area),
            'reduction_percent': area_reduction
        })

        logger.debug(
            f"Slice {z_idx}: constrained area {current_area:.0f} -> {new_area:.0f} "
            f"({area_reduction:.1f}% reduction)"
        )

        return float(new_area)

    # Process slices moving away from center in both directions
    # First, go from center toward z=0
    running_area = float(areas[center_slice])
    for z in range(center_slice - 1, -1, -1):
        running_area = constrain_slice(z, running_area, 'decreasing_z')
        if running_area == 0:
            # Zero out remaining slices
            result[:z] = 0
            break

    # Then, go from center toward z=max
    running_area = float(areas[center_slice])
    for z in range(center_slice + 1, num_slices):
        running_area = constrain_slice(z, running_area, 'increasing_z')
        if running_area == 0:
            result[z+1:] = 0
            break

    # Convert back to binary
    result = (result > 0.5).astype(np.uint8)

    return result, stats


def save_volume_nifti(
    volume: np.ndarray,
    output_path: Union[str, Path],
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    description: str = ""
) -> Path:
    """
    Save volume as NIfTI file for inspection.

    Args:
        volume: 3D numpy array
        output_path: Path to save .nii.gz file
        spacing: Voxel spacing (x, y, z) in mm
        description: Optional description for header

    Returns:
        Path to saved file
    """
    import nibabel as nib

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Create NIfTI image
    # nibabel expects (x, y, z) ordering, our volume is (z, y, x)
    # Transpose to (x, y, z)
    vol_xyz = np.transpose(volume, (2, 1, 0))

    affine = np.diag([spacing[0], spacing[1], spacing[2], 1.0])
    nii = nib.Nifti1Image(vol_xyz.astype(np.float32), affine)

    # Add description
    if description:
        nii.header['descrip'] = description.encode('utf-8')[:80]

    # Save
    nib.save(nii, str(output_path))
    logger.info(f"Saved volume to {output_path}")

    return output_path


def save_volume_numpy(
    volume: np.ndarray,
    output_path: Union[str, Path],
    metadata: Optional[Dict[str, Any]] = None
) -> Path:
    """
    Save volume as compressed numpy file.

    Args:
        volume: 3D numpy array
        output_path: Path to save .npz file
        metadata: Optional metadata dictionary

    Returns:
        Path to saved file
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    save_dict = {'volume': volume}
    if metadata:
        save_dict['metadata'] = np.array([metadata], dtype=object)

    np.savez_compressed(output_path, **save_dict)
    logger.info(f"Saved volume to {output_path}")

    return output_path


# =============================================================================
# MAIN CLEANUP FUNCTION
# =============================================================================

def cleanup_volume_for_extrusion(
    volume: np.ndarray,
    config: Optional[CleanupConfig] = None,
    spacing_mm: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    output_dir: Optional[Union[str, Path]] = None,
    volume_name: str = "volume",
    save_nifti: bool = True
) -> CleanupResult:
    """
    Apply all pre-extrusion cleanup steps to a CAM volume.

    Pipeline:
    1. (Optional) Save original volume for comparison
    2. Apply slice-to-slice z-axis smoothing
    3. Remove isolated 3D components
    4. Enforce monotonic shape change across z
    5. (Optional) Save cleaned volume

    Args:
        volume: 3D binary/CAM array (D, H, W) where D is z-axis
        config: CleanupConfig with parameters. If None, uses defaults.
        spacing_mm: Voxel spacing in mm (x, y, z) for NIfTI output
        output_dir: Directory for debug output. Overrides config.debug_output_dir.
        volume_name: Base name for saved files
        save_nifti: If True, save as NIfTI. If False, save as numpy.

    Returns:
        CleanupResult with cleaned volume and statistics
    """
    import time
    start_time = time.time()

    if config is None:
        config = CleanupConfig()

    # Determine output directory
    if output_dir is not None:
        debug_dir = Path(output_dir)
        save_debug = True
    elif config.debug_output_dir is not None:
        debug_dir = Path(config.debug_output_dir)
        save_debug = config.save_debug_volumes
    else:
        debug_dir = None
        save_debug = False

    # Initialize result
    result = CleanupResult(
        success=False,
        cleaned_volume=None,
        original_volume=volume.copy() if save_debug else None,
        original_voxel_count=int(np.sum(volume > 0))
    )

    logger.info(f"Starting pre-extrusion cleanup on volume shape {volume.shape}")
    logger.info(f"Original voxel count: {result.original_voxel_count}")

    try:
        # Ensure volume is proper format
        if volume.ndim != 3:
            raise ValueError(f"Expected 3D volume, got {volume.ndim}D")

        current_volume = volume.copy()

        # Save original volume if debug enabled
        if save_debug and debug_dir is not None:
            debug_dir.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

            if save_nifti:
                orig_path = debug_dir / f"{volume_name}_original_{timestamp}.nii.gz"
                save_volume_nifti(current_volume, orig_path, spacing_mm, "Original volume")
            else:
                orig_path = debug_dir / f"{volume_name}_original_{timestamp}.npz"
                save_volume_numpy(current_volume, orig_path)

            result.debug_paths['original'] = str(orig_path)

        # Step 1: Slice-to-slice smoothing
        if config.apply_z_smoothing and config.z_smooth_sigma > 0:
            logger.info(f"Applying z-axis smoothing (sigma={config.z_smooth_sigma})")
            current_volume = apply_slice_to_slice_smoothing(
                current_volume,
                sigma=config.z_smooth_sigma,
                preserve_binary=True
            )

            if save_debug and debug_dir is not None:
                if save_nifti:
                    smooth_path = debug_dir / f"{volume_name}_after_zsmooth_{timestamp}.nii.gz"
                    save_volume_nifti(current_volume, smooth_path, spacing_mm, "After z-smoothing")
                else:
                    smooth_path = debug_dir / f"{volume_name}_after_zsmooth_{timestamp}.npz"
                    save_volume_numpy(current_volume, smooth_path)
                result.debug_paths['after_z_smooth'] = str(smooth_path)

        # Step 2: Remove isolated components
        if config.remove_isolated:
            logger.info("Removing isolated 3D components")
            current_volume, component_stats = remove_isolated_components_3d(
                current_volume,
                min_size=config.min_component_size,
                keep_only_largest=config.keep_only_largest,
                main_component_ratio=config.main_component_ratio
            )

            result.original_components = component_stats['num_components_before']
            result.final_components = component_stats['num_components_after']
            result.components_removed = component_stats['components_removed']

            if save_debug and debug_dir is not None:
                if save_nifti:
                    comp_path = debug_dir / f"{volume_name}_after_components_{timestamp}.nii.gz"
                    save_volume_nifti(current_volume, comp_path, spacing_mm, "After component filter")
                else:
                    comp_path = debug_dir / f"{volume_name}_after_components_{timestamp}.npz"
                    save_volume_numpy(current_volume, comp_path)
                result.debug_paths['after_component_filter'] = str(comp_path)

        # Step 3: Enforce monotonic shape change
        if config.enforce_monotonic:
            logger.info("Enforcing monotonic shape change across z")
            current_volume, monotonic_stats = enforce_monotonic_shape_change(
                current_volume,
                max_change_ratio=config.max_area_change_ratio,
                window_size=config.monotonic_window
            )

            result.slices_modified_monotonic = monotonic_stats['slices_modified']
            result.max_area_reduction = monotonic_stats['max_area_reduction']

            if save_debug and debug_dir is not None:
                if save_nifti:
                    mono_path = debug_dir / f"{volume_name}_after_monotonic_{timestamp}.nii.gz"
                    save_volume_nifti(current_volume, mono_path, spacing_mm, "After monotonic enforcement")
                else:
                    mono_path = debug_dir / f"{volume_name}_after_monotonic_{timestamp}.npz"
                    save_volume_numpy(current_volume, mono_path)
                result.debug_paths['after_monotonic'] = str(mono_path)

        # Save final cleaned volume
        if save_debug and debug_dir is not None:
            if save_nifti:
                final_path = debug_dir / f"{volume_name}_cleaned_{timestamp}.nii.gz"
                save_volume_nifti(current_volume, final_path, spacing_mm, "Final cleaned volume")
            else:
                final_path = debug_dir / f"{volume_name}_cleaned_{timestamp}.npz"
                save_volume_numpy(current_volume, final_path)
            result.debug_paths['cleaned'] = str(final_path)

        # Compute final statistics
        result.cleaned_volume = current_volume.astype(np.uint8)
        result.cleaned_voxel_count = int(np.sum(current_volume > 0))
        result.voxels_removed = result.original_voxel_count - result.cleaned_voxel_count

        if result.original_voxel_count > 0:
            result.removal_percentage = (result.voxels_removed / result.original_voxel_count) * 100
        else:
            result.removal_percentage = 0.0

        # Compute per-slice statistics
        for z in range(current_volume.shape[0]):
            slice_mask = current_volume[z]
            area = int(np.sum(slice_mask > 0))

            # Count components in this slice
            from scipy.ndimage import label as ndimage_label
            _, num_comp = ndimage_label(slice_mask > 0)

            # Compute area ratio to previous
            if z > 0 and len(result.slice_stats) > 0:
                prev_area = result.slice_stats[-1].area_pixels
                ratio = area / prev_area if prev_area > 0 else None
            else:
                ratio = None

            result.slice_stats.append(SliceStats(
                index=z,
                area_pixels=area,
                area_ratio_to_prev=ratio,
                num_components=num_comp,
                largest_component_size=area,  # Simplified
                was_modified=False  # Would need tracking through pipeline
            ))

        result.success = True

        elapsed_ms = (time.time() - start_time) * 1000
        result.processing_time_ms = elapsed_ms

        logger.info(
            f"Cleanup complete: {result.original_voxel_count} -> {result.cleaned_voxel_count} voxels "
            f"({result.removal_percentage:.1f}% removed) in {elapsed_ms:.1f}ms"
        )

    except Exception as e:
        logger.error(f"Cleanup failed: {e}")
        import traceback
        traceback.print_exc()
        result.error_message = str(e)
        result.success = False

    return result


def print_cleanup_report(result: CleanupResult, prefix: str = "") -> None:
    """
    Print human-readable cleanup report.

    Args:
        result: CleanupResult from cleanup_volume_for_extrusion
        prefix: Optional prefix for each line
    """
    status = "SUCCESS" if result.success else "FAILED"

    print(f"{prefix}{'='*60}")
    print(f"{prefix}PRE-EXTRUSION CLEANUP REPORT")
    print(f"{prefix}{'='*60}")
    print(f"{prefix}Status: {status}")

    if result.error_message:
        print(f"{prefix}Error: {result.error_message}")
        return

    print(f"{prefix}")
    print(f"{prefix}--- Volume Statistics ---")
    print(f"{prefix}  Original voxels:  {result.original_voxel_count:,}")
    print(f"{prefix}  Cleaned voxels:   {result.cleaned_voxel_count:,}")
    print(f"{prefix}  Voxels removed:   {result.voxels_removed:,} ({result.removal_percentage:.1f}%)")

    print(f"{prefix}")
    print(f"{prefix}--- Component Filtering ---")
    print(f"{prefix}  Components before: {result.original_components}")
    print(f"{prefix}  Components after:  {result.final_components}")
    print(f"{prefix}  Components removed: {result.components_removed}")

    print(f"{prefix}")
    print(f"{prefix}--- Monotonic Enforcement ---")
    print(f"{prefix}  Slices modified:     {result.slices_modified_monotonic}")
    print(f"{prefix}  Max area reduction:  {result.max_area_reduction:.1f}%")

    print(f"{prefix}")
    print(f"{prefix}--- Processing Time ---")
    print(f"{prefix}  {result.processing_time_ms:.1f} ms")

    if result.debug_paths:
        print(f"{prefix}")
        print(f"{prefix}--- Debug Files ---")
        for key, path in result.debug_paths.items():
            print(f"{prefix}  {key}: {path}")

    print(f"{prefix}{'='*60}")


# =============================================================================
# MODULE EXPORTS
# =============================================================================

__all__ = [
    'CleanupConfig',
    'CleanupResult',
    'SliceStats',
    'cleanup_volume_for_extrusion',
    'apply_slice_to_slice_smoothing',
    'remove_isolated_components_3d',
    'enforce_monotonic_shape_change',
    'compute_slice_areas',
    'save_volume_nifti',
    'save_volume_numpy',
    'print_cleanup_report',
]


if __name__ == '__main__':
    # Quick test
    print("Testing pre-extrusion cleanup...")

    # Create synthetic test volume with some noise
    np.random.seed(42)
    volume = np.zeros((32, 64, 64), dtype=np.uint8)

    # Main tumor region (ellipsoid)
    for z in range(10, 22):
        z_rel = (z - 16) / 6.0  # Relative position from center
        radius = int(15 * np.sqrt(1 - z_rel**2))
        if radius > 0:
            y, x = np.ogrid[:64, :64]
            mask = ((x - 32)**2 + (y - 32)**2) <= radius**2
            volume[z, mask] = 1

    # Add isolated noise component
    volume[5, 50:55, 50:55] = 1

    # Add sudden expansion (violates monotonic)
    volume[20, 20:44, 20:44] = 1

    print(f"Test volume shape: {volume.shape}")
    print(f"Test volume voxels: {np.sum(volume > 0)}")

    # Run cleanup
    config = CleanupConfig(
        z_smooth_sigma=0.5,
        remove_isolated=True,
        min_component_size=30,
        enforce_monotonic=True,
        max_area_change_ratio=1.3
    )

    result = cleanup_volume_for_extrusion(
        volume,
        config=config,
        output_dir=None,  # No debug output for test
        volume_name="test"
    )

    print_cleanup_report(result)
    print("\nTest complete!")
