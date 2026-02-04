#!/usr/bin/env python3
"""
CAM-Guided Intensity Segmentation
==================================

Alternative geometry source that uses CAM as attention mask but derives
actual tumor geometry from image intensity within the CAM region.

Approach:
1. Use CAM to define region of interest (ROI)
2. Within ROI, apply intensity-based segmentation:
   - Otsu thresholding on intensities inside CAM mask
   - Region growing from high-intensity seeds
   - Morphological cleanup

This produces cleaner boundaries that follow actual tissue contrast
rather than gradient-based saliency patterns.

Author: AutoScanAI Team
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Tuple, List, Literal
from enum import Enum

try:
    from scipy import ndimage
    from scipy.ndimage import binary_fill_holes, binary_dilation, binary_erosion
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

try:
    from skimage import filters, morphology, segmentation
    from skimage.measure import label, regionprops
    HAS_SKIMAGE = True
except ImportError:
    HAS_SKIMAGE = False


# =============================================================================
# GEOMETRY SOURCE TYPES
# =============================================================================

GeometrySource = Literal['cam', 'cam_guided_intensity']

GEOMETRY_SOURCES = ['cam', 'cam_guided_intensity']


# =============================================================================
# CONFIGURATION
# =============================================================================

@dataclass
class IntensitySegmentationConfig:
    """
    Configuration for CAM-guided intensity segmentation.

    Attributes:
        cam_threshold: Threshold to define CAM attention region (0-1)
        intensity_method: Method for intensity segmentation
            - 'otsu': Otsu threshold within CAM region
            - 'adaptive': Adaptive threshold
            - 'percentile': Use percentile of intensities
        intensity_percentile: Percentile for intensity thresholding (if method='percentile')
        region_growing: Whether to apply region growing from seeds
        seed_percentile: Percentile for seed selection (high intensity)
        min_region_size: Minimum region size in pixels/voxels
        fill_holes: Whether to fill holes in the result
        smooth_iterations: Number of morphological smoothing iterations
    """
    cam_threshold: float = 0.3
    intensity_method: Literal['otsu', 'adaptive', 'percentile'] = 'otsu'
    intensity_percentile: float = 70.0
    region_growing: bool = True
    seed_percentile: float = 90.0
    min_region_size: int = 50
    fill_holes: bool = True
    smooth_iterations: int = 2

    def to_dict(self) -> dict:
        return {
            'cam_threshold': self.cam_threshold,
            'intensity_method': self.intensity_method,
            'intensity_percentile': self.intensity_percentile,
            'region_growing': self.region_growing,
            'seed_percentile': self.seed_percentile,
            'min_region_size': self.min_region_size,
            'fill_holes': self.fill_holes,
            'smooth_iterations': self.smooth_iterations,
        }


@dataclass
class IntensitySegmentationResult:
    """Result of CAM-guided intensity segmentation."""
    mask: np.ndarray
    cam_roi_mask: np.ndarray
    intensity_threshold_used: float
    num_seeds: int = 0
    num_regions_before_filter: int = 0
    num_regions_after_filter: int = 0
    coverage_in_cam_roi: float = 0.0

    def to_dict(self) -> dict:
        return {
            'intensity_threshold_used': self.intensity_threshold_used,
            'num_seeds': self.num_seeds,
            'num_regions_before_filter': self.num_regions_before_filter,
            'num_regions_after_filter': self.num_regions_after_filter,
            'coverage_in_cam_roi': self.coverage_in_cam_roi,
        }


# =============================================================================
# 2D SEGMENTATION
# =============================================================================

def segment_2d_intensity_in_cam(
    image_2d: np.ndarray,
    cam_2d: np.ndarray,
    config: Optional[IntensitySegmentationConfig] = None,
) -> IntensitySegmentationResult:
    """
    Segment tumor in 2D using CAM as attention guide and intensity for geometry.

    Args:
        image_2d: Original grayscale image (H, W), normalized to [0, 1]
        cam_2d: CAM heatmap (H, W), normalized to [0, 1]
        config: Segmentation configuration

    Returns:
        IntensitySegmentationResult with mask and metadata
    """
    if config is None:
        config = IntensitySegmentationConfig()

    # Step 1: Create CAM ROI mask
    cam_roi = (cam_2d >= config.cam_threshold).astype(np.uint8)

    if cam_roi.sum() == 0:
        # No CAM activation above threshold
        return IntensitySegmentationResult(
            mask=np.zeros_like(image_2d, dtype=np.uint8),
            cam_roi_mask=cam_roi,
            intensity_threshold_used=0.0,
        )

    # Step 2: Extract intensities within CAM ROI
    roi_intensities = image_2d[cam_roi > 0]

    # Step 3: Compute intensity threshold
    if config.intensity_method == 'otsu':
        if HAS_SKIMAGE and len(roi_intensities) > 10:
            intensity_thresh = filters.threshold_otsu(roi_intensities)
        else:
            intensity_thresh = np.median(roi_intensities)
    elif config.intensity_method == 'percentile':
        intensity_thresh = np.percentile(roi_intensities, config.intensity_percentile)
    elif config.intensity_method == 'adaptive':
        # Use local adaptive threshold
        if HAS_SKIMAGE:
            block_size = max(35, int(min(image_2d.shape) * 0.1) | 1)  # Ensure odd
            local_thresh = filters.threshold_local(image_2d, block_size, method='gaussian')
            intensity_thresh = np.mean(local_thresh[cam_roi > 0])
        else:
            intensity_thresh = np.percentile(roi_intensities, 50)
    else:
        intensity_thresh = np.percentile(roi_intensities, config.intensity_percentile)

    # Step 4: Initial intensity mask within CAM ROI
    intensity_mask = ((image_2d >= intensity_thresh) & (cam_roi > 0)).astype(np.uint8)

    num_seeds = 0
    num_regions_before = 0

    # Step 5: Region growing (optional)
    if config.region_growing and HAS_SCIPY:
        # Find seed points (highest intensity within CAM ROI)
        seed_thresh = np.percentile(roi_intensities, config.seed_percentile)
        seeds = ((image_2d >= seed_thresh) & (cam_roi > 0)).astype(np.uint8)
        num_seeds = seeds.sum()

        if num_seeds > 0:
            # Grow from seeds within CAM ROI
            intensity_mask = _region_grow_2d(
                image_2d,
                seeds,
                cam_roi,
                intensity_thresh * 0.8,  # Slightly lower threshold for growing
            )

    # Step 6: Morphological cleanup
    if HAS_SCIPY or HAS_SKIMAGE:
        # Remove small objects
        if HAS_SKIMAGE:
            labeled = label(intensity_mask)
            num_regions_before = labeled.max()
            intensity_mask = morphology.remove_small_objects(
                intensity_mask.astype(bool),
                min_size=config.min_region_size
            ).astype(np.uint8)

        # Fill holes
        if config.fill_holes and HAS_SCIPY:
            intensity_mask = binary_fill_holes(intensity_mask).astype(np.uint8)

        # Smooth edges
        if config.smooth_iterations > 0:
            for _ in range(config.smooth_iterations):
                intensity_mask = binary_erosion(intensity_mask).astype(np.uint8)
                intensity_mask = binary_dilation(intensity_mask).astype(np.uint8)

    # Count final regions
    num_regions_after = 0
    if HAS_SKIMAGE:
        num_regions_after = label(intensity_mask).max()
    elif HAS_SCIPY:
        _, num_regions_after = ndimage.label(intensity_mask)

    # Compute coverage
    coverage = intensity_mask.sum() / max(cam_roi.sum(), 1)

    return IntensitySegmentationResult(
        mask=intensity_mask,
        cam_roi_mask=cam_roi,
        intensity_threshold_used=float(intensity_thresh),
        num_seeds=num_seeds,
        num_regions_before_filter=num_regions_before,
        num_regions_after_filter=num_regions_after,
        coverage_in_cam_roi=float(coverage),
    )


def _region_grow_2d(
    image: np.ndarray,
    seeds: np.ndarray,
    roi_mask: np.ndarray,
    threshold: float,
    max_iterations: int = 100,
) -> np.ndarray:
    """
    Simple region growing from seeds within ROI.

    Args:
        image: Intensity image
        seeds: Binary seed mask
        roi_mask: ROI constraint mask
        threshold: Minimum intensity for inclusion
        max_iterations: Maximum growth iterations

    Returns:
        Grown binary mask
    """
    if not HAS_SCIPY:
        return seeds

    result = seeds.copy().astype(np.uint8)
    struct = ndimage.generate_binary_structure(2, 1)  # 4-connectivity

    for _ in range(max_iterations):
        # Dilate current region
        dilated = binary_dilation(result, struct).astype(np.uint8)

        # Find new candidate pixels
        candidates = dilated & ~result

        # Filter by intensity and ROI
        valid = candidates & (image >= threshold) & (roi_mask > 0)

        if not valid.any():
            break

        result = result | valid

    return result.astype(np.uint8)


# =============================================================================
# 3D SEGMENTATION
# =============================================================================

def segment_3d_intensity_in_cam(
    volume_3d: np.ndarray,
    cam_3d: np.ndarray,
    config: Optional[IntensitySegmentationConfig] = None,
    z_axis: int = 0,
    per_slice: bool = False,
) -> Tuple[np.ndarray, dict]:
    """
    Segment tumor in 3D using CAM as attention guide.

    Args:
        volume_3d: Original 3D volume
        cam_3d: 3D CAM heatmap
        config: Segmentation configuration
        z_axis: Slice axis
        per_slice: If True, process each slice independently

    Returns:
        (mask_3d, info_dict) tuple
    """
    if config is None:
        config = IntensitySegmentationConfig()

    info = {
        'config': config.to_dict(),
        'per_slice': per_slice,
        'slice_results': [],
    }

    if per_slice:
        # Process each slice independently
        mask_3d = np.zeros_like(volume_3d, dtype=np.uint8)
        num_slices = volume_3d.shape[z_axis]

        for i in range(num_slices):
            if z_axis == 0:
                slice_2d = volume_3d[i, :, :]
                cam_slice = cam_3d[i, :, :]
            elif z_axis == 1:
                slice_2d = volume_3d[:, i, :]
                cam_slice = cam_3d[:, i, :]
            else:
                slice_2d = volume_3d[:, :, i]
                cam_slice = cam_3d[:, :, i]

            result = segment_2d_intensity_in_cam(slice_2d, cam_slice, config)

            if z_axis == 0:
                mask_3d[i, :, :] = result.mask
            elif z_axis == 1:
                mask_3d[:, i, :] = result.mask
            else:
                mask_3d[:, :, i] = result.mask

            info['slice_results'].append({
                'slice': i,
                'threshold': result.intensity_threshold_used,
                'coverage': result.coverage_in_cam_roi,
            })

    else:
        # Process as full 3D volume
        mask_3d = _segment_3d_volume(volume_3d, cam_3d, config)

    # Compute summary
    info['total_voxels'] = int(mask_3d.sum())
    info['coverage'] = float(mask_3d.sum() / max((cam_3d >= config.cam_threshold).sum(), 1))

    return mask_3d, info


def _segment_3d_volume(
    volume: np.ndarray,
    cam: np.ndarray,
    config: IntensitySegmentationConfig,
) -> np.ndarray:
    """Full 3D segmentation (not per-slice)."""
    # Create CAM ROI
    cam_roi = (cam >= config.cam_threshold).astype(np.uint8)

    if cam_roi.sum() == 0:
        return np.zeros_like(volume, dtype=np.uint8)

    # Get intensities in ROI
    roi_intensities = volume[cam_roi > 0]

    # Compute threshold
    if config.intensity_method == 'otsu' and HAS_SKIMAGE:
        intensity_thresh = filters.threshold_otsu(roi_intensities)
    else:
        intensity_thresh = np.percentile(roi_intensities, config.intensity_percentile)

    # Initial mask
    mask = ((volume >= intensity_thresh) & (cam_roi > 0)).astype(np.uint8)

    # 3D region growing
    if config.region_growing and HAS_SCIPY:
        seed_thresh = np.percentile(roi_intensities, config.seed_percentile)
        seeds = ((volume >= seed_thresh) & (cam_roi > 0)).astype(np.uint8)

        if seeds.sum() > 0:
            mask = _region_grow_3d(volume, seeds, cam_roi, intensity_thresh * 0.8)

    # 3D morphological cleanup
    if HAS_SKIMAGE:
        mask = morphology.remove_small_objects(
            mask.astype(bool),
            min_size=config.min_region_size
        ).astype(np.uint8)

    if config.fill_holes and HAS_SCIPY:
        mask = binary_fill_holes(mask).astype(np.uint8)

    return mask


def _region_grow_3d(
    volume: np.ndarray,
    seeds: np.ndarray,
    roi_mask: np.ndarray,
    threshold: float,
    max_iterations: int = 50,
) -> np.ndarray:
    """3D region growing."""
    if not HAS_SCIPY:
        return seeds

    result = seeds.copy().astype(np.uint8)
    struct = ndimage.generate_binary_structure(3, 1)  # 6-connectivity

    for _ in range(max_iterations):
        dilated = binary_dilation(result, struct).astype(np.uint8)
        candidates = dilated & ~result
        valid = candidates & (volume >= threshold) & (roi_mask > 0)

        if not valid.any():
            break

        result = result | valid

    return result.astype(np.uint8)


# =============================================================================
# COMPARISON UTILITIES
# =============================================================================

def compare_geometry_sources(
    image: np.ndarray,
    cam: np.ndarray,
    cam_threshold: float = 0.3,
    intensity_config: Optional[IntensitySegmentationConfig] = None,
) -> dict:
    """
    Compare CAM-only vs CAM-guided-intensity segmentation.

    Args:
        image: Original image (2D or 3D)
        cam: CAM heatmap
        cam_threshold: Threshold for CAM-only approach
        intensity_config: Config for intensity-based approach

    Returns:
        Dict with both masks and comparison metrics
    """
    if intensity_config is None:
        intensity_config = IntensitySegmentationConfig(cam_threshold=cam_threshold)

    # CAM-only mask
    cam_mask = (cam >= cam_threshold).astype(np.uint8)

    # CAM-guided intensity mask
    if image.ndim == 2:
        intensity_result = segment_2d_intensity_in_cam(image, cam, intensity_config)
        intensity_mask = intensity_result.mask
        intensity_info = intensity_result.to_dict()
    else:
        intensity_mask, intensity_info = segment_3d_intensity_in_cam(
            image, cam, intensity_config, per_slice=True
        )

    # Compute comparison metrics
    cam_voxels = int(cam_mask.sum())
    intensity_voxels = int(intensity_mask.sum())

    # Overlap metrics
    intersection = (cam_mask & intensity_mask).sum()
    union = (cam_mask | intensity_mask).sum()
    iou = float(intersection / max(union, 1))
    dice = float(2 * intersection / max(cam_voxels + intensity_voxels, 1))

    return {
        'cam_mask': cam_mask,
        'intensity_mask': intensity_mask,
        'cam_voxels': cam_voxels,
        'intensity_voxels': intensity_voxels,
        'intersection': int(intersection),
        'union': int(union),
        'iou': iou,
        'dice': dice,
        'intensity_info': intensity_info,
    }


# =============================================================================
# CLI UTILITIES
# =============================================================================

def parse_intensity_config_args(parser):
    """Add intensity segmentation arguments to an argument parser."""
    parser.add_argument(
        '--geometry-source',
        type=str,
        default='cam',
        choices=GEOMETRY_SOURCES,
        help='Geometry source: cam (direct CAM threshold) or cam_guided_intensity (CAM-guided intensity segmentation)'
    )
    parser.add_argument(
        '--intensity-method',
        type=str,
        default='otsu',
        choices=['otsu', 'adaptive', 'percentile'],
        help='Intensity thresholding method for cam_guided_intensity'
    )
    parser.add_argument(
        '--intensity-percentile',
        type=float,
        default=70.0,
        help='Intensity percentile for percentile method'
    )
    parser.add_argument(
        '--no-region-growing',
        action='store_true',
        help='Disable region growing in intensity segmentation'
    )
    parser.add_argument(
        '--seed-percentile',
        type=float,
        default=90.0,
        help='Percentile for seed selection in region growing'
    )
    return parser


def intensity_config_from_args(args, cam_threshold: float = 0.3) -> IntensitySegmentationConfig:
    """Create IntensitySegmentationConfig from parsed arguments."""
    return IntensitySegmentationConfig(
        cam_threshold=cam_threshold,
        intensity_method=getattr(args, 'intensity_method', 'otsu'),
        intensity_percentile=getattr(args, 'intensity_percentile', 70.0),
        region_growing=not getattr(args, 'no_region_growing', False),
        seed_percentile=getattr(args, 'seed_percentile', 90.0),
    )


# =============================================================================
# MODULE EXPORTS
# =============================================================================

__all__ = [
    'GeometrySource',
    'GEOMETRY_SOURCES',
    'IntensitySegmentationConfig',
    'IntensitySegmentationResult',
    'segment_2d_intensity_in_cam',
    'segment_3d_intensity_in_cam',
    'compare_geometry_sources',
    'parse_intensity_config_args',
    'intensity_config_from_args',
]
