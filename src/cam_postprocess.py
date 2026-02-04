#!/usr/bin/env python3
"""
CAM Post-Processing Module
===========================

Provides configurable post-processing steps for CAM heatmaps:
1. Normalize CAM to [0, 1]
2. Threshold (fixed, percentile, or Otsu)
3. Keep only largest connected component (optional)
4. Morphological closing (optional, configurable kernel)

Usage:
    from cam_postprocess import postprocess_cam_mask, PostprocessConfig

    config = PostprocessConfig(
        keep_largest_cc=True,
        morph_kernel=5
    )
    mask = postprocess_cam_mask(cam_heatmap, threshold=0.3, config=config)

Author: AutoScanAI Team
"""

import numpy as np
from typing import Optional, Tuple, Dict, Any, Literal
from dataclasses import dataclass
from scipy import ndimage
from scipy.ndimage import binary_closing, binary_fill_holes
from skimage import filters, morphology
from skimage.measure import label, regionprops
import logging

logger = logging.getLogger(__name__)

# Threshold methods
ThresholdMethod = Literal['fixed', 'percentile', 'otsu', 'target_coverage']


@dataclass
class PostprocessConfig:
    """
    Configuration for CAM mask post-processing.

    Attributes:
        keep_largest_cc: If True, keep only the largest connected component
        morph_kernel: Kernel size for morphological closing (0 = disabled, 3 or 5 recommended)
        fill_holes: If True, fill holes in the mask
        min_size: Minimum component size to keep (pixels)
    """
    keep_largest_cc: bool = True
    morph_kernel: int = 0  # 0 = disabled, 3 or 5 for closing
    fill_holes: bool = True
    min_size: int = 50  # minimum pixels to keep a component


def normalize_cam(cam: np.ndarray) -> np.ndarray:
    """
    Normalize CAM heatmap to [0, 1] range.

    Args:
        cam: Input CAM heatmap (any range)

    Returns:
        Normalized CAM in [0, 1]
    """
    cam = cam.astype(np.float32)

    # Clip negative values
    cam = np.clip(cam, 0, None)

    # Normalize to [0, 1]
    cam_min, cam_max = cam.min(), cam.max()
    if cam_max > cam_min:
        cam = (cam - cam_min) / (cam_max - cam_min)
    else:
        cam = np.zeros_like(cam)

    return cam


def threshold_cam(
    cam: np.ndarray,
    method: ThresholdMethod = 'fixed',
    threshold: float = 0.3,
    percentile: float = 85.0,
    target_coverage: float = 0.10,
    coverage_tolerance: float = 0.01,
) -> Tuple[np.ndarray, float]:
    """
    Threshold CAM heatmap to create binary mask.

    Args:
        cam: Normalized CAM heatmap [0, 1]
        method: Thresholding method - 'fixed', 'percentile', 'otsu', or 'target_coverage'
        threshold: Fixed threshold value (for method='fixed')
        percentile: Percentile value (for method='percentile', e.g., 85 = top 15%)
        target_coverage: Target coverage fraction (for method='target_coverage', e.g., 0.10 = 10%)
        coverage_tolerance: Tolerance for target_coverage search (default 0.01 = 1%)

    Returns:
        (binary_mask, threshold_used) tuple
    """
    if method == 'fixed':
        thresh = threshold
    elif method == 'percentile':
        thresh = np.percentile(cam, percentile)
    elif method == 'otsu':
        # Only threshold non-zero values
        nonzero = cam[cam > 0]
        if len(nonzero) > 0:
            thresh = filters.threshold_otsu(nonzero)
        else:
            thresh = 0.5
    elif method == 'target_coverage':
        # Binary search for threshold that achieves target coverage
        thresh = _find_threshold_for_coverage(
            cam, target_coverage, coverage_tolerance
        )
    else:
        raise ValueError(f"Unknown threshold method: {method}")

    mask = (cam >= thresh).astype(np.uint8)
    return mask, float(thresh)


def _find_threshold_for_coverage(
    cam: np.ndarray,
    target_coverage: float,
    tolerance: float = 0.01,
    max_iterations: int = 50,
) -> float:
    """
    Find threshold that achieves target coverage using binary search.

    Args:
        cam: Normalized CAM heatmap [0, 1]
        target_coverage: Target coverage as fraction (e.g., 0.10 for 10%)
        tolerance: Acceptable deviation from target (e.g., 0.01 for 1%)
        max_iterations: Maximum binary search iterations

    Returns:
        Threshold value that achieves approximately target_coverage
    """
    total_pixels = cam.size

    # Binary search bounds
    low, high = 0.0, 1.0

    for _ in range(max_iterations):
        mid = (low + high) / 2.0
        mask = cam >= mid
        coverage = mask.sum() / total_pixels

        if abs(coverage - target_coverage) <= tolerance:
            return mid

        if coverage > target_coverage:
            # Too many pixels selected, increase threshold
            low = mid
        else:
            # Too few pixels selected, decrease threshold
            high = mid

    # Return best estimate
    return (low + high) / 2.0


def keep_largest_component(mask: np.ndarray) -> np.ndarray:
    """
    Keep only the largest connected component in a binary mask.

    Args:
        mask: Binary mask (H, W)

    Returns:
        Binary mask with only the largest component
    """
    if mask.sum() == 0:
        return mask

    labeled = label(mask)
    if labeled.max() == 0:
        return mask

    # Count pixels in each component (skip background = 0)
    component_sizes = np.bincount(labeled.flat)
    if len(component_sizes) <= 1:
        return mask

    # Find largest component (index 0 is background)
    # Get sizes excluding background
    component_sizes[0] = 0  # Ignore background
    largest_label = component_sizes.argmax()

    if largest_label == 0:
        return np.zeros_like(mask)

    return (labeled == largest_label).astype(np.uint8)


def apply_morphological_closing(
    mask: np.ndarray,
    kernel_size: int = 5
) -> np.ndarray:
    """
    Apply morphological closing to fill small gaps.

    Closing = dilation followed by erosion, which:
    - Fills small holes and gaps
    - Connects nearby regions
    - Smooths contours

    Args:
        mask: Binary mask (H, W)
        kernel_size: Size of structuring element (3, 5, or 7 recommended)

    Returns:
        Processed binary mask
    """
    if kernel_size <= 0:
        return mask

    if mask.sum() == 0:
        return mask

    # Create disk-shaped structuring element
    from skimage.morphology import disk
    selem = disk(kernel_size // 2)

    # Apply closing
    closed = morphology.binary_closing(mask.astype(bool), selem)

    return closed.astype(np.uint8)


def postprocess_cam_mask(
    cam: np.ndarray,
    threshold: float = 0.3,
    threshold_method: ThresholdMethod = 'fixed',
    percentile: float = 85.0,
    target_coverage: float = 0.10,
    coverage_tolerance: float = 0.01,
    config: Optional[PostprocessConfig] = None
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Full post-processing pipeline for CAM heatmap to binary mask.

    Pipeline:
    1. Normalize CAM to [0, 1]
    2. Threshold to create binary mask
    3. (Optional) Keep only largest connected component
    4. (Optional) Apply morphological closing
    5. (Optional) Fill holes

    Args:
        cam: Input CAM heatmap
        threshold: Threshold value (for fixed method)
        threshold_method: 'fixed', 'percentile', 'otsu', or 'target_coverage'
        percentile: Percentile for percentile method (e.g., 90 = top 10%)
        target_coverage: Target coverage fraction for target_coverage method (e.g., 0.10 = 10%)
        coverage_tolerance: Tolerance for target_coverage search (default 0.01 = 1%)
        config: PostprocessConfig with options. If None, uses defaults.

    Returns:
        (processed_mask, info) where:
            - processed_mask: Binary mask (H, W) as uint8
            - info: Dict with processing statistics
    """
    if config is None:
        config = PostprocessConfig()

    info = {
        'original_shape': list(cam.shape),
        'config': {
            'keep_largest_cc': config.keep_largest_cc,
            'morph_kernel': config.morph_kernel,
            'fill_holes': config.fill_holes,
            'min_size': config.min_size,
        },
        'threshold_method': threshold_method,
    }

    # Step 1: Normalize
    cam_norm = normalize_cam(cam)
    info['cam_stats'] = {
        'min': float(cam_norm.min()),
        'max': float(cam_norm.max()),
        'mean': float(cam_norm.mean()),
    }

    # Step 2: Threshold
    mask, thresh_used = threshold_cam(
        cam_norm,
        method=threshold_method,
        threshold=threshold,
        percentile=percentile,
        target_coverage=target_coverage,
        coverage_tolerance=coverage_tolerance,
    )
    info['threshold_used'] = thresh_used
    info['mask_pixels_after_threshold'] = int(mask.sum())

    # Step 3: Remove small components
    if config.min_size > 0 and mask.sum() > 0:
        mask = morphology.remove_small_objects(
            mask.astype(bool),
            min_size=config.min_size
        ).astype(np.uint8)
        info['mask_pixels_after_small_removal'] = int(mask.sum())

    # Step 4: Keep largest connected component
    if config.keep_largest_cc and mask.sum() > 0:
        # Count components before
        labeled_before = label(mask)
        n_components_before = labeled_before.max()

        mask = keep_largest_component(mask)

        info['components_before_largest_cc'] = int(n_components_before)
        info['mask_pixels_after_largest_cc'] = int(mask.sum())

    # Step 5: Morphological closing
    if config.morph_kernel > 0 and mask.sum() > 0:
        mask = apply_morphological_closing(mask, config.morph_kernel)
        info['mask_pixels_after_morph'] = int(mask.sum())

    # Step 6: Fill holes
    if config.fill_holes and mask.sum() > 0:
        mask = binary_fill_holes(mask).astype(np.uint8)
        info['mask_pixels_after_fill_holes'] = int(mask.sum())

    # Final stats
    info['final_mask_pixels'] = int(mask.sum())
    info['final_coverage_percent'] = float(mask.sum() / mask.size * 100)

    return mask, info


def compute_mask_metrics(mask: np.ndarray, cam: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """
    Compute metrics for a binary mask.

    Args:
        mask: Binary mask (H, W)
        cam: Optional CAM heatmap for intensity-weighted metrics

    Returns:
        Dict with metrics
    """
    h, w = mask.shape
    total_pixels = mask.size
    mask_pixels = mask.sum()

    metrics = {
        'mask_pixels': int(mask_pixels),
        'total_pixels': int(total_pixels),
        'coverage_percent': float(mask_pixels / total_pixels * 100),
    }

    if mask_pixels > 0:
        # Connected components
        labeled = label(mask)
        num_components = labeled.max()
        metrics['num_components'] = int(num_components)

        # Region properties for largest component
        if num_components > 0:
            regions = regionprops(labeled)
            largest_region = max(regions, key=lambda r: r.area)
            metrics['largest_component_area'] = int(largest_region.area)
            metrics['largest_component_bbox'] = list(largest_region.bbox)
            metrics['largest_component_centroid'] = list(largest_region.centroid)
            metrics['largest_component_eccentricity'] = float(largest_region.eccentricity)

        # Bounding box of entire mask
        rows = np.any(mask, axis=1)
        cols = np.any(mask, axis=0)
        if rows.any() and cols.any():
            y_min, y_max = np.where(rows)[0][[0, -1]]
            x_min, x_max = np.where(cols)[0][[0, -1]]
            metrics['bbox'] = [int(x_min), int(y_min), int(x_max - x_min + 1), int(y_max - y_min + 1)]

        # CAM intensity within mask
        if cam is not None:
            cam_norm = normalize_cam(cam)
            mask_cam = cam_norm[mask > 0]
            metrics['cam_mean_in_mask'] = float(mask_cam.mean())
            metrics['cam_max_in_mask'] = float(mask_cam.max())
            metrics['cam_std_in_mask'] = float(mask_cam.std())

    return metrics


# =============================================================================
# CLI UTILITIES
# =============================================================================

@dataclass
class ThresholdConfig:
    """
    Configuration for adaptive thresholding.

    Attributes:
        method: Threshold method - 'fixed', 'percentile', 'otsu', or 'target_coverage'
        threshold: Fixed threshold value (for method='fixed')
        percentile: Percentile value (for method='percentile', e.g., 90 = top 10%)
        target_coverage: Target coverage fraction (for method='target_coverage', e.g., 0.10 = 10%)
        coverage_tolerance: Tolerance for target_coverage search (default 0.01 = 1%)
    """
    method: ThresholdMethod = 'fixed'
    threshold: float = 0.3
    percentile: float = 90.0
    target_coverage: float = 0.10
    coverage_tolerance: float = 0.01


def parse_threshold_args(parser):
    """Add threshold-related arguments to an argument parser."""
    parser.add_argument(
        '--threshold-mode',
        type=str,
        default='fixed',
        choices=['fixed', 'percentile', 'otsu', 'target_coverage'],
        help='Thresholding method: fixed, percentile, otsu, or target_coverage (default=fixed)'
    )
    parser.add_argument(
        '--threshold',
        type=float,
        default=0.3,
        help='Fixed threshold value for fixed mode (default=0.3)'
    )
    parser.add_argument(
        '--percentile',
        type=float,
        default=90.0,
        help='Percentile for percentile mode (e.g., 90 = keep top 10%%, default=90)'
    )
    parser.add_argument(
        '--coverage-target',
        type=float,
        default=0.10,
        help='Target coverage fraction for target_coverage mode (e.g., 0.10 = 10%%, default=0.10)'
    )
    parser.add_argument(
        '--coverage-tolerance',
        type=float,
        default=0.01,
        help='Tolerance for target_coverage search (default=0.01)'
    )
    return parser


def threshold_config_from_args(args) -> ThresholdConfig:
    """Create ThresholdConfig from parsed arguments."""
    return ThresholdConfig(
        method=getattr(args, 'threshold_mode', 'fixed'),
        threshold=getattr(args, 'threshold', 0.3),
        percentile=getattr(args, 'percentile', 90.0),
        target_coverage=getattr(args, 'coverage_target', 0.10),
        coverage_tolerance=getattr(args, 'coverage_tolerance', 0.01),
    )


def parse_postprocess_args(parser):
    """Add post-processing arguments to an argument parser (includes threshold args)."""
    # Add threshold arguments
    parse_threshold_args(parser)

    # Add morphology/cleanup arguments
    parser.add_argument(
        '--postprocess-largest-cc',
        type=int,
        default=1,
        choices=[0, 1],
        help='Keep only largest connected component (0=disabled, 1=enabled, default=1)'
    )
    parser.add_argument(
        '--morph-kernel',
        type=int,
        default=0,
        choices=[0, 3, 5, 7],
        help='Morphological closing kernel size (0=disabled, 3/5/7=kernel size, default=0)'
    )
    parser.add_argument(
        '--fill-holes',
        type=int,
        default=1,
        choices=[0, 1],
        help='Fill holes in mask (0=disabled, 1=enabled, default=1)'
    )
    parser.add_argument(
        '--min-size',
        type=int,
        default=50,
        help='Minimum component size in pixels (default=50)'
    )
    return parser


def config_from_args(args) -> PostprocessConfig:
    """Create PostprocessConfig from parsed arguments."""
    return PostprocessConfig(
        keep_largest_cc=bool(args.postprocess_largest_cc),
        morph_kernel=args.morph_kernel,
        fill_holes=bool(getattr(args, 'fill_holes', 1)),
        min_size=getattr(args, 'min_size', 50),
    )


# =============================================================================
# MODULE EXPORTS
# =============================================================================

__all__ = [
    'PostprocessConfig',
    'ThresholdConfig',
    'ThresholdMethod',
    'normalize_cam',
    'threshold_cam',
    'keep_largest_component',
    'apply_morphological_closing',
    'postprocess_cam_mask',
    'compute_mask_metrics',
    'parse_postprocess_args',
    'parse_threshold_args',
    'config_from_args',
    'threshold_config_from_args',
]


if __name__ == '__main__':
    # Quick test
    print("Testing CAM post-processing...")

    # Create synthetic CAM
    cam = np.random.rand(224, 224).astype(np.float32)
    # Add a blob
    y, x = np.ogrid[:224, :224]
    blob1 = np.exp(-((x - 100)**2 + (y - 100)**2) / (2 * 30**2))
    blob2 = np.exp(-((x - 150)**2 + (y - 150)**2) / (2 * 20**2)) * 0.5
    cam = cam * 0.3 + blob1 * 0.7 + blob2 * 0.5
    cam = np.clip(cam, 0, 1)

    print(f"Input CAM shape: {cam.shape}")
    print(f"Input CAM range: [{cam.min():.3f}, {cam.max():.3f}]")

    # Test without post-processing
    config_none = PostprocessConfig(keep_largest_cc=False, morph_kernel=0)
    mask_none, info_none = postprocess_cam_mask(cam, threshold=0.3, config=config_none)
    print(f"\nWithout post-processing:")
    print(f"  Mask pixels: {info_none['final_mask_pixels']}")
    print(f"  Coverage: {info_none['final_coverage_percent']:.2f}%")

    # Test with largest CC only
    config_cc = PostprocessConfig(keep_largest_cc=True, morph_kernel=0)
    mask_cc, info_cc = postprocess_cam_mask(cam, threshold=0.3, config=config_cc)
    print(f"\nWith largest CC:")
    print(f"  Mask pixels: {info_cc['final_mask_pixels']}")
    print(f"  Coverage: {info_cc['final_coverage_percent']:.2f}%")

    # Test with full post-processing
    config_full = PostprocessConfig(keep_largest_cc=True, morph_kernel=5)
    mask_full, info_full = postprocess_cam_mask(cam, threshold=0.3, config=config_full)
    print(f"\nWith full post-processing (kernel=5):")
    print(f"  Mask pixels: {info_full['final_mask_pixels']}")
    print(f"  Coverage: {info_full['final_coverage_percent']:.2f}%")

    print("\nTest complete!")
