#!/usr/bin/env python3
"""
Tumor Mask Postprocessing Module

Converts raw GradCAM heatmaps into clean, segmentation-like binary masks.

GradCAM shows attention (where the model looks), NOT segmentation (tumor boundaries).
This module applies adaptive thresholding, connected component analysis, and morphological
operations to produce cleaner masks suitable for 3D projection.

Author: AutoScanAI Team
"""

import numpy as np
from typing import Tuple, Optional, Dict, Any
from scipy.ndimage import (
    gaussian_filter,
    binary_fill_holes,
    binary_erosion,
    binary_dilation,
    binary_closing,
    binary_opening
)
from skimage.measure import label, regionprops
from skimage.filters import threshold_otsu
from skimage.morphology import remove_small_objects, remove_small_holes


def postprocess_gradcam_to_mask(
    heatmap: np.ndarray,
    image: Optional[np.ndarray] = None,
    tumor_class: str = 'glioma',
    threshold_method: str = 'adaptive',
    percentile: float = 75.0,
    min_area_ratio: float = 0.005,
    max_area_ratio: float = 0.5,
    keep_top_k: int = 1,
    use_intensity_constraint: bool = False,
    intensity_percentile: float = 60.0,
    smooth_sigma: float = 1.5
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Convert GradCAM heatmap to clean binary tumor mask.

    This function applies a multi-stage pipeline:
    1. Normalize heatmap to 0-1
    2. Apply adaptive thresholding (Otsu, percentile, or hybrid)
    3. Filter by connected components (keep largest or top-k)
    4. Apply morphological closing and hole filling
    5. Optional: constrain by image intensity

    Args:
        heatmap: GradCAM heatmap (H, W), float values
        image: Original grayscale image (H, W), optional for intensity constraint
        tumor_class: Predicted tumor class ('glioma', 'meningioma', 'pituitary', 'notumor')
        threshold_method: 'otsu', 'percentile', 'adaptive' (hybrid), or 'fixed'
        percentile: Percentile for thresholding (e.g., 75 = top 25%)
        min_area_ratio: Minimum mask area as fraction of image (filter tiny regions)
        max_area_ratio: Maximum mask area as fraction of image (filter if too large)
        keep_top_k: Number of top connected components to keep (1 = largest only)
        use_intensity_constraint: If True, mask regions must also be in top intensity percentile
        intensity_percentile: Percentile for intensity constraint
        smooth_sigma: Gaussian sigma for final smoothing

    Returns:
        mask: Binary mask (H, W), uint8
        stats: Dictionary with processing statistics
    """
    stats = {
        'input_heatmap_range': (float(heatmap.min()), float(heatmap.max())),
        'threshold_method': threshold_method,
        'threshold_used': None,
        'components_found': 0,
        'components_kept': 0,
        'final_area_px': 0,
        'final_area_ratio': 0.0,
        'intensity_constraint_applied': use_intensity_constraint,
        'is_empty': True
    }

    H, W = heatmap.shape
    total_pixels = H * W

    # Handle notumor class - return empty mask
    if tumor_class.lower() == 'notumor':
        stats['reason'] = 'notumor class'
        return np.zeros((H, W), dtype=np.uint8), stats

    # Step 1: Normalize heatmap to 0-1
    heatmap_norm = heatmap.astype(np.float32)
    if heatmap_norm.max() > heatmap_norm.min():
        heatmap_norm = (heatmap_norm - heatmap_norm.min()) / (heatmap_norm.max() - heatmap_norm.min())
    else:
        # Constant heatmap - return empty
        stats['reason'] = 'constant heatmap'
        return np.zeros((H, W), dtype=np.uint8), stats

    # Step 2: Adaptive thresholding
    threshold = _compute_threshold(heatmap_norm, threshold_method, percentile, tumor_class)
    stats['threshold_used'] = float(threshold)

    # Apply threshold
    mask = heatmap_norm > threshold

    if mask.sum() == 0:
        stats['reason'] = 'threshold produced empty mask'
        return np.zeros((H, W), dtype=np.uint8), stats

    # Step 3: Connected component analysis
    mask, n_components, n_kept = _filter_components(
        mask,
        min_area=int(min_area_ratio * total_pixels),
        max_area=int(max_area_ratio * total_pixels),
        keep_top_k=keep_top_k
    )
    stats['components_found'] = n_components
    stats['components_kept'] = n_kept

    if mask.sum() == 0:
        stats['reason'] = 'component filtering produced empty mask'
        return np.zeros((H, W), dtype=np.uint8), stats

    # Step 4: Morphological operations
    mask = _apply_morphology(mask, tumor_class)

    # Step 5: Optional intensity constraint
    if use_intensity_constraint and image is not None:
        mask = _apply_intensity_constraint(mask, image, intensity_percentile)
        if mask.sum() == 0:
            stats['reason'] = 'intensity constraint produced empty mask'
            return np.zeros((H, W), dtype=np.uint8), stats

    # Step 6: Final smoothing
    if smooth_sigma > 0:
        mask_float = gaussian_filter(mask.astype(float), sigma=smooth_sigma)
        mask = mask_float > 0.5

    # Update stats
    final_area = mask.sum()
    stats['final_area_px'] = int(final_area)
    stats['final_area_ratio'] = float(final_area / total_pixels)
    stats['is_empty'] = final_area == 0

    return mask.astype(np.uint8), stats


def _compute_threshold(
    heatmap: np.ndarray,
    method: str,
    percentile: float,
    tumor_class: str
) -> float:
    """Compute threshold based on method and tumor type."""

    # Tumor-type specific adjustments
    # Gliomas tend to be more diffuse, meningiomas more focal
    type_adjustments = {
        'glioma': {'otsu_factor': 0.9, 'percentile_offset': -5},
        'meningioma': {'otsu_factor': 1.0, 'percentile_offset': 0},
        'pituitary': {'otsu_factor': 1.0, 'percentile_offset': 5},
        'notumor': {'otsu_factor': 1.2, 'percentile_offset': 10}
    }
    adj = type_adjustments.get(tumor_class.lower(), type_adjustments['glioma'])

    # Get non-zero values for more robust thresholding
    nonzero_vals = heatmap[heatmap > 0.05]
    if len(nonzero_vals) < 100:
        nonzero_vals = heatmap.flatten()

    if method == 'otsu':
        try:
            threshold = threshold_otsu(nonzero_vals) * adj['otsu_factor']
        except ValueError:
            threshold = 0.5

    elif method == 'percentile':
        effective_percentile = percentile + adj['percentile_offset']
        effective_percentile = np.clip(effective_percentile, 50, 95)
        threshold = np.percentile(nonzero_vals, effective_percentile)

    elif method == 'adaptive':
        # Hybrid approach: use Otsu as baseline, adjust with percentile
        try:
            otsu_thresh = threshold_otsu(nonzero_vals)
        except ValueError:
            otsu_thresh = 0.5

        effective_percentile = percentile + adj['percentile_offset']
        effective_percentile = np.clip(effective_percentile, 50, 95)
        percentile_thresh = np.percentile(nonzero_vals, effective_percentile)

        # Take the more conservative (higher) threshold, with tumor-type weighting
        threshold = 0.6 * otsu_thresh + 0.4 * percentile_thresh
        threshold *= adj['otsu_factor']

    elif method == 'fixed':
        # Simple fixed threshold at 0.5
        threshold = 0.5

    else:
        threshold = 0.5

    # Ensure threshold is reasonable
    threshold = np.clip(threshold, 0.1, 0.9)

    return float(threshold)


def _filter_components(
    mask: np.ndarray,
    min_area: int,
    max_area: int,
    keep_top_k: int
) -> Tuple[np.ndarray, int, int]:
    """
    Filter connected components by size.

    Returns:
        filtered_mask: Binary mask with only kept components
        n_components: Total number of components found
        n_kept: Number of components kept
    """
    # Label connected components
    labeled, n_components = label(mask, return_num=True)

    if n_components == 0:
        return mask, 0, 0

    # Get component properties
    props = regionprops(labeled)

    # Filter by area and sort by size
    valid_components = []
    for prop in props:
        area = prop.area
        if min_area <= area <= max_area:
            valid_components.append((prop.label, area))

    if not valid_components:
        # If no valid components, try keeping the largest anyway if it's not tiny
        if props:
            largest = max(props, key=lambda p: p.area)
            if largest.area >= min_area // 2:  # More lenient
                valid_components = [(largest.label, largest.area)]

    if not valid_components:
        return np.zeros_like(mask), n_components, 0

    # Sort by area (descending) and keep top k
    valid_components.sort(key=lambda x: x[1], reverse=True)
    keep_labels = [c[0] for c in valid_components[:keep_top_k]]

    # Create filtered mask
    filtered_mask = np.isin(labeled, keep_labels)

    return filtered_mask, n_components, len(keep_labels)


def _apply_morphology(mask: np.ndarray, tumor_class: str) -> np.ndarray:
    """
    Apply morphological operations based on tumor type.

    Gliomas: more aggressive smoothing (infiltrative boundaries)
    Meningiomas: preserve sharp edges (well-defined margins)
    Pituitary: compact, small region
    """
    if mask.sum() == 0:
        return mask

    # Tumor-type specific morphology parameters
    if tumor_class.lower() == 'glioma':
        # Gliomas are infiltrative - more smoothing
        closing_iterations = 3
        opening_iterations = 1
        fill_hole_size = 500
    elif tumor_class.lower() == 'meningioma':
        # Meningiomas have well-defined margins
        closing_iterations = 2
        opening_iterations = 1
        fill_hole_size = 200
    elif tumor_class.lower() == 'pituitary':
        # Pituitary tumors are compact
        closing_iterations = 2
        opening_iterations = 2
        fill_hole_size = 100
    else:
        closing_iterations = 2
        opening_iterations = 1
        fill_hole_size = 300

    # Morphological closing (fills gaps)
    mask = binary_closing(mask, iterations=closing_iterations)

    # Fill holes
    mask = binary_fill_holes(mask)

    # Remove small holes that fill_holes might miss
    try:
        mask = remove_small_holes(mask, area_threshold=fill_hole_size)
    except (TypeError, ValueError):
        pass  # Older scikit-image versions

    # Morphological opening (removes small protrusions)
    mask = binary_opening(mask, iterations=opening_iterations)

    # Remove any small objects that appeared
    try:
        mask = remove_small_objects(mask, min_size=50)
    except (TypeError, ValueError):
        pass

    return mask


def _apply_intensity_constraint(
    mask: np.ndarray,
    image: np.ndarray,
    percentile: float
) -> np.ndarray:
    """
    Constrain mask to regions with high image intensity.

    Tumors often appear as regions with different (usually higher) intensity.
    This filters out attention regions that don't correspond to actual
    intensity anomalies.
    """
    if image is None or mask.sum() == 0:
        return mask

    # Ensure mask and image have the same shape
    if mask.shape != image.shape[:2]:
        from scipy.ndimage import zoom as scipy_zoom
        # Resize image to match mask size
        target_h, target_w = mask.shape[:2]
        img_h, img_w = image.shape[:2]
        zoom_h = target_h / img_h
        zoom_w = target_w / img_w
        image = scipy_zoom(image, (zoom_h, zoom_w), order=1)

    # Normalize image
    image_norm = image.astype(np.float32)
    if image_norm.max() > image_norm.min():
        image_norm = (image_norm - image_norm.min()) / (image_norm.max() - image_norm.min())
    else:
        return mask

    # Compute intensity threshold
    intensity_thresh = np.percentile(image_norm, percentile)

    # Create intensity mask
    intensity_mask = image_norm > intensity_thresh

    # Combine with GradCAM mask (intersection)
    combined_mask = mask & intensity_mask

    # If intersection is too small, fall back to original mask
    if combined_mask.sum() < mask.sum() * 0.3:
        # Intersection lost too much area, use union weighted approach
        # Keep original mask but boost regions with high intensity
        return mask

    return combined_mask


def create_tumor_mask_from_heatmap(
    heatmap: np.ndarray,
    image: Optional[np.ndarray] = None,
    tumor_class: str = 'glioma',
    **kwargs
) -> np.ndarray:
    """
    Simplified interface - returns just the mask.

    Convenience wrapper around postprocess_gradcam_to_mask.
    """
    mask, _ = postprocess_gradcam_to_mask(
        heatmap=heatmap,
        image=image,
        tumor_class=tumor_class,
        **kwargs
    )
    return mask


def save_mask_artifacts(
    heatmap: np.ndarray,
    mask: np.ndarray,
    image: np.ndarray,
    output_dir,
    tumor_class: str = 'glioma',
    confidence: float = 0.0
) -> Dict[str, str]:
    """
    Save mask-related artifacts to output directory.

    Saves:
    - gradcam.png: Heatmap overlay on image
    - tumor_mask_2d.png: Binary mask
    - tumor_mask_overlay.png: Mask contour overlay on image

    Args:
        heatmap: GradCAM heatmap (H, W)
        mask: Binary tumor mask (H, W)
        image: Original grayscale image (H, W)
        output_dir: Output directory path
        tumor_class: Predicted tumor class
        confidence: Prediction confidence

    Returns:
        Dictionary of saved file paths
    """
    from pathlib import Path
    from PIL import Image as PILImage
    import matplotlib.pyplot as plt

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = {}

    # Normalize image for display
    if image.max() > 1:
        image_display = (image / image.max() * 255).astype(np.uint8)
    else:
        image_display = (image * 255).astype(np.uint8)

    # 1. Save GradCAM overlay
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(image_display, cmap='gray')
    ax.imshow(heatmap, cmap='jet', alpha=0.5)
    ax.set_title(f'GradCAM: {tumor_class} ({confidence*100:.1f}%)')
    ax.axis('off')
    gradcam_path = output_dir / 'gradcam.png'
    plt.savefig(gradcam_path, dpi=150, bbox_inches='tight', pad_inches=0.1)
    plt.close()
    paths['gradcam'] = str(gradcam_path)

    # 2. Save binary mask
    mask_path = output_dir / 'tumor_mask_2d.png'
    mask_img = (mask * 255).astype(np.uint8)
    PILImage.fromarray(mask_img).save(mask_path)
    paths['tumor_mask_2d'] = str(mask_path)

    # 3. Save mask overlay
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(image_display, cmap='gray')
    if mask.sum() > 0:
        ax.contour(mask, colors='red', linewidths=2)
    ax.set_title(f'Tumor Mask: {tumor_class}')
    ax.axis('off')
    overlay_path = output_dir / 'tumor_mask_overlay.png'
    plt.savefig(overlay_path, dpi=150, bbox_inches='tight', pad_inches=0.1)
    plt.close()
    paths['tumor_mask_overlay'] = str(overlay_path)

    return paths


# Convenience function for direct use in pipeline
def gradcam_to_tumor_mask(
    heatmap: np.ndarray,
    image: Optional[np.ndarray] = None,
    tumor_class: str = 'glioma'
) -> np.ndarray:
    """
    Quick conversion of GradCAM heatmap to tumor mask.

    Uses sensible defaults optimized for brain tumor MRI.

    Args:
        heatmap: GradCAM heatmap (H, W), values 0-1
        image: Optional grayscale image for intensity constraint
        tumor_class: 'glioma', 'meningioma', 'pituitary', or 'notumor'

    Returns:
        Binary mask (H, W), uint8
    """
    mask, _ = postprocess_gradcam_to_mask(
        heatmap=heatmap,
        image=image,
        tumor_class=tumor_class,
        threshold_method='adaptive',
        percentile=75.0,
        keep_top_k=1,
        use_intensity_constraint=(image is not None),
        smooth_sigma=1.5
    )
    return mask
