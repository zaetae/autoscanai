#!/usr/bin/env python3
"""
Brain Mask Extraction for MRI Images
=====================================

Extracts brain masks from MRI slices using two strategies:

**Primary — MNI Atlas alignment:**
  1. Load a 2D axial slice from a 3D brain atlas (NIfTI)
  2. Resize (affine-align) the atlas mask to the input image shape
  3. Return the aligned binary mask

**Fallback — Otsu + morphology** (if atlas unavailable or alignment fails):
  1. Otsu / percentile / adaptive thresholding
  2. Morphological operations (opening, closing, hole filling)
  3. Largest connected component selection

The brain mask is used to:
- Multiply CAM heatmaps to remove non-brain activations
- Improve tumor mask extraction by focusing on brain tissue
- Reduce false positives from skull/background regions

Usage:
    from brain_mask import get_brain_mask, extract_brain_mask

    # Recommended: atlas-first with Otsu fallback
    brain_mask = get_brain_mask(mri_image)

    # Legacy: Otsu-only
    brain_mask = extract_brain_mask(mri_image)

Author: AutoScanAI Team
Date: January 2025 / Updated February 2026
"""

import logging
from pathlib import Path

import numpy as np
from typing import Tuple, Optional, Literal, Dict, Any, Union, List
from dataclasses import dataclass
from scipy import ndimage
from skimage.filters import threshold_otsu
from skimage.morphology import opening, closing, dilation, disk, ball
from skimage.measure import label, regionprops
from skimage.transform import resize as sk_resize
import warnings

log = logging.getLogger("brain_mask")

# Default atlas path (relative to project root)
_DEFAULT_ATLAS_PATH = (
    Path(__file__).resolve().parent.parent
    / "results" / "atlas_brain" / "brain_3d_atlas.nii.gz"
)

# Module-level cache so we only load the atlas once
_atlas_cache: Dict[str, Any] = {}


# =============================================================================
# MNI / ATLAS BRAIN MASK
# =============================================================================


def load_atlas_brain_mask(
    atlas_path: Optional[Union[str, Path]] = None,
    slice_idx: Optional[int] = None,
    threshold: float = 0.05,
) -> np.ndarray:
    """Load a 2D brain mask from a 3D NIfTI brain atlas.

    Extracts an axial slice from the atlas volume and thresholds it to
    produce a binary mask.  By default the slice with the maximum brain
    coverage (most non-zero voxels) is selected.

    Parameters
    ----------
    atlas_path : path, optional
        Path to the NIfTI atlas file.  Defaults to the project's
        ``results/atlas_brain/brain_3d_atlas.nii.gz``.
    slice_idx : int, optional
        Axial slice index to extract.  ``None`` → pick the slice with
        the largest brain area.
    threshold : float
        Values above this in the atlas are considered brain tissue.

    Returns
    -------
    np.ndarray
        2-D binary mask (H, W) with ``True`` for brain voxels.

    Raises
    ------
    FileNotFoundError
        If the atlas file does not exist.
    ImportError
        If nibabel is not installed.
    """
    path = Path(atlas_path) if atlas_path else _DEFAULT_ATLAS_PATH
    cache_key = str(path)

    # Use cached volume if available
    if cache_key not in _atlas_cache:
        try:
            import nibabel as nib
        except ImportError:
            raise ImportError(
                "nibabel is required for atlas-based brain masking. "
                "Install with: pip install nibabel"
            )
        if not path.exists():
            raise FileNotFoundError(f"Atlas file not found: {path}")

        nii = nib.load(str(path))
        volume = nii.get_fdata().astype(np.float32)
        _atlas_cache[cache_key] = volume
        log.info("Loaded atlas volume %s  shape=%s", path.name, volume.shape)
    else:
        volume = _atlas_cache[cache_key]

    # Pick the best axial slice (axis 2)
    if slice_idx is None:
        # Find slice with maximum brain coverage
        brain_counts = (volume > threshold).sum(axis=(0, 1))
        slice_idx = int(np.argmax(brain_counts))
        log.debug("Auto-selected axial slice %d (brain pixels=%d)",
                  slice_idx, brain_counts[slice_idx])

    atlas_slice = volume[:, :, slice_idx]
    binary_mask = atlas_slice > threshold

    log.info("Atlas mask: slice=%d, coverage=%.1f%%",
             slice_idx, 100 * binary_mask.sum() / binary_mask.size)
    return binary_mask


def align_atlas_mask(
    atlas_mask: np.ndarray,
    target_shape: Tuple[int, int],
) -> np.ndarray:
    """Resize (affine-align) a 2D atlas mask to a target image shape.

    Uses nearest-neighbour interpolation to preserve the binary nature
    of the mask.

    Parameters
    ----------
    atlas_mask : np.ndarray
        2-D binary atlas mask.
    target_shape : (int, int)
        Desired output (H, W).

    Returns
    -------
    np.ndarray
        Resized binary mask with shape ``target_shape``.
    """
    if atlas_mask.shape == target_shape:
        return atlas_mask

    resized = sk_resize(
        atlas_mask.astype(np.float32),
        target_shape,
        order=0,            # nearest-neighbour
        preserve_range=True,
        anti_aliasing=False,
    )
    return resized > 0.5


def get_brain_mask(
    mri_image: np.ndarray,
    method: Literal["auto", "atlas", "otsu", "percentile", "adaptive"] = "auto",
    atlas_path: Optional[Union[str, Path]] = None,
    atlas_slice_idx: Optional[int] = None,
    morphology_radius: int = 3,
    fill_holes: bool = True,
    keep_largest: bool = True,
    min_brain_fraction: float = 0.05,
    max_brain_fraction: float = 0.95,
) -> np.ndarray:
    """Get a binary brain mask — atlas-first with Otsu fallback.

    Parameters
    ----------
    mri_image : np.ndarray
        2-D or 3-D MRI image (H, W) or (H, W, C).
    method : str
        ``"auto"`` — try atlas first, fall back to Otsu on failure.
        ``"atlas"`` — use atlas only (raises on failure).
        ``"otsu"`` / ``"percentile"`` / ``"adaptive"`` — pass through
        to :func:`extract_brain_mask`.
    atlas_path : path, optional
        Override the default atlas NIfTI path.
    atlas_slice_idx : int, optional
        Override automatic slice selection.
    morphology_radius, fill_holes, keep_largest,
    min_brain_fraction, max_brain_fraction :
        Forwarded to :func:`extract_brain_mask` when using
        Otsu/percentile/adaptive methods.

    Returns
    -------
    np.ndarray
        Binary mask (H, W) with ``True`` for brain regions.
    """
    # Determine 2-D target shape
    if mri_image.ndim == 3:
        target_shape = mri_image.shape[:2]
    else:
        target_shape = mri_image.shape

    # ── atlas-based path ──────────────────────────────────────────────
    if method in ("auto", "atlas"):
        try:
            atlas_mask = load_atlas_brain_mask(
                atlas_path=atlas_path,
                slice_idx=atlas_slice_idx,
            )
            aligned = align_atlas_mask(atlas_mask, target_shape)

            # Validate: mask should cover a reasonable fraction
            coverage = aligned.sum() / aligned.size
            if coverage < min_brain_fraction:
                raise ValueError(
                    f"Atlas mask coverage too small ({coverage:.1%})"
                )
            if coverage > max_brain_fraction:
                log.warning("Atlas mask coverage %.1f%% is large", 100 * coverage)

            log.info("Using atlas brain mask (coverage=%.1f%%)", 100 * coverage)
            return aligned.astype(bool)

        except Exception as exc:
            if method == "atlas":
                raise  # user explicitly asked for atlas — don't silently fall back
            log.warning("Atlas brain mask failed (%s), falling back to Otsu", exc)

    # ── Otsu / percentile / adaptive fallback ─────────────────────────
    otsu_method = method if method in ("otsu", "percentile", "adaptive") else "otsu"
    return extract_brain_mask(
        mri_image,
        method=otsu_method,
        morphology_radius=morphology_radius,
        fill_holes=fill_holes,
        keep_largest=keep_largest,
        min_brain_fraction=min_brain_fraction,
        max_brain_fraction=max_brain_fraction,
    )


# =============================================================================
# BRAIN MASK EXTRACTION (Otsu / percentile / adaptive)
# =============================================================================

def extract_brain_mask(
    mri_image: np.ndarray,
    method: Literal["otsu", "percentile", "adaptive"] = "otsu",
    percentile: float = 10.0,
    morphology_radius: int = 3,
    fill_holes: bool = True,
    keep_largest: bool = True,
    min_brain_fraction: float = 0.05,
    max_brain_fraction: float = 0.95,
) -> np.ndarray:
    """
    Extract a rough brain mask from an MRI slice.

    Args:
        mri_image: 2D MRI image (H, W), any value range
        method: Thresholding method
            - "otsu": Otsu's automatic thresholding
            - "percentile": Threshold at given percentile
            - "adaptive": Adaptive based on image statistics
        percentile: Percentile for thresholding (used if method="percentile")
        morphology_radius: Radius for morphological operations
        fill_holes: Whether to fill holes in the mask
        keep_largest: Whether to keep only the largest connected component
        min_brain_fraction: Minimum expected brain area fraction
        max_brain_fraction: Maximum expected brain area fraction

    Returns:
        Binary mask (H, W) with True for brain regions
    """
    # Ensure 2D
    if mri_image.ndim == 3:
        if mri_image.shape[2] == 1:
            mri_image = mri_image[:, :, 0]
        else:
            mri_image = np.mean(mri_image, axis=2)

    # Normalize to 0-1 range
    img = mri_image.astype(np.float32)
    img_min, img_max = img.min(), img.max()
    if img_max > img_min:
        img = (img - img_min) / (img_max - img_min)
    else:
        # Constant image - return empty mask
        return np.zeros(mri_image.shape[:2], dtype=bool)

    # Step 1: Initial thresholding
    if method == "otsu":
        try:
            threshold = threshold_otsu(img)
        except ValueError:
            # Otsu fails on constant or near-constant images
            threshold = 0.5
        mask = img > threshold

    elif method == "percentile":
        threshold = np.percentile(img, percentile)
        mask = img > threshold

    elif method == "adaptive":
        # Adaptive: use Otsu but adjust based on image statistics
        try:
            otsu_thresh = threshold_otsu(img)
        except ValueError:
            otsu_thresh = 0.5

        # Adjust threshold based on image brightness
        mean_val = img.mean()
        if mean_val < 0.2:
            # Dark image - lower threshold
            threshold = otsu_thresh * 0.7
        elif mean_val > 0.6:
            # Bright image - higher threshold
            threshold = otsu_thresh * 1.2
        else:
            threshold = otsu_thresh

        threshold = np.clip(threshold, 0.05, 0.95)
        mask = img > threshold

    else:
        raise ValueError(f"Unknown method: {method}")

    # Step 2: Morphological operations
    selem = disk(morphology_radius)

    # Opening removes small bright spots (noise)
    mask = opening(mask, selem)

    # Closing fills small gaps
    mask = closing(mask, selem)

    # Step 3: Fill holes
    if fill_holes:
        mask = ndimage.binary_fill_holes(mask)

    # Step 4: Keep largest connected component
    if keep_largest:
        mask = _keep_largest_component(mask)

    # Step 5: Validate brain fraction
    brain_fraction = mask.sum() / mask.size
    if brain_fraction < min_brain_fraction:
        warnings.warn(
            f"Brain mask too small ({brain_fraction:.1%}), "
            f"returning full image mask"
        )
        return np.ones(mri_image.shape[:2], dtype=bool)

    if brain_fraction > max_brain_fraction:
        warnings.warn(
            f"Brain mask too large ({brain_fraction:.1%}), "
            f"may include non-brain regions"
        )

    return mask


def _keep_largest_component(mask: np.ndarray) -> np.ndarray:
    """Keep only the largest connected component in a binary mask."""
    labeled = label(mask)
    if labeled.max() == 0:
        return mask

    regions = regionprops(labeled)
    if not regions:
        return mask

    largest = max(regions, key=lambda r: r.area)
    return labeled == largest.label


# =============================================================================
# APPLY BRAIN MASK TO CAM
# =============================================================================

def apply_brain_mask_to_cam(
    cam: np.ndarray,
    brain_mask: np.ndarray,
    soft_edge: bool = True,
    edge_width: int = 5,
    background_value: float = 0.0,
) -> np.ndarray:
    """
    Apply brain mask to CAM heatmap.

    Args:
        cam: CAM heatmap (H, W), values typically 0-1
        brain_mask: Binary brain mask (H, W)
        soft_edge: Whether to create soft edges at mask boundary
        edge_width: Width of soft edge transition
        background_value: Value to use for masked-out regions

    Returns:
        Masked CAM heatmap
    """
    # Resize brain mask if needed
    if brain_mask.shape != cam.shape:
        brain_mask = sk_resize(
            brain_mask.astype(float),
            cam.shape,
            order=0,  # Nearest neighbor for binary mask
            preserve_range=True,
        ) > 0.5

    if soft_edge and edge_width > 0:
        # Create soft mask with gradient at edges
        soft_mask = _create_soft_mask(brain_mask, edge_width)
        masked_cam = cam * soft_mask + background_value * (1 - soft_mask)
    else:
        # Hard mask
        masked_cam = np.where(brain_mask, cam, background_value)

    return masked_cam.astype(np.float32)


def _create_soft_mask(
    binary_mask: np.ndarray,
    edge_width: int,
) -> np.ndarray:
    """
    Create a soft mask with gradient edges.

    Args:
        binary_mask: Binary mask (H, W)
        edge_width: Width of soft edge

    Returns:
        Soft mask with values 0-1
    """
    # Distance transform from mask boundary
    dist_inside = ndimage.distance_transform_edt(binary_mask)
    dist_outside = ndimage.distance_transform_edt(~binary_mask)

    # Create soft transition
    soft_mask = np.clip(dist_inside / edge_width, 0, 1)

    return soft_mask.astype(np.float32)


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def get_masked_cam(
    mri_image: np.ndarray,
    cam: np.ndarray,
    method: str = "otsu",
    soft_edge: bool = True,
    return_mask: bool = False,
) -> np.ndarray:
    """
    Extract brain mask and apply to CAM in one step.

    Args:
        mri_image: Original MRI image
        cam: CAM heatmap
        method: Brain mask extraction method
        soft_edge: Whether to use soft edges
        return_mask: If True, return (masked_cam, brain_mask) tuple

    Returns:
        Masked CAM, or (masked_cam, brain_mask) if return_mask=True
    """
    brain_mask = extract_brain_mask(mri_image, method=method)
    masked_cam = apply_brain_mask_to_cam(cam, brain_mask, soft_edge=soft_edge)

    if return_mask:
        return masked_cam, brain_mask
    return masked_cam


def extract_tumor_mask_with_brain_constraint(
    cam: np.ndarray,
    brain_mask: np.ndarray,
    threshold: float = 0.5,
    min_size: int = 100,
) -> np.ndarray:
    """
    Extract tumor mask from CAM, constrained to brain region.

    Args:
        cam: CAM heatmap (H, W)
        brain_mask: Binary brain mask (H, W)
        threshold: CAM threshold for tumor detection
        min_size: Minimum tumor region size in pixels

    Returns:
        Binary tumor mask
    """
    # Resize brain mask if needed
    if brain_mask.shape != cam.shape:
        brain_mask = sk_resize(
            brain_mask.astype(float),
            cam.shape,
            order=0,
            preserve_range=True,
        ) > 0.5

    # Threshold CAM
    tumor_mask = cam > threshold

    # Constrain to brain region
    tumor_mask = tumor_mask & brain_mask

    # Remove small regions
    labeled = label(tumor_mask)
    for region in regionprops(labeled):
        if region.area < min_size:
            tumor_mask[labeled == region.label] = False

    return tumor_mask


@dataclass
class ComponentFilterResult:
    """Result of connected component filtering on CAM-derived mask."""
    mask: np.ndarray  # Final binary mask
    num_components_initial: int  # Components before filtering
    num_components_kept: int  # Components after filtering
    kept_area_px: int  # Total area of kept components
    removed_area_px: int  # Total area of removed components
    kept_area_ratio: float  # kept_area / initial_area
    component_areas: List[int]  # Areas of kept components (sorted descending)

    def __repr__(self):
        return (
            f"ComponentFilterResult("
            f"components: {self.num_components_initial}→{self.num_components_kept}, "
            f"kept_ratio: {self.kept_area_ratio:.1%}, "
            f"kept_area: {self.kept_area_px}px)"
        )

    def log_summary(self, logger=None):
        """Log a summary of the filtering results."""
        msg = (
            f"Connected Component Filter: "
            f"{self.num_components_initial} components found, "
            f"{self.num_components_kept} kept, "
            f"kept_area_ratio={self.kept_area_ratio:.2%}, "
            f"areas={self.component_areas[:5]}{'...' if len(self.component_areas) > 5 else ''}"
        )
        if logger:
            logger.info(msg)
        else:
            print(f"[CAM-MASK] {msg}")
        return msg


def extract_tumor_mask_refined(
    cam: np.ndarray,
    threshold: float = 0.5,
    min_area_px: int = 50,
    keep_top_k: Optional[int] = None,
    keep_largest_only: bool = False,
    brain_mask: Optional[np.ndarray] = None,
    return_stats: bool = True,
    log_results: bool = True,
    logger: Optional[Any] = None,
) -> Union[np.ndarray, Tuple[np.ndarray, ComponentFilterResult]]:
    """
    Extract tumor mask from CAM with connected component filtering.

    Applies threshold to CAM, then filters connected components by:
    1. Minimum area (min_area_px)
    2. Keep only top-k largest (if keep_top_k specified)
    3. Or keep only the single largest (if keep_largest_only)

    Args:
        cam: CAM heatmap (H, W), values 0-1
        threshold: CAM threshold for binarization
        min_area_px: Minimum component area in pixels (smaller removed)
        keep_top_k: Keep only the k largest components (None = keep all above min_area)
        keep_largest_only: If True, keep only the single largest component
        brain_mask: Optional brain mask to constrain results
        return_stats: If True, return (mask, ComponentFilterResult) tuple
        log_results: If True, log filtering statistics
        logger: Optional logger (uses print if None)

    Returns:
        Binary mask, or (mask, ComponentFilterResult) if return_stats=True

    Example:
        >>> mask, stats = extract_tumor_mask_refined(cam, threshold=0.5, min_area_px=100)
        [CAM-MASK] Connected Component Filter: 5 components found, 2 kept, kept_ratio=85.3%
        >>> stats.num_components_kept
        2
        >>> stats.kept_area_ratio
        0.853
    """
    # Validate inputs
    if cam.ndim != 2:
        raise ValueError(f"CAM must be 2D, got shape {cam.shape}")

    if keep_largest_only and keep_top_k is not None:
        warnings.warn("keep_largest_only=True overrides keep_top_k")
        keep_top_k = 1

    if keep_largest_only:
        keep_top_k = 1

    # Step 1: Threshold CAM to get binary mask
    binary_mask = cam > threshold

    # Step 2: Apply brain mask constraint if provided
    if brain_mask is not None:
        if brain_mask.shape != cam.shape:
            brain_mask = sk_resize(
                brain_mask.astype(float),
                cam.shape,
                order=0,
                preserve_range=True,
            ) > 0.5
        binary_mask = binary_mask & brain_mask

    # Step 3: Connected component analysis
    labeled, num_features = ndimage.label(binary_mask)

    if num_features == 0:
        # No components found
        result = ComponentFilterResult(
            mask=binary_mask,
            num_components_initial=0,
            num_components_kept=0,
            kept_area_px=0,
            removed_area_px=0,
            kept_area_ratio=0.0,
            component_areas=[],
        )
        if log_results:
            result.log_summary(logger)
        return (binary_mask, result) if return_stats else binary_mask

    # Get component properties
    regions = regionprops(labeled)
    initial_total_area = sum(r.area for r in regions)

    # Sort by area (largest first)
    regions_sorted = sorted(regions, key=lambda r: r.area, reverse=True)

    # Step 4: Filter by minimum area
    regions_filtered = [r for r in regions_sorted if r.area >= min_area_px]

    # Step 5: Keep top-k if specified
    if keep_top_k is not None and len(regions_filtered) > keep_top_k:
        regions_filtered = regions_filtered[:keep_top_k]

    # Step 6: Build final mask
    final_mask = np.zeros_like(binary_mask)
    kept_areas = []

    for region in regions_filtered:
        final_mask[labeled == region.label] = True
        kept_areas.append(region.area)

    # Calculate statistics
    kept_area_px = sum(kept_areas)
    removed_area_px = initial_total_area - kept_area_px
    kept_area_ratio = kept_area_px / initial_total_area if initial_total_area > 0 else 0.0

    result = ComponentFilterResult(
        mask=final_mask,
        num_components_initial=num_features,
        num_components_kept=len(regions_filtered),
        kept_area_px=kept_area_px,
        removed_area_px=removed_area_px,
        kept_area_ratio=kept_area_ratio,
        component_areas=kept_areas,
    )

    if log_results:
        result.log_summary(logger)

    return (final_mask, result) if return_stats else final_mask


def filter_mask_components(
    binary_mask: np.ndarray,
    min_area_px: int = 50,
    keep_top_k: Optional[int] = None,
    keep_largest_only: bool = False,
    log_results: bool = True,
    logger: Optional[Any] = None,
) -> Tuple[np.ndarray, ComponentFilterResult]:
    """
    Filter connected components in an existing binary mask.

    Convenience function when you already have a binary mask and just
    want to apply component filtering.

    Args:
        binary_mask: Input binary mask (H, W)
        min_area_px: Minimum component area to keep
        keep_top_k: Keep only k largest components
        keep_largest_only: Keep only the single largest
        log_results: Log filtering statistics
        logger: Optional logger

    Returns:
        (filtered_mask, ComponentFilterResult)
    """
    # Convert to float CAM with 1.0 for mask, 0.0 for background
    cam_like = binary_mask.astype(np.float32)

    return extract_tumor_mask_refined(
        cam=cam_like,
        threshold=0.5,
        min_area_px=min_area_px,
        keep_top_k=keep_top_k,
        keep_largest_only=keep_largest_only,
        brain_mask=None,
        return_stats=True,
        log_results=log_results,
        logger=logger,
    )


# =============================================================================
# VISUALIZATION
# =============================================================================

def create_brain_mask_comparison(
    mri_image: np.ndarray,
    cam_original: np.ndarray,
    cam_masked: np.ndarray,
    brain_mask: np.ndarray,
    output_path: Optional[str] = None,
    title: str = "Brain Mask Effect on CAM",
) -> np.ndarray:
    """
    Create side-by-side comparison of CAM before/after brain masking.

    Args:
        mri_image: Original MRI image
        cam_original: Original CAM heatmap
        cam_masked: Brain-masked CAM heatmap
        brain_mask: Binary brain mask
        output_path: Optional path to save figure
        title: Figure title

    Returns:
        Figure as numpy array
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    # Normalize MRI for display
    mri_disp = mri_image.astype(np.float32)
    if mri_disp.ndim == 3:
        mri_disp = mri_disp[:, :, 0] if mri_disp.shape[2] == 1 else np.mean(mri_disp, axis=2)
    if mri_disp.max() > 1:
        mri_disp = mri_disp / 255.0

    # Resize CAMs to MRI size if needed
    if cam_original.shape != mri_disp.shape:
        cam_original = sk_resize(cam_original, mri_disp.shape, order=1, preserve_range=True)
    if cam_masked.shape != mri_disp.shape:
        cam_masked = sk_resize(cam_masked, mri_disp.shape, order=1, preserve_range=True)
    if brain_mask.shape != mri_disp.shape:
        brain_mask = sk_resize(brain_mask.astype(float), mri_disp.shape, order=0, preserve_range=True) > 0.5

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle(title, fontsize=14, fontweight='bold')

    # Row 1: MRI, Brain Mask, MRI with mask overlay
    ax = axes[0, 0]
    ax.imshow(mri_disp, cmap='gray')
    ax.set_title("Original MRI")
    ax.axis('off')

    ax = axes[0, 1]
    ax.imshow(brain_mask, cmap='gray')
    ax.set_title(f"Brain Mask\n({brain_mask.sum()/brain_mask.size:.1%} coverage)")
    ax.axis('off')

    ax = axes[0, 2]
    ax.imshow(mri_disp, cmap='gray')
    ax.contour(brain_mask, levels=[0.5], colors=['cyan'], linewidths=2)
    ax.set_title("MRI with Mask Contour")
    ax.axis('off')

    # Row 2: Original CAM, Masked CAM, Difference
    ax = axes[1, 0]
    ax.imshow(mri_disp, cmap='gray', alpha=0.7)
    im = ax.imshow(cam_original, cmap='jet', alpha=0.5, vmin=0, vmax=1)
    ax.set_title("BEFORE: Original CAM")
    ax.axis('off')

    ax = axes[1, 1]
    ax.imshow(mri_disp, cmap='gray', alpha=0.7)
    im = ax.imshow(cam_masked, cmap='jet', alpha=0.5, vmin=0, vmax=1)
    ax.set_title("AFTER: Brain-Masked CAM")
    ax.axis('off')

    ax = axes[1, 2]
    diff = cam_original - cam_masked
    ax.imshow(diff, cmap='RdBu_r', vmin=-0.5, vmax=0.5)
    ax.set_title(f"Difference (removed activations)\nMax diff: {diff.max():.2f}")
    ax.axis('off')
    plt.colorbar(im, ax=axes[1, :], orientation='horizontal',
                 fraction=0.05, pad=0.1, label='CAM Intensity')

    # Add statistics
    orig_sum = cam_original.sum()
    masked_sum = cam_masked.sum()
    reduction = (orig_sum - masked_sum) / orig_sum * 100 if orig_sum > 0 else 0

    stats_text = (
        f"Statistics:\n"
        f"Original CAM sum: {orig_sum:.1f}\n"
        f"Masked CAM sum: {masked_sum:.1f}\n"
        f"Reduction: {reduction:.1f}%\n"
        f"Brain coverage: {brain_mask.sum()/brain_mask.size:.1%}"
    )
    fig.text(0.02, 0.02, stats_text, fontsize=10, fontfamily='monospace',
             verticalalignment='bottom',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Saved comparison to: {output_path}")

    # Convert to numpy array
    fig.canvas.draw()
    try:
        img_array = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
    except AttributeError:
        img_array = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        img_array = img_array.reshape(fig.canvas.get_width_height()[::-1] + (3,))

    plt.close(fig)
    return img_array


# =============================================================================
# BATCH PROCESSING
# =============================================================================

def process_cam_with_brain_mask(
    mri_image: np.ndarray,
    cam: np.ndarray,
    method: str = "otsu",
    soft_edge: bool = True,
    return_all: bool = False,
) -> Dict[str, Any]:
    """
    Full pipeline: extract brain mask and apply to CAM.

    Args:
        mri_image: Original MRI image
        cam: CAM heatmap
        method: Brain mask extraction method
        soft_edge: Whether to use soft edges
        return_all: If True, return all intermediate results

    Returns:
        Dict with 'masked_cam' and optionally other results
    """
    # Extract brain mask
    brain_mask = extract_brain_mask(mri_image, method=method)

    # Apply to CAM
    masked_cam = apply_brain_mask_to_cam(cam, brain_mask, soft_edge=soft_edge)

    result = {
        'masked_cam': masked_cam,
        'brain_mask': brain_mask,
    }

    if return_all:
        result['original_cam'] = cam
        result['brain_fraction'] = brain_mask.sum() / brain_mask.size
        result['cam_reduction'] = 1 - (masked_cam.sum() / cam.sum()) if cam.sum() > 0 else 0

    return result


# =============================================================================
# MODULE EXPORTS
# =============================================================================

__all__ = [
    # Atlas-based brain mask (primary)
    'load_atlas_brain_mask',
    'align_atlas_mask',
    'get_brain_mask',
    # Core functions (Otsu/percentile/adaptive)
    'extract_brain_mask',
    'apply_brain_mask_to_cam',
    'get_masked_cam',
    'extract_tumor_mask_with_brain_constraint',
    # Connected component filtering
    'extract_tumor_mask_refined',
    'filter_mask_components',
    'ComponentFilterResult',
    # Visualization
    'create_brain_mask_comparison',
    # Batch processing
    'process_cam_with_brain_mask',
]


if __name__ == "__main__":
    # Demo with synthetic data
    print("Brain Mask Module Demo")
    print("=" * 50)

    # Create synthetic MRI-like image
    np.random.seed(42)
    size = 224

    # Background
    mri = np.zeros((size, size), dtype=np.float32)

    # Brain region (ellipse)
    y, x = np.ogrid[:size, :size]
    center = size // 2
    brain_region = ((x - center) ** 2 / (0.4 * size) ** 2 +
                    (y - center) ** 2 / (0.45 * size) ** 2) < 1
    mri[brain_region] = 0.5 + np.random.rand(brain_region.sum()) * 0.3

    # Add some noise
    mri += np.random.rand(size, size) * 0.1

    # Fake CAM with activations inside and outside brain
    cam = np.zeros((size, size), dtype=np.float32)
    # Tumor-like activation inside brain
    tumor_region = ((x - center - 20) ** 2 + (y - center + 10) ** 2) < 400
    cam[tumor_region] = 0.8

    # Spurious activation outside brain
    outside_region = ((x - 30) ** 2 + (y - 30) ** 2) < 200
    cam[outside_region] = 0.6

    # Extract brain mask and apply
    brain_mask = extract_brain_mask(mri)
    masked_cam = apply_brain_mask_to_cam(cam, brain_mask)

    print(f"MRI shape: {mri.shape}")
    print(f"CAM shape: {cam.shape}")
    print(f"Brain mask coverage: {brain_mask.sum()/brain_mask.size:.1%}")
    print(f"Original CAM sum: {cam.sum():.1f}")
    print(f"Masked CAM sum: {masked_cam.sum():.1f}")
    print(f"Reduction: {(1 - masked_cam.sum()/cam.sum())*100:.1f}%")

    # Create visualization
    from pathlib import Path
    output_dir = Path(__file__).parent.parent / "reports" / "brain_mask_demo"
    output_dir.mkdir(parents=True, exist_ok=True)

    create_brain_mask_comparison(
        mri, cam, masked_cam, brain_mask,
        output_path=output_dir / "brain_mask_demo.png",
        title="Brain Mask Demo (Synthetic Data)"
    )

    print(f"\nDemo visualization saved to: {output_dir}")
