#!/usr/bin/env python3
"""
CAM Volume Module
==================

Computes 3D CAM volumes from MRI data by processing each slice,
then applies threshold, 3D morphology, and connected components
to generate a tumor mask.

Requires spacing metadata for meaningful volume calculations.
If spacing is unknown, mm-based metrics are set to null.

Author: AutoScanAI Team
Date: January 2025
"""

import numpy as np
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Union, Callable, Literal
import json

# Import adaptive thresholding utilities
try:
    from cam_postprocess import (
        ThresholdMethod,
        threshold_cam as threshold_cam_2d,
        ThresholdConfig,
    )
    HAS_CAM_POSTPROCESS = True
except ImportError:
    HAS_CAM_POSTPROCESS = False
    ThresholdMethod = Literal['fixed', 'percentile', 'otsu', 'target_coverage']

try:
    from scipy import ndimage
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

try:
    from skimage import morphology as sk_morphology
    from skimage.measure import label, regionprops
    HAS_SKIMAGE = True
except ImportError:
    HAS_SKIMAGE = False

# Centralized metrics module
try:
    from metrics import compute_3d_metrics, Metrics3D
    HAS_METRICS_MODULE = True
except ImportError:
    HAS_METRICS_MODULE = False


# =============================================================================
# CONSTANTS
# =============================================================================

DEFAULT_CAM_THRESHOLD = 0.5
DEFAULT_MIN_VOLUME_VOXELS = 50
DEFAULT_MORPHOLOGY_RADIUS = 2

# Mesh cleanup defaults
DEFAULT_DECIMATE_RATIO = 0.5  # Keep 50% of triangles
DEFAULT_SMOOTH_ITERATIONS = 10
DEFAULT_SMOOTH_RELAXATION = 0.1

# Sanity check thresholds
TUMOR_BRAIN_RATIO_WARNING = 0.15  # 15% - warn if tumor > 15% of brain
TUMOR_BRAIN_RATIO_CAP = 0.30  # 30% - cap visualization if > 30%
TUMOR_BRAIN_RATIO_CRITICAL = 0.50  # 50% - likely segmentation error

# Transform tolerance for mismatch detection
TRANSFORM_TOLERANCE_TRANSLATION = 1e-3  # mm
TRANSFORM_TOLERANCE_ROTATION = 1e-6  # radians
TRANSFORM_TOLERANCE_SCALE = 1e-6

# Slice quality filter defaults
DEFAULT_MIN_CONFIDENCE = 0.8
DEFAULT_MIN_PEAKINESS = 2.0
DEFAULT_MAX_COVERAGE = 0.25
DEFAULT_MAX_ENTROPY = 12.0  # bits


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class SpacingMetadata:
    """Voxel spacing metadata."""
    spacing: Optional[Tuple[float, float, float]] = None  # (z, y, x) or (x, y, z)
    spacing_order: str = "zyx"  # Order of spacing dimensions
    unit: str = "mm"
    is_known: bool = False

    @property
    def voxel_volume(self) -> Optional[float]:
        """Volume of a single voxel in cubic units."""
        if not self.is_known or self.spacing is None:
            return None
        return float(np.prod(self.spacing))

    @property
    def z_spacing(self) -> Optional[float]:
        """Z-axis (slice) spacing."""
        if not self.is_known or self.spacing is None:
            return None
        if self.spacing_order == "zyx":
            return self.spacing[0]
        return self.spacing[2]  # xyz order

    def to_dict(self) -> dict:
        return {
            "spacing": list(self.spacing) if self.spacing else None,
            "spacing_order": self.spacing_order,
            "unit": self.unit,
            "is_known": self.is_known,
            "voxel_volume": self.voxel_volume,
        }

    @classmethod
    def unknown(cls) -> "SpacingMetadata":
        """Create unknown spacing metadata."""
        return cls(spacing=None, is_known=False)

    @classmethod
    def from_tuple(
        cls,
        spacing: Tuple[float, float, float],
        order: str = "zyx",
        unit: str = "mm",
    ) -> "SpacingMetadata":
        """Create from spacing tuple."""
        return cls(spacing=spacing, spacing_order=order, unit=unit, is_known=True)


@dataclass
class SliceQualityFilter:
    """
    Configuration for filtering slices based on CAM quality metrics.

    A slice passes if ALL enabled criteria are met:
    - confidence >= min_confidence (if confidence is available)
    - peakiness >= min_peakiness
    - coverage <= max_coverage
    - entropy <= max_entropy (if max_entropy is set)
    """
    min_confidence: float = DEFAULT_MIN_CONFIDENCE
    min_peakiness: float = DEFAULT_MIN_PEAKINESS
    max_coverage: float = DEFAULT_MAX_COVERAGE
    max_entropy: Optional[float] = DEFAULT_MAX_ENTROPY
    enabled: bool = True

    def to_dict(self) -> dict:
        return {
            "min_confidence": self.min_confidence,
            "min_peakiness": self.min_peakiness,
            "max_coverage": self.max_coverage,
            "max_entropy": self.max_entropy,
            "enabled": self.enabled,
        }

    @classmethod
    def disabled(cls) -> "SliceQualityFilter":
        """Create a disabled filter (accepts all slices)."""
        return cls(enabled=False)


@dataclass
class SliceFilterResult:
    """Result of filtering a single slice."""
    slice_index: int
    passed: bool
    confidence: Optional[float] = None
    peakiness: float = 0.0
    coverage: float = 0.0
    entropy: float = 0.0
    rejection_reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "slice_index": self.slice_index,
            "passed": self.passed,
            "confidence": self.confidence,
            "peakiness": self.peakiness,
            "coverage": self.coverage,
            "entropy": self.entropy,
            "rejection_reasons": self.rejection_reasons,
        }


@dataclass
class SliceFilterSummary:
    """Summary of slice filtering for the entire volume."""
    total_slices: int
    kept_slices: int
    removed_slices: int
    kept_indices: List[int] = field(default_factory=list)
    removed_indices: List[int] = field(default_factory=list)
    filter_results: List[SliceFilterResult] = field(default_factory=list)
    filter_config: Optional[SliceQualityFilter] = None

    def to_dict(self) -> dict:
        return {
            "total_slices": self.total_slices,
            "kept_slices": self.kept_slices,
            "removed_slices": self.removed_slices,
            "kept_indices": self.kept_indices,
            "removed_indices": self.removed_indices,
            "filter_results": [r.to_dict() for r in self.filter_results],
            "filter_config": self.filter_config.to_dict() if self.filter_config else None,
        }


@dataclass
class CAMSliceResult:
    """Result of CAM computation for a single slice."""
    slice_index: int
    cam_2d: np.ndarray
    has_activation: bool
    max_activation: float
    mean_activation: float
    activation_area_px: int
    # Quality metrics for filtering
    confidence: Optional[float] = None  # Model confidence for this slice
    peakiness: float = 0.0  # max / mean ratio
    coverage: float = 0.0  # fraction of pixels above threshold
    entropy: float = 0.0  # spatial entropy

    def to_dict(self) -> dict:
        return {
            "slice_index": self.slice_index,
            "has_activation": bool(self.has_activation),  # Convert numpy bool
            "max_activation": float(self.max_activation),
            "mean_activation": float(self.mean_activation),
            "activation_area_px": int(self.activation_area_px),
            "confidence": self.confidence,
            "peakiness": float(self.peakiness),
            "coverage": float(self.coverage),
            "entropy": float(self.entropy),
        }


@dataclass
class ConnectedComponent3D:
    """A 3D connected component (potential tumor region)."""
    label: int
    volume_voxels: int
    volume_mm3: Optional[float]
    centroid_voxels: Tuple[float, float, float]
    centroid_mm: Optional[Tuple[float, float, float]]
    bbox: Tuple[int, int, int, int, int, int]  # (z_min, y_min, x_min, z_max, y_max, x_max)
    z_extent_slices: int
    z_extent_mm: Optional[float]
    mean_cam_value: float
    max_cam_value: float

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "volume_voxels": self.volume_voxels,
            "volume_mm3": self.volume_mm3,
            "centroid_voxels": list(self.centroid_voxels),
            "centroid_mm": list(self.centroid_mm) if self.centroid_mm else None,
            "bbox": list(self.bbox),
            "z_extent_slices": self.z_extent_slices,
            "z_extent_mm": self.z_extent_mm,
            "mean_cam_value": float(self.mean_cam_value),
            "max_cam_value": float(self.max_cam_value),
        }


@dataclass
class CAMVolumeResult:
    """Result of 3D CAM volume computation."""
    # Input info
    volume_shape: Tuple[int, int, int]
    num_slices_processed: int
    spacing: SpacingMetadata

    # CAM 3D
    cam_3d: Optional[np.ndarray] = None
    cam_3d_path: Optional[Path] = None

    # Tumor mask 3D
    tumor_mask_3d: Optional[np.ndarray] = None
    tumor_mask_3d_path: Optional[Path] = None

    # Per-slice results
    slice_results: List[CAMSliceResult] = field(default_factory=list)

    # Connected components
    components: List[ConnectedComponent3D] = field(default_factory=list)
    num_components: int = 0
    largest_component_label: Optional[int] = None

    # Aggregate metrics
    total_tumor_voxels: int = 0
    total_tumor_volume_mm3: Optional[float] = None
    tumor_z_extent_slices: int = 0
    tumor_z_extent_mm: Optional[float] = None

    # Processing info
    threshold_used: float = DEFAULT_CAM_THRESHOLD
    morphology_applied: bool = False
    spacing_warning: Optional[str] = None

    # Slice filtering info
    slice_filter_summary: Optional[SliceFilterSummary] = None

    def to_dict(self) -> dict:
        return {
            "volume_shape": list(self.volume_shape),
            "num_slices_processed": self.num_slices_processed,
            "spacing": self.spacing.to_dict(),
            "cam_3d_path": str(self.cam_3d_path) if self.cam_3d_path else None,
            "tumor_mask_3d_path": str(self.tumor_mask_3d_path) if self.tumor_mask_3d_path else None,
            "slice_results": [s.to_dict() for s in self.slice_results],
            "components": [c.to_dict() for c in self.components],
            "num_components": self.num_components,
            "largest_component_label": self.largest_component_label,
            "total_tumor_voxels": self.total_tumor_voxels,
            "total_tumor_volume_mm3": self.total_tumor_volume_mm3,
            "tumor_z_extent_slices": self.tumor_z_extent_slices,
            "tumor_z_extent_mm": self.tumor_z_extent_mm,
            "slice_filter_summary": self.slice_filter_summary.to_dict() if self.slice_filter_summary else None,
            "threshold_used": self.threshold_used,
            "morphology_applied": self.morphology_applied,
            "spacing_warning": self.spacing_warning,
        }


# =============================================================================
# DEFAULT CAM FUNCTION
# =============================================================================

def default_cam_2d(slice_2d: np.ndarray) -> np.ndarray:
    """
    Default 2D CAM computation (placeholder).

    In a real implementation, this would use GradCAM or similar
    with a trained model. This placeholder returns a normalized
    version of the input for testing purposes.

    Args:
        slice_2d: 2D MRI slice

    Returns:
        2D CAM array normalized to [0, 1]
    """
    # Placeholder: use intensity as proxy for CAM
    # In real use, replace with actual GradCAM computation
    if slice_2d.max() == slice_2d.min():
        return np.zeros_like(slice_2d, dtype=np.float32)

    normalized = (slice_2d - slice_2d.min()) / (slice_2d.max() - slice_2d.min() + 1e-10)
    return normalized.astype(np.float32)


# =============================================================================
# 3D ADAPTIVE THRESHOLDING
# =============================================================================

def threshold_cam_3d(
    cam_3d: np.ndarray,
    method: ThresholdMethod = 'fixed',
    threshold: float = 0.5,
    percentile: float = 90.0,
    target_coverage: float = 0.10,
    coverage_tolerance: float = 0.01,
) -> Tuple[np.ndarray, float]:
    """
    Threshold 3D CAM volume using adaptive methods.

    Args:
        cam_3d: 3D CAM volume (normalized to [0, 1])
        method: Threshold method - 'fixed', 'percentile', 'otsu', or 'target_coverage'
        threshold: Fixed threshold value (for method='fixed')
        percentile: Percentile value (for method='percentile', e.g., 90 = top 10%)
        target_coverage: Target coverage fraction (for method='target_coverage')
        coverage_tolerance: Tolerance for target_coverage search

    Returns:
        (binary_mask, threshold_used) tuple
    """
    if method == 'fixed':
        thresh = threshold
    elif method == 'percentile':
        thresh = float(np.percentile(cam_3d, percentile))
    elif method == 'otsu':
        # Apply Otsu on non-zero values
        nonzero = cam_3d[cam_3d > 0]
        if len(nonzero) > 0 and HAS_SKIMAGE:
            from skimage import filters
            thresh = float(filters.threshold_otsu(nonzero))
        else:
            thresh = 0.5
    elif method == 'target_coverage':
        thresh = _find_threshold_for_coverage_3d(
            cam_3d, target_coverage, coverage_tolerance
        )
    else:
        raise ValueError(f"Unknown threshold method: {method}")

    mask = (cam_3d > thresh).astype(np.uint8)
    return mask, float(thresh)


def _find_threshold_for_coverage_3d(
    cam_3d: np.ndarray,
    target_coverage: float,
    tolerance: float = 0.01,
    max_iterations: int = 50,
) -> float:
    """
    Find threshold that achieves target coverage for 3D volume using binary search.

    Args:
        cam_3d: 3D CAM volume
        target_coverage: Target coverage as fraction (e.g., 0.10 for 10%)
        tolerance: Acceptable deviation from target
        max_iterations: Maximum binary search iterations

    Returns:
        Threshold value that achieves approximately target_coverage
    """
    total_voxels = cam_3d.size

    # Binary search bounds
    low, high = 0.0, 1.0

    for _ in range(max_iterations):
        mid = (low + high) / 2.0
        mask = cam_3d > mid
        coverage = mask.sum() / total_voxels

        if abs(coverage - target_coverage) <= tolerance:
            return mid

        if coverage > target_coverage:
            # Too many voxels selected, increase threshold
            low = mid
        else:
            # Too few voxels selected, decrease threshold
            high = mid

    # Return best estimate
    return (low + high) / 2.0


# =============================================================================
# SLICE QUALITY FILTERING
# =============================================================================

def compute_slice_quality_metrics(
    cam_2d: np.ndarray,
    threshold: float = 0.3,
) -> Tuple[float, float, float]:
    """
    Compute quality metrics for a CAM slice.

    Args:
        cam_2d: 2D CAM heatmap (normalized to [0, 1])
        threshold: Threshold for coverage computation

    Returns:
        (peakiness, coverage, entropy) tuple
    """
    # Peakiness: max / mean ratio
    mean_val = cam_2d.mean()
    peakiness = float(cam_2d.max() / mean_val) if mean_val > 1e-8 else 0.0

    # Coverage: fraction of pixels above threshold
    coverage = float((cam_2d >= threshold).sum() / cam_2d.size)

    # Entropy: spatial entropy of normalized distribution
    flat = cam_2d.flatten()
    flat_pos = flat[flat > 1e-8]
    if len(flat_pos) > 0:
        probs = flat_pos / flat_pos.sum()
        entropy = float(-np.sum(probs * np.log2(probs + 1e-10)))
    else:
        entropy = 0.0

    return peakiness, coverage, entropy


def filter_slice(
    slice_result: CAMSliceResult,
    filter_config: SliceQualityFilter,
) -> SliceFilterResult:
    """
    Apply quality filter to a single slice.

    Args:
        slice_result: CAMSliceResult with quality metrics
        filter_config: Filter configuration

    Returns:
        SliceFilterResult indicating if slice passed and why not
    """
    if not filter_config.enabled:
        return SliceFilterResult(
            slice_index=slice_result.slice_index,
            passed=True,
            confidence=slice_result.confidence,
            peakiness=slice_result.peakiness,
            coverage=slice_result.coverage,
            entropy=slice_result.entropy,
        )

    reasons = []

    # Check confidence (if available)
    if slice_result.confidence is not None:
        if slice_result.confidence < filter_config.min_confidence:
            reasons.append(f"confidence={slice_result.confidence:.3f} < {filter_config.min_confidence}")

    # Check peakiness
    if slice_result.peakiness < filter_config.min_peakiness:
        reasons.append(f"peakiness={slice_result.peakiness:.2f} < {filter_config.min_peakiness}")

    # Check coverage
    if slice_result.coverage > filter_config.max_coverage:
        reasons.append(f"coverage={slice_result.coverage:.3f} > {filter_config.max_coverage}")

    # Check entropy (if configured)
    if filter_config.max_entropy is not None:
        if slice_result.entropy > filter_config.max_entropy:
            reasons.append(f"entropy={slice_result.entropy:.2f} > {filter_config.max_entropy}")

    return SliceFilterResult(
        slice_index=slice_result.slice_index,
        passed=len(reasons) == 0,
        confidence=slice_result.confidence,
        peakiness=slice_result.peakiness,
        coverage=slice_result.coverage,
        entropy=slice_result.entropy,
        rejection_reasons=reasons,
    )


def filter_slices(
    slice_results: List[CAMSliceResult],
    filter_config: SliceQualityFilter,
) -> SliceFilterSummary:
    """
    Apply quality filter to all slices and return summary.

    Args:
        slice_results: List of CAMSliceResult
        filter_config: Filter configuration

    Returns:
        SliceFilterSummary with kept/removed slices info
    """
    filter_results = []
    kept_indices = []
    removed_indices = []

    for sr in slice_results:
        fr = filter_slice(sr, filter_config)
        filter_results.append(fr)
        if fr.passed:
            kept_indices.append(sr.slice_index)
        else:
            removed_indices.append(sr.slice_index)

    return SliceFilterSummary(
        total_slices=len(slice_results),
        kept_slices=len(kept_indices),
        removed_slices=len(removed_indices),
        kept_indices=kept_indices,
        removed_indices=removed_indices,
        filter_results=filter_results,
        filter_config=filter_config,
    )


def apply_slice_filter_to_volume(
    cam_3d: np.ndarray,
    filter_summary: SliceFilterSummary,
    z_axis: int = 0,
) -> np.ndarray:
    """
    Zero out slices that didn't pass the filter.

    Args:
        cam_3d: 3D CAM volume
        filter_summary: Slice filter summary with removed indices
        z_axis: Which axis is the slice axis

    Returns:
        Filtered CAM volume (removed slices set to 0)
    """
    filtered = cam_3d.copy()
    for idx in filter_summary.removed_indices:
        if z_axis == 0:
            filtered[idx, :, :] = 0
        elif z_axis == 1:
            filtered[:, idx, :] = 0
        else:
            filtered[:, :, idx] = 0
    return filtered


# =============================================================================
# 3D MORPHOLOGY
# =============================================================================

def apply_3d_morphology(
    mask: np.ndarray,
    opening_radius: int = DEFAULT_MORPHOLOGY_RADIUS,
    closing_radius: int = DEFAULT_MORPHOLOGY_RADIUS,
    fill_holes: bool = True,
) -> np.ndarray:
    """
    Apply 3D morphological operations to clean up tumor mask.

    Args:
        mask: Binary 3D mask
        opening_radius: Radius for opening (remove small objects)
        closing_radius: Radius for closing (fill small gaps)
        fill_holes: Whether to fill holes in the mask

    Returns:
        Cleaned binary mask
    """
    if not HAS_SCIPY and not HAS_SKIMAGE:
        return mask

    result = mask.astype(bool)

    if HAS_SKIMAGE:
        # Use skimage morphology (preferred)
        if opening_radius > 0:
            selem = sk_morphology.ball(opening_radius)
            result = sk_morphology.opening(result, selem)

        if closing_radius > 0:
            selem = sk_morphology.ball(closing_radius)
            result = sk_morphology.closing(result, selem)

        if fill_holes:
            # Fill holes slice by slice (faster than 3D)
            for z in range(result.shape[0]):
                result[z] = ndimage.binary_fill_holes(result[z])

    elif HAS_SCIPY:
        # Fallback to scipy
        if opening_radius > 0:
            struct = ndimage.generate_binary_structure(3, 1)
            result = ndimage.binary_opening(result, struct, iterations=opening_radius)

        if closing_radius > 0:
            struct = ndimage.generate_binary_structure(3, 1)
            result = ndimage.binary_closing(result, struct, iterations=closing_radius)

        if fill_holes:
            result = ndimage.binary_fill_holes(result)

    return result.astype(np.uint8)


# =============================================================================
# MASK CLEANUP FOR MARCHING CUBES
# =============================================================================

@dataclass
class MaskCleanupStats:
    """Statistics from mask cleanup operations."""
    # Voxel counts at each stage
    voxels_input: int
    voxels_after_closing: int
    voxels_after_island_removal: int
    voxels_after_hole_fill: int
    voxels_output: int

    # Change tracking
    voxels_added_by_closing: int
    voxels_removed_islands: int
    voxels_added_by_hole_fill: int
    total_voxels_changed: int

    # Island removal details
    islands_removed: int
    islands_kept: int
    min_island_size_used: int

    # Configuration used
    closing_radius: int
    hole_fill_enabled: bool

    def to_dict(self) -> dict:
        return {
            "voxels_input": self.voxels_input,
            "voxels_after_closing": self.voxels_after_closing,
            "voxels_after_island_removal": self.voxels_after_island_removal,
            "voxels_after_hole_fill": self.voxels_after_hole_fill,
            "voxels_output": self.voxels_output,
            "voxels_added_by_closing": self.voxels_added_by_closing,
            "voxels_removed_islands": self.voxels_removed_islands,
            "voxels_added_by_hole_fill": self.voxels_added_by_hole_fill,
            "total_voxels_changed": self.total_voxels_changed,
            "islands_removed": self.islands_removed,
            "islands_kept": self.islands_kept,
            "min_island_size_used": self.min_island_size_used,
            "closing_radius": self.closing_radius,
            "hole_fill_enabled": self.hole_fill_enabled,
        }

    def summary(self) -> str:
        """Return human-readable summary."""
        lines = [
            "MASK CLEANUP STATISTICS:",
            f"  Input voxels:          {self.voxels_input:,}",
            f"  After closing:         {self.voxels_after_closing:,} ({self.voxels_added_by_closing:+,})",
            f"  After island removal:  {self.voxels_after_island_removal:,} ({-self.voxels_removed_islands:,})",
            f"  After hole fill:       {self.voxels_after_hole_fill:,} ({self.voxels_added_by_hole_fill:+,})",
            f"  Output voxels:         {self.voxels_output:,}",
            f"  Islands: {self.islands_removed} removed, {self.islands_kept} kept (min size: {self.min_island_size_used})",
        ]
        return "\n".join(lines)


def cleanup_mask_for_marching_cubes(
    mask: np.ndarray,
    closing_radius: int = 2,
    min_island_size: int = 100,
    keep_largest_only: bool = False,
    fill_holes: bool = True,
    fill_holes_2d: bool = True,
    fill_holes_3d: bool = False,
    print_output: bool = True,
) -> Tuple[np.ndarray, MaskCleanupStats]:
    """
    Clean up 3D binary mask before marching cubes mesh generation.

    Applies the following operations in order:
    1. Morphological closing (fills small gaps, smooths surface)
    2. Remove small islands (connected components below threshold)
    3. Optional hole filling (2D per-slice and/or 3D)

    Args:
        mask: Binary 3D mask (numpy array)
        closing_radius: Radius for morphological closing (0 to disable)
        min_island_size: Minimum voxels for an island to be kept
        keep_largest_only: If True, only keep the single largest component
        fill_holes: Whether to fill holes (enables 2D or 3D based on flags)
        fill_holes_2d: Fill holes slice-by-slice (faster, default)
        fill_holes_3d: Fill holes in 3D (slower, more complete)
        print_output: Whether to print progress

    Returns:
        Tuple of (cleaned_mask, MaskCleanupStats)
    """
    if mask.ndim != 3:
        raise ValueError(f"Mask must be 3D, got shape {mask.shape}")

    # Convert to binary
    result = (mask > 0).astype(np.uint8)
    voxels_input = int(np.sum(result))

    if print_output:
        print("\n" + "=" * 60)
        print("MASK CLEANUP FOR MARCHING CUBES")
        print("=" * 60)
        print(f"  Input shape: {mask.shape}")
        print(f"  Input voxels: {voxels_input:,}")

    # -------------------------------------------------------------------------
    # Step 1: Morphological Closing
    # -------------------------------------------------------------------------
    if closing_radius > 0 and (HAS_SKIMAGE or HAS_SCIPY):
        if print_output:
            print(f"\n1. CLOSING (radius={closing_radius})...")

        if HAS_SKIMAGE:
            selem = sk_morphology.ball(closing_radius)
            result = sk_morphology.closing(result.astype(bool), selem).astype(np.uint8)
        elif HAS_SCIPY:
            struct = ndimage.generate_binary_structure(3, 1)
            result = ndimage.binary_closing(
                result, struct, iterations=closing_radius
            ).astype(np.uint8)

    voxels_after_closing = int(np.sum(result))
    voxels_added_by_closing = voxels_after_closing - voxels_input

    if print_output:
        print(f"   Voxels after closing: {voxels_after_closing:,} ({voxels_added_by_closing:+,})")

    # -------------------------------------------------------------------------
    # Step 2: Remove Small Islands
    # -------------------------------------------------------------------------
    if print_output:
        print(f"\n2. ISLAND REMOVAL (min_size={min_island_size}, keep_largest={keep_largest_only})...")

    islands_removed = 0
    islands_kept = 0

    if HAS_SKIMAGE:
        labeled = label(result)
        regions = regionprops(labeled)

        if keep_largest_only and regions:
            # Keep only the largest
            largest = max(regions, key=lambda r: r.area)
            result = (labeled == largest.label).astype(np.uint8)
            islands_kept = 1
            islands_removed = len(regions) - 1
        else:
            # Remove small islands
            keep_labels = set()
            for region in regions:
                if region.area >= min_island_size:
                    keep_labels.add(region.label)
                    islands_kept += 1
                else:
                    islands_removed += 1

            if keep_labels:
                result = np.isin(labeled, list(keep_labels)).astype(np.uint8)
            else:
                result = np.zeros_like(result)

    elif HAS_SCIPY:
        labeled, num_labels = ndimage.label(result)

        if num_labels > 0:
            component_sizes = ndimage.sum(result, labeled, range(1, num_labels + 1))

            if keep_largest_only:
                largest_label = np.argmax(component_sizes) + 1
                result = (labeled == largest_label).astype(np.uint8)
                islands_kept = 1
                islands_removed = num_labels - 1
            else:
                keep_labels = []
                for i, size in enumerate(component_sizes, 1):
                    if size >= min_island_size:
                        keep_labels.append(i)
                        islands_kept += 1
                    else:
                        islands_removed += 1

                if keep_labels:
                    result = np.isin(labeled, keep_labels).astype(np.uint8)
                else:
                    result = np.zeros_like(result)

    voxels_after_island_removal = int(np.sum(result))
    voxels_removed_islands = voxels_after_closing - voxels_after_island_removal

    if print_output:
        print(f"   Islands removed: {islands_removed}")
        print(f"   Islands kept: {islands_kept}")
        print(f"   Voxels after removal: {voxels_after_island_removal:,} (-{voxels_removed_islands:,})")

    # -------------------------------------------------------------------------
    # Step 3: Fill Holes
    # -------------------------------------------------------------------------
    voxels_before_hole_fill = voxels_after_island_removal

    if fill_holes and (fill_holes_2d or fill_holes_3d):
        if print_output:
            mode = []
            if fill_holes_2d:
                mode.append("2D")
            if fill_holes_3d:
                mode.append("3D")
            print(f"\n3. HOLE FILLING ({'+'.join(mode)})...")

        if fill_holes_2d and HAS_SCIPY:
            # Per-slice hole filling (faster)
            for z in range(result.shape[0]):
                result[z] = ndimage.binary_fill_holes(result[z]).astype(np.uint8)

        if fill_holes_3d and HAS_SCIPY:
            # Full 3D hole filling
            result = ndimage.binary_fill_holes(result).astype(np.uint8)

    voxels_after_hole_fill = int(np.sum(result))
    voxels_added_by_hole_fill = voxels_after_hole_fill - voxels_before_hole_fill

    if print_output and fill_holes:
        print(f"   Voxels after hole fill: {voxels_after_hole_fill:,} ({voxels_added_by_hole_fill:+,})")

    # -------------------------------------------------------------------------
    # Create Statistics
    # -------------------------------------------------------------------------
    voxels_output = int(np.sum(result))
    total_changed = abs(voxels_output - voxels_input)

    stats = MaskCleanupStats(
        voxels_input=voxels_input,
        voxels_after_closing=voxels_after_closing,
        voxels_after_island_removal=voxels_after_island_removal,
        voxels_after_hole_fill=voxels_after_hole_fill,
        voxels_output=voxels_output,
        voxels_added_by_closing=voxels_added_by_closing,
        voxels_removed_islands=voxels_removed_islands,
        voxels_added_by_hole_fill=voxels_added_by_hole_fill,
        total_voxels_changed=total_changed,
        islands_removed=islands_removed,
        islands_kept=islands_kept,
        min_island_size_used=min_island_size,
        closing_radius=closing_radius,
        hole_fill_enabled=fill_holes,
    )

    if print_output:
        print(f"\n  SUMMARY: {voxels_input:,} → {voxels_output:,} voxels")
        change_pct = ((voxels_output - voxels_input) / voxels_input * 100) if voxels_input > 0 else 0
        print(f"  Change: {change_pct:+.1f}%")
        print("=" * 60 + "\n")

    return result, stats


def prepare_mask_for_mesh(
    mask: np.ndarray,
    spacing: Optional[Tuple[float, float, float]] = None,
    cleanup_config: Optional[dict] = None,
    print_output: bool = True,
) -> Tuple[np.ndarray, MaskCleanupStats, dict]:
    """
    Prepare a tumor mask for marching cubes mesh generation.

    Convenience function that applies cleanup and computes mesh-ready metadata.

    Args:
        mask: Binary 3D mask
        spacing: Voxel spacing (z, y, x) in mm
        cleanup_config: Override cleanup parameters (see cleanup_mask_for_marching_cubes)
        print_output: Whether to print progress

    Returns:
        Tuple of (cleaned_mask, cleanup_stats, mesh_metadata)
    """
    # Default cleanup config
    config = {
        "closing_radius": 2,
        "min_island_size": 100,
        "keep_largest_only": False,
        "fill_holes": True,
        "fill_holes_2d": True,
        "fill_holes_3d": False,
    }
    if cleanup_config:
        config.update(cleanup_config)

    # Run cleanup
    cleaned_mask, stats = cleanup_mask_for_marching_cubes(
        mask,
        print_output=print_output,
        **config,
    )

    # Compute mesh metadata
    mesh_metadata = {
        "shape": list(cleaned_mask.shape),
        "voxels": stats.voxels_output,
        "cleanup_stats": stats.to_dict(),
    }

    # Add spacing-dependent metrics
    if spacing is not None:
        voxel_volume = float(np.prod(spacing))
        mesh_metadata["spacing_mm"] = list(spacing)
        mesh_metadata["voxel_volume_mm3"] = voxel_volume
        mesh_metadata["volume_mm3"] = stats.voxels_output * voxel_volume

        # Estimate surface area bounds
        # Actual surface area computed by marching cubes
        mesh_metadata["volume_mm3_display"] = f"{mesh_metadata['volume_mm3']:.2f} mm³"
    else:
        mesh_metadata["spacing_mm"] = None
        mesh_metadata["voxel_volume_mm3"] = None
        mesh_metadata["volume_mm3"] = None
        mesh_metadata["volume_mm3_display"] = "[Spacing unknown]"

    return cleaned_mask, stats, mesh_metadata


# =============================================================================
# MESH CLEANUP (DECIMATE + SMOOTH)
# =============================================================================

@dataclass
class MeshCleanupResult:
    """Result of mesh cleanup operations."""
    # Vertex/face counts
    vertices_input: int
    faces_input: int
    vertices_after_decimate: int
    faces_after_decimate: int
    vertices_output: int
    faces_output: int

    # Decimation stats
    decimate_ratio_requested: float
    decimate_ratio_achieved: float
    faces_removed: int

    # Smoothing stats
    smooth_iterations: int
    smooth_relaxation: float

    # Flags
    decimation_applied: bool
    smoothing_applied: bool

    def to_dict(self) -> dict:
        return {
            "vertices_input": self.vertices_input,
            "faces_input": self.faces_input,
            "vertices_after_decimate": self.vertices_after_decimate,
            "faces_after_decimate": self.faces_after_decimate,
            "vertices_output": self.vertices_output,
            "faces_output": self.faces_output,
            "decimate_ratio_requested": self.decimate_ratio_requested,
            "decimate_ratio_achieved": self.decimate_ratio_achieved,
            "faces_removed": self.faces_removed,
            "smooth_iterations": self.smooth_iterations,
            "smooth_relaxation": self.smooth_relaxation,
            "decimation_applied": self.decimation_applied,
            "smoothing_applied": self.smoothing_applied,
        }

    def summary(self) -> str:
        """Return human-readable summary."""
        lines = [
            "MESH CLEANUP STATISTICS:",
            f"  Input: {self.vertices_input:,} vertices, {self.faces_input:,} faces",
            f"  After decimation: {self.vertices_after_decimate:,} vertices, {self.faces_after_decimate:,} faces",
            f"  Output: {self.vertices_output:,} vertices, {self.faces_output:,} faces",
            f"  Decimation: {self.decimate_ratio_achieved:.1%} kept (requested {self.decimate_ratio_requested:.1%})",
            f"  Smoothing: {self.smooth_iterations} iterations, relaxation={self.smooth_relaxation}",
        ]
        return "\n".join(lines)


def decimate_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    target_ratio: float = DEFAULT_DECIMATE_RATIO,
    print_output: bool = True,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """
    Decimate mesh to reduce triangle count.

    Args:
        vertices: Nx3 array of vertex positions
        faces: Mx3 array of triangle indices
        target_ratio: Target ratio of faces to keep (0.5 = keep 50%)
        print_output: Whether to print progress

    Returns:
        Tuple of (decimated_vertices, decimated_faces, stats_dict)
    """
    faces_input = len(faces)
    vertices_input = len(vertices)

    if print_output:
        print(f"\n  DECIMATION (target_ratio={target_ratio:.1%})...")
        print(f"    Input: {vertices_input:,} vertices, {faces_input:,} faces")

    # Try to use trimesh for decimation
    try:
        import trimesh
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces)

        target_faces = int(faces_input * target_ratio)
        if target_faces < 4:
            target_faces = 4

        # Use quadric decimation if available
        decimated = mesh.simplify_quadric_decimation(target_faces)

        vertices_out = np.array(decimated.vertices)
        faces_out = np.array(decimated.faces)

    except ImportError:
        # Fallback: simple vertex clustering decimation
        if print_output:
            print("    Warning: trimesh not available, using simple decimation")

        # Simple approach: randomly subsample faces
        target_faces = int(faces_input * target_ratio)
        if target_faces < len(faces):
            indices = np.random.choice(len(faces), target_faces, replace=False)
            faces_out = faces[indices]

            # Keep only vertices used by remaining faces
            used_vertices = np.unique(faces_out.flatten())
            vertex_map = {old: new for new, old in enumerate(used_vertices)}
            vertices_out = vertices[used_vertices]

            # Remap face indices
            faces_out = np.array([
                [vertex_map[f[0]], vertex_map[f[1]], vertex_map[f[2]]]
                for f in faces_out
            ])
        else:
            vertices_out = vertices.copy()
            faces_out = faces.copy()

    faces_output = len(faces_out)
    vertices_output = len(vertices_out)
    ratio_achieved = faces_output / faces_input if faces_input > 0 else 1.0

    if print_output:
        print(f"    Output: {vertices_output:,} vertices, {faces_output:,} faces")
        print(f"    Achieved ratio: {ratio_achieved:.1%}")

    stats = {
        "vertices_input": vertices_input,
        "faces_input": faces_input,
        "vertices_output": vertices_output,
        "faces_output": faces_output,
        "target_ratio": target_ratio,
        "achieved_ratio": ratio_achieved,
        "faces_removed": faces_input - faces_output,
    }

    return vertices_out, faces_out, stats


def smooth_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    iterations: int = DEFAULT_SMOOTH_ITERATIONS,
    relaxation: float = DEFAULT_SMOOTH_RELAXATION,
    print_output: bool = True,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """
    Smooth mesh using Laplacian smoothing.

    Args:
        vertices: Nx3 array of vertex positions
        faces: Mx3 array of triangle indices
        iterations: Number of smoothing iterations
        relaxation: Relaxation factor (0-1, higher = more smoothing)
        print_output: Whether to print progress

    Returns:
        Tuple of (smoothed_vertices, faces, stats_dict)
    """
    if print_output:
        print(f"\n  SMOOTHING (iterations={iterations}, relaxation={relaxation})...")

    vertices_out = vertices.copy().astype(np.float64)
    n_vertices = len(vertices)

    # Build adjacency list
    adjacency = [set() for _ in range(n_vertices)]
    for face in faces:
        for i in range(3):
            v1, v2 = face[i], face[(i + 1) % 3]
            adjacency[v1].add(v2)
            adjacency[v2].add(v1)

    # Laplacian smoothing iterations
    for iteration in range(iterations):
        new_vertices = vertices_out.copy()

        for i in range(n_vertices):
            neighbors = list(adjacency[i])
            if len(neighbors) > 0:
                # Compute centroid of neighbors
                centroid = np.mean(vertices_out[neighbors], axis=0)
                # Move vertex towards centroid
                new_vertices[i] = vertices_out[i] + relaxation * (centroid - vertices_out[i])

        vertices_out = new_vertices

    if print_output:
        # Compute smoothing effect (average vertex displacement)
        displacement = np.linalg.norm(vertices_out - vertices, axis=1)
        avg_displacement = np.mean(displacement)
        print(f"    Average vertex displacement: {avg_displacement:.4f}")

    stats = {
        "iterations": iterations,
        "relaxation": relaxation,
        "vertices_processed": n_vertices,
    }

    return vertices_out.astype(np.float32), faces, stats


def cleanup_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    decimate: bool = True,
    decimate_ratio: float = DEFAULT_DECIMATE_RATIO,
    smooth: bool = True,
    smooth_iterations: int = DEFAULT_SMOOTH_ITERATIONS,
    smooth_relaxation: float = DEFAULT_SMOOTH_RELAXATION,
    print_output: bool = True,
) -> Tuple[np.ndarray, np.ndarray, MeshCleanupResult]:
    """
    Clean up mesh with decimation and smoothing.

    Args:
        vertices: Nx3 array of vertex positions
        faces: Mx3 array of triangle indices
        decimate: Whether to apply decimation
        decimate_ratio: Target ratio of faces to keep
        smooth: Whether to apply smoothing
        smooth_iterations: Number of smoothing iterations
        smooth_relaxation: Smoothing relaxation factor
        print_output: Whether to print progress

    Returns:
        Tuple of (cleaned_vertices, cleaned_faces, MeshCleanupResult)
    """
    if print_output:
        print("\n" + "=" * 60)
        print("MESH CLEANUP")
        print("=" * 60)

    vertices_input = len(vertices)
    faces_input = len(faces)
    current_vertices = vertices.copy()
    current_faces = faces.copy()

    # Decimation stats
    decimate_stats = {
        "vertices_output": vertices_input,
        "faces_output": faces_input,
        "achieved_ratio": 1.0,
        "faces_removed": 0,
    }

    # Smoothing stats
    smooth_stats = {"iterations": 0, "relaxation": 0.0}

    # Step 1: Decimation
    if decimate and decimate_ratio < 1.0:
        current_vertices, current_faces, decimate_stats = decimate_mesh(
            current_vertices, current_faces,
            target_ratio=decimate_ratio,
            print_output=print_output,
        )

    vertices_after_decimate = len(current_vertices)
    faces_after_decimate = len(current_faces)

    # Step 2: Smoothing
    if smooth and smooth_iterations > 0:
        current_vertices, current_faces, smooth_stats = smooth_mesh(
            current_vertices, current_faces,
            iterations=smooth_iterations,
            relaxation=smooth_relaxation,
            print_output=print_output,
        )

    # Create result
    result = MeshCleanupResult(
        vertices_input=vertices_input,
        faces_input=faces_input,
        vertices_after_decimate=vertices_after_decimate,
        faces_after_decimate=faces_after_decimate,
        vertices_output=len(current_vertices),
        faces_output=len(current_faces),
        decimate_ratio_requested=decimate_ratio,
        decimate_ratio_achieved=decimate_stats.get("achieved_ratio", 1.0),
        faces_removed=decimate_stats.get("faces_removed", 0),
        smooth_iterations=smooth_stats.get("iterations", 0),
        smooth_relaxation=smooth_stats.get("relaxation", 0.0),
        decimation_applied=decimate and decimate_ratio < 1.0,
        smoothing_applied=smooth and smooth_iterations > 0,
    )

    if print_output:
        reduction = (1 - len(current_faces) / faces_input) * 100 if faces_input > 0 else 0
        print(f"\n  SUMMARY: {faces_input:,} → {len(current_faces):,} faces ({reduction:.1f}% reduction)")
        print("=" * 60 + "\n")

    return current_vertices, current_faces, result


# =============================================================================
# SANITY CHECKS (TUMOR/BRAIN RATIO)
# =============================================================================

@dataclass
class SanityCheckResult:
    """Result of tumor/brain sanity checks."""
    # Voxel counts
    tumor_voxels: int
    brain_voxels: int
    total_voxels: int

    # Ratios (None if denominator is 0 or tumor is empty)
    tumor_brain_ratio: Optional[float]
    tumor_total_ratio: Optional[float]

    # Connected component info (only computed when tumor_voxels > 0)
    component_count: int = 0
    largest_component_area: int = 0

    # Thresholds
    warning_threshold: float = TUMOR_BRAIN_RATIO_WARNING
    cap_threshold: float = TUMOR_BRAIN_RATIO_CAP
    critical_threshold: float = TUMOR_BRAIN_RATIO_CRITICAL

    # Status
    is_warning: bool = False
    is_capped: bool = False
    is_critical: bool = False
    status: str = "ok"  # "ok", "warning", "capped", "critical", "empty", "no_brain"

    # Visualization adjustments
    visualization_opacity: float = 0.6
    visualization_capped: bool = False
    cap_message: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "tumor_voxels": self.tumor_voxels,
            "brain_voxels": self.brain_voxels,
            "total_voxels": self.total_voxels,
            "tumor_brain_ratio": self.tumor_brain_ratio,
            "tumor_total_ratio": self.tumor_total_ratio,
            "component_count": self.component_count,
            "largest_component_area": self.largest_component_area,
            "warning_threshold": self.warning_threshold,
            "cap_threshold": self.cap_threshold,
            "critical_threshold": self.critical_threshold,
            "is_warning": self.is_warning,
            "is_capped": self.is_capped,
            "is_critical": self.is_critical,
            "status": self.status,
            "visualization_opacity": self.visualization_opacity,
            "visualization_capped": self.visualization_capped,
            "cap_message": self.cap_message,
        }


def check_tumor_brain_ratio(
    tumor_mask: np.ndarray,
    brain_mask: Optional[np.ndarray] = None,
    warning_threshold: float = TUMOR_BRAIN_RATIO_WARNING,
    cap_threshold: float = TUMOR_BRAIN_RATIO_CAP,
    critical_threshold: float = TUMOR_BRAIN_RATIO_CRITICAL,
    default_opacity: float = 0.6,
    capped_opacity: float = 0.3,
    print_output: bool = True,
) -> SanityCheckResult:
    """
    Check if tumor/brain ratio is within reasonable bounds.

    If ratio is too high, this likely indicates a segmentation error
    or overly aggressive CAM thresholding.

    Invariants:
        - If tumor_voxels == 0: component_count=0, largest_component_area=0, tumor_ratio=None
        - If brain_voxels == 0: tumor_brain_ratio=None (not 0.0)
        - Connected components only computed when tumor_voxels > 0

    Args:
        tumor_mask: Binary 3D tumor mask
        brain_mask: Binary 3D brain mask (if None, uses total volume)
        warning_threshold: Ratio above which to issue warning
        cap_threshold: Ratio above which to cap visualization
        critical_threshold: Ratio above which to flag as likely error
        default_opacity: Default visualization opacity
        capped_opacity: Reduced opacity when capped
        print_output: Whether to print results

    Returns:
        SanityCheckResult with status and visualization adjustments
    """
    tumor_voxels = int(np.sum(tumor_mask > 0))
    total_voxels = int(np.prod(tumor_mask.shape))

    if brain_mask is not None:
        brain_voxels = int(np.sum(brain_mask > 0))
    else:
        # Estimate brain as non-zero region (rough approximation)
        # In practice, should use actual brain mask
        brain_voxels = total_voxels

    # Initialize component info
    component_count = 0
    largest_component_area = 0

    # INVARIANT: If tumor is empty, return early with None ratios
    if tumor_voxels == 0:
        return SanityCheckResult(
            tumor_voxels=0,
            brain_voxels=brain_voxels,
            total_voxels=total_voxels,
            tumor_brain_ratio=None,
            tumor_total_ratio=None,
            component_count=0,
            largest_component_area=0,
            warning_threshold=warning_threshold,
            cap_threshold=cap_threshold,
            critical_threshold=critical_threshold,
            is_warning=False,
            is_capped=False,
            is_critical=False,
            status="empty",
            visualization_opacity=default_opacity,
            visualization_capped=False,
            cap_message="No tumor detected (mask is empty).",
        )

    # INVARIANT: If brain_voxels == 0, tumor_brain_ratio is None
    if brain_voxels == 0:
        # tumor_total_ratio is still computable if total_voxels > 0
        tumor_total_ratio = tumor_voxels / total_voxels if total_voxels > 0 else None
        return SanityCheckResult(
            tumor_voxels=tumor_voxels,
            brain_voxels=0,
            total_voxels=total_voxels,
            tumor_brain_ratio=None,  # Cannot compute - denominator is 0
            tumor_total_ratio=tumor_total_ratio,
            component_count=0,
            largest_component_area=0,
            warning_threshold=warning_threshold,
            cap_threshold=cap_threshold,
            critical_threshold=critical_threshold,
            is_warning=False,
            is_capped=False,
            is_critical=False,
            status="no_brain",
            visualization_opacity=default_opacity,
            visualization_capped=False,
            cap_message="Cannot compute tumor/brain ratio: brain mask is empty.",
        )

    # INVARIANT: Only compute connected components when tumor_voxels > 0
    # (We already returned early if tumor_voxels == 0)
    if HAS_METRICS_MODULE:
        # Use centralized compute_3d_metrics for consistent computation
        metrics_3d = compute_3d_metrics(
            mask=tumor_mask,
            brain_mask=brain_mask if brain_mask is not None else None,
            compute_components=True,
            compute_surface=False,
        )
        component_count = metrics_3d.component_count
        largest_component_area = metrics_3d.largest_component_voxels
    elif HAS_SCIPY:
        # Fallback to scipy
        labeled, num_labels = ndimage.label(tumor_mask > 0)
        component_count = num_labels
        if num_labels > 0:
            component_sizes = ndimage.sum(tumor_mask > 0, labeled, range(1, num_labels + 1))
            largest_component_area = int(np.max(component_sizes))

    # Compute ratios (denominators guaranteed > 0 at this point)
    tumor_brain_ratio = tumor_voxels / brain_voxels
    tumor_total_ratio = tumor_voxels / total_voxels if total_voxels > 0 else None

    # Determine status based on tumor_brain_ratio
    is_critical = tumor_brain_ratio >= critical_threshold
    is_capped = tumor_brain_ratio >= cap_threshold
    is_warning = tumor_brain_ratio >= warning_threshold

    if is_critical:
        status = "critical"
    elif is_capped:
        status = "capped"
    elif is_warning:
        status = "warning"
    else:
        status = "ok"

    # Visualization adjustments
    visualization_opacity = capped_opacity if is_capped else default_opacity
    visualization_capped = is_capped

    # Generate cap message
    cap_message = None
    if is_critical:
        cap_message = (
            f"CRITICAL: Tumor/brain ratio ({tumor_brain_ratio:.1%}) exceeds {critical_threshold:.0%}. "
            f"This likely indicates a segmentation error. Review CAM threshold and brain mask."
        )
    elif is_capped:
        cap_message = (
            f"WARNING: Tumor/brain ratio ({tumor_brain_ratio:.1%}) exceeds {cap_threshold:.0%}. "
            f"Visualization opacity reduced to {capped_opacity:.0%} to indicate uncertainty."
        )
    elif is_warning:
        cap_message = (
            f"Note: Tumor/brain ratio ({tumor_brain_ratio:.1%}) is elevated (>{warning_threshold:.0%}). "
            f"Consider reviewing segmentation."
        )

    result = SanityCheckResult(
        tumor_voxels=tumor_voxels,
        brain_voxels=brain_voxels,
        total_voxels=total_voxels,
        tumor_brain_ratio=tumor_brain_ratio,
        tumor_total_ratio=tumor_total_ratio,
        component_count=component_count,
        largest_component_area=largest_component_area,
        warning_threshold=warning_threshold,
        cap_threshold=cap_threshold,
        critical_threshold=critical_threshold,
        is_warning=is_warning,
        is_capped=is_capped,
        is_critical=is_critical,
        status=status,
        visualization_opacity=visualization_opacity,
        visualization_capped=visualization_capped,
        cap_message=cap_message,
    )

    if print_output:
        print("\n" + "=" * 60)
        print("TUMOR/BRAIN SANITY CHECK")
        print("=" * 60)
        print(f"  Tumor voxels: {tumor_voxels:,}")
        print(f"  Brain voxels: {brain_voxels:,}")
        print(f"  Tumor/brain ratio: {tumor_brain_ratio:.2%}" if tumor_brain_ratio is not None else "  Tumor/brain ratio: N/A")
        print(f"  Tumor/total ratio: {tumor_total_ratio:.2%}" if tumor_total_ratio is not None else "  Tumor/total ratio: N/A")
        print(f"  Components: {component_count}, largest: {largest_component_area:,} voxels")
        print()
        print(f"  Thresholds: warning={warning_threshold:.0%}, cap={cap_threshold:.0%}, critical={critical_threshold:.0%}")
        print(f"  Status: {status.upper()}")

        if cap_message:
            print()
            print(f"  ⚠️  {cap_message}")

        print("=" * 60 + "\n")

    return result


def apply_sanity_check_to_visualization(
    sanity_result: SanityCheckResult,
    tumor_mask: np.ndarray,
    max_tumor_voxels: Optional[int] = None,
) -> Tuple[np.ndarray, dict]:
    """
    Apply sanity check results to visualization.

    If ratio is too high, caps the tumor visualization to show only
    the highest-confidence regions.

    Args:
        sanity_result: Result from check_tumor_brain_ratio
        tumor_mask: Original tumor mask
        max_tumor_voxels: Maximum voxels to show (if None, computed from cap)

    Returns:
        Tuple of (capped_mask, visualization_metadata)
    """
    if not sanity_result.visualization_capped:
        # No capping needed
        return tumor_mask.copy(), {
            "capped": False,
            "original_voxels": sanity_result.tumor_voxels,
            "displayed_voxels": sanity_result.tumor_voxels,
            "opacity": sanity_result.visualization_opacity,
        }

    # Cap the visualization
    original_voxels = sanity_result.tumor_voxels
    brain_voxels = sanity_result.brain_voxels

    # Compute max allowed voxels (at cap threshold)
    if max_tumor_voxels is None:
        max_tumor_voxels = int(brain_voxels * sanity_result.cap_threshold)

    if original_voxels <= max_tumor_voxels:
        # No capping needed
        return tumor_mask.copy(), {
            "capped": False,
            "original_voxels": original_voxels,
            "displayed_voxels": original_voxels,
            "opacity": sanity_result.visualization_opacity,
        }

    # Need to cap - keep only highest intensity voxels
    # If tumor_mask is binary, use connected component size
    # If tumor_mask has intensities, use intensity threshold

    capped_mask = tumor_mask.copy()

    if tumor_mask.max() > 1:
        # Has intensity values - threshold to keep top voxels
        values = tumor_mask[tumor_mask > 0].flatten()
        if len(values) > max_tumor_voxels:
            threshold = np.percentile(values, 100 * (1 - max_tumor_voxels / len(values)))
            capped_mask[tumor_mask < threshold] = 0
    else:
        # Binary mask - keep largest connected component(s)
        if HAS_SKIMAGE:
            labeled = label(capped_mask)
            regions = regionprops(labeled)
            regions.sort(key=lambda r: r.area, reverse=True)

            # Keep largest regions up to max_tumor_voxels
            kept_voxels = 0
            keep_labels = []
            for region in regions:
                if kept_voxels + region.area <= max_tumor_voxels:
                    keep_labels.append(region.label)
                    kept_voxels += region.area
                else:
                    break

            if keep_labels:
                capped_mask = np.isin(labeled, keep_labels).astype(tumor_mask.dtype)
            else:
                capped_mask = np.zeros_like(tumor_mask)

    displayed_voxels = int(np.sum(capped_mask > 0))

    return capped_mask, {
        "capped": True,
        "original_voxels": original_voxels,
        "displayed_voxels": displayed_voxels,
        "voxels_hidden": original_voxels - displayed_voxels,
        "cap_ratio": displayed_voxels / original_voxels if original_voxels > 0 else 0,
        "opacity": sanity_result.visualization_opacity,
        "message": sanity_result.cap_message,
    }


# =============================================================================
# RELIABILITY BADGE
# =============================================================================

# Badge colors
BADGE_GREEN = "green"
BADGE_YELLOW = "yellow"
BADGE_RED = "red"

# Thresholds for badge computation
CAM_QUALITY_MIN_ACTIVATION = 0.3  # Minimum max CAM value for good quality
CAM_QUALITY_MIN_COVERAGE = 0.01  # Minimum fraction of volume with activation
FRAGMENTATION_WARNING_THRESHOLD = 5  # Number of components before warning
FRAGMENTATION_CRITICAL_THRESHOLD = 10  # Number of components before critical


@dataclass
class ReliabilityFactor:
    """A single factor contributing to reliability assessment."""
    name: str
    status: str  # "pass", "warning", "fail"
    badge_color: str  # "green", "yellow", "red"
    message: str
    details: Optional[str] = None
    weight: float = 1.0  # Importance weight

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "status": self.status,
            "badge_color": self.badge_color,
            "message": self.message,
            "details": self.details,
            "weight": self.weight,
        }


@dataclass
class ReliabilityBadge:
    """Overall reliability badge with contributing factors."""
    # Overall badge
    color: str  # "green", "yellow", "red"
    label: str  # "High Confidence", "Review Recommended", "Low Confidence"
    score: float  # 0.0 to 1.0

    # Contributing factors
    factors: List[ReliabilityFactor]

    # Summary
    pass_count: int
    warning_count: int
    fail_count: int

    # Bullet points for display
    bullet_reasons: List[str]

    def to_dict(self) -> dict:
        return {
            "color": self.color,
            "label": self.label,
            "score": self.score,
            "factors": [f.to_dict() for f in self.factors],
            "pass_count": self.pass_count,
            "warning_count": self.warning_count,
            "fail_count": self.fail_count,
            "bullet_reasons": self.bullet_reasons,
        }

    def format_for_display(self) -> str:
        """Format badge for text display near 3D visualization."""
        icon = {"green": "🟢", "yellow": "🟡", "red": "🔴"}.get(self.color, "⚪")
        lines = [
            f"{icon} {self.label} (score: {self.score:.0%})",
            "",
        ]
        for reason in self.bullet_reasons:
            lines.append(f"  • {reason}")
        return "\n".join(lines)


def check_spacing_factor(
    spacing: Optional[SpacingMetadata],
) -> ReliabilityFactor:
    """
    Check if spacing metadata is known.

    Args:
        spacing: SpacingMetadata object

    Returns:
        ReliabilityFactor for spacing check
    """
    if spacing is None or not spacing.is_known:
        return ReliabilityFactor(
            name="spacing",
            status="fail",
            badge_color=BADGE_RED,
            message="Voxel spacing unknown",
            details="Volume measurements in mm³ unavailable",
            weight=1.0,
        )

    return ReliabilityFactor(
        name="spacing",
        status="pass",
        badge_color=BADGE_GREEN,
        message="Voxel spacing known",
        details=f"Spacing: {spacing.spacing}",
        weight=1.0,
    )


def check_cam_quality_factor(
    cam_3d: Optional[np.ndarray],
    threshold: float = CAM_QUALITY_MIN_ACTIVATION,
    min_coverage: float = CAM_QUALITY_MIN_COVERAGE,
) -> ReliabilityFactor:
    """
    Check CAM activation quality.

    Args:
        cam_3d: 3D CAM array
        threshold: Minimum max value for good quality
        min_coverage: Minimum fraction of volume with activation

    Returns:
        ReliabilityFactor for CAM quality
    """
    if cam_3d is None:
        return ReliabilityFactor(
            name="cam_quality",
            status="fail",
            badge_color=BADGE_RED,
            message="No CAM data available",
            weight=1.5,
        )

    max_val = float(cam_3d.max())
    mean_val = float(cam_3d.mean())
    coverage = float(np.sum(cam_3d > 0.1)) / cam_3d.size

    if max_val < threshold * 0.5:
        return ReliabilityFactor(
            name="cam_quality",
            status="fail",
            badge_color=BADGE_RED,
            message="Very weak CAM activation",
            details=f"Max activation: {max_val:.2f} (expected >{threshold:.2f})",
            weight=1.5,
        )

    if max_val < threshold:
        return ReliabilityFactor(
            name="cam_quality",
            status="warning",
            badge_color=BADGE_YELLOW,
            message="Weak CAM activation",
            details=f"Max activation: {max_val:.2f}",
            weight=1.5,
        )

    if coverage < min_coverage:
        return ReliabilityFactor(
            name="cam_quality",
            status="warning",
            badge_color=BADGE_YELLOW,
            message="Low CAM coverage",
            details=f"Coverage: {coverage:.1%} of volume",
            weight=1.5,
        )

    return ReliabilityFactor(
        name="cam_quality",
        status="pass",
        badge_color=BADGE_GREEN,
        message="Good CAM activation",
        details=f"Max: {max_val:.2f}, Coverage: {coverage:.1%}",
        weight=1.5,
    )


def check_fragmentation_factor(
    num_components: int,
    warning_threshold: int = FRAGMENTATION_WARNING_THRESHOLD,
    critical_threshold: int = FRAGMENTATION_CRITICAL_THRESHOLD,
) -> ReliabilityFactor:
    """
    Check tumor segmentation fragmentation.

    Args:
        num_components: Number of connected components
        warning_threshold: Components count for warning
        critical_threshold: Components count for critical

    Returns:
        ReliabilityFactor for fragmentation
    """
    if num_components == 0:
        return ReliabilityFactor(
            name="fragmentation",
            status="fail",
            badge_color=BADGE_RED,
            message="No tumor detected",
            weight=2.0,
        )

    if num_components >= critical_threshold:
        return ReliabilityFactor(
            name="fragmentation",
            status="fail",
            badge_color=BADGE_RED,
            message="Highly fragmented segmentation",
            details=f"{num_components} disconnected regions",
            weight=2.0,
        )

    if num_components >= warning_threshold:
        return ReliabilityFactor(
            name="fragmentation",
            status="warning",
            badge_color=BADGE_YELLOW,
            message="Fragmented segmentation",
            details=f"{num_components} regions (consider reviewing threshold)",
            weight=2.0,
        )

    if num_components > 1:
        return ReliabilityFactor(
            name="fragmentation",
            status="pass",
            badge_color=BADGE_GREEN,
            message="Multiple tumor regions",
            details=f"{num_components} regions detected",
            weight=2.0,
        )

    return ReliabilityFactor(
        name="fragmentation",
        status="pass",
        badge_color=BADGE_GREEN,
        message="Single cohesive tumor",
        weight=2.0,
    )


def check_ratio_sanity_factor(
    sanity_result: Optional[SanityCheckResult],
) -> ReliabilityFactor:
    """
    Check tumor/brain ratio sanity.

    Args:
        sanity_result: Result from check_tumor_brain_ratio

    Returns:
        ReliabilityFactor for ratio sanity
    """
    if sanity_result is None:
        return ReliabilityFactor(
            name="ratio_sanity",
            status="warning",
            badge_color=BADGE_YELLOW,
            message="Ratio check not performed",
            weight=1.5,
        )

    if sanity_result.is_critical:
        return ReliabilityFactor(
            name="ratio_sanity",
            status="fail",
            badge_color=BADGE_RED,
            message="Tumor ratio critically high",
            details=f"Ratio: {sanity_result.tumor_brain_ratio:.1%} (likely error)",
            weight=1.5,
        )

    if sanity_result.is_capped:
        return ReliabilityFactor(
            name="ratio_sanity",
            status="fail",
            badge_color=BADGE_RED,
            message="Tumor ratio too high",
            details=f"Ratio: {sanity_result.tumor_brain_ratio:.1%} (capped)",
            weight=1.5,
        )

    if sanity_result.is_warning:
        return ReliabilityFactor(
            name="ratio_sanity",
            status="warning",
            badge_color=BADGE_YELLOW,
            message="Elevated tumor ratio",
            details=f"Ratio: {sanity_result.tumor_brain_ratio:.1%}",
            weight=1.5,
        )

    return ReliabilityFactor(
        name="ratio_sanity",
        status="pass",
        badge_color=BADGE_GREEN,
        message="Tumor ratio reasonable",
        details=f"Ratio: {sanity_result.tumor_brain_ratio:.1%}",
        weight=1.5,
    )


def check_extrusion_factor(
    is_2d_projection: bool,
    extrusion_severity: Optional[str] = None,
) -> ReliabilityFactor:
    """
    Check for 2D extrusion artifacts.

    Args:
        is_2d_projection: Whether volume is detected as 2D projection
        extrusion_severity: Severity level if known ("none", "mild", "severe")

    Returns:
        ReliabilityFactor for extrusion check
    """
    if is_2d_projection:
        return ReliabilityFactor(
            name="extrusion",
            status="fail",
            badge_color=BADGE_RED,
            message="2D projection detected",
            details="Volume appears extruded from single slice (non-diagnostic)",
            weight=2.5,
        )

    if extrusion_severity == "severe":
        return ReliabilityFactor(
            name="extrusion",
            status="fail",
            badge_color=BADGE_RED,
            message="Severe extrusion artifact",
            details="Z-slices highly similar",
            weight=2.5,
        )

    if extrusion_severity == "mild":
        return ReliabilityFactor(
            name="extrusion",
            status="warning",
            badge_color=BADGE_YELLOW,
            message="Possible extrusion artifact",
            details="Some z-slice similarity detected",
            weight=2.5,
        )

    return ReliabilityFactor(
        name="extrusion",
        status="pass",
        badge_color=BADGE_GREEN,
        message="Real 3D volume",
        details="Z-slices show expected variation",
        weight=2.5,
    )


def compute_reliability_badge(
    spacing: Optional[SpacingMetadata] = None,
    cam_3d: Optional[np.ndarray] = None,
    num_components: int = 0,
    sanity_result: Optional[SanityCheckResult] = None,
    is_2d_projection: bool = False,
    extrusion_severity: Optional[str] = None,
    print_output: bool = True,
) -> ReliabilityBadge:
    """
    Compute reliability badge based on multiple factors.

    Args:
        spacing: SpacingMetadata (None = unknown)
        cam_3d: 3D CAM array for quality assessment
        num_components: Number of connected components
        sanity_result: Result from check_tumor_brain_ratio
        is_2d_projection: Whether detected as 2D projection
        extrusion_severity: Extrusion artifact severity
        print_output: Whether to print results

    Returns:
        ReliabilityBadge with color, label, score, and bullet reasons
    """
    factors = []

    # Check each factor
    factors.append(check_spacing_factor(spacing))
    factors.append(check_cam_quality_factor(cam_3d))
    factors.append(check_fragmentation_factor(num_components))
    factors.append(check_ratio_sanity_factor(sanity_result))
    factors.append(check_extrusion_factor(is_2d_projection, extrusion_severity))

    # Count statuses
    pass_count = sum(1 for f in factors if f.status == "pass")
    warning_count = sum(1 for f in factors if f.status == "warning")
    fail_count = sum(1 for f in factors if f.status == "fail")

    # Compute weighted score
    total_weight = sum(f.weight for f in factors)
    score_sum = sum(
        f.weight * (1.0 if f.status == "pass" else 0.5 if f.status == "warning" else 0.0)
        for f in factors
    )
    score = score_sum / total_weight if total_weight > 0 else 0.0

    # Determine overall badge color and label
    if fail_count > 0 or score < 0.5:
        color = BADGE_RED
        label = "Low Confidence"
    elif warning_count > 1 or score < 0.75:
        color = BADGE_YELLOW
        label = "Review Recommended"
    else:
        color = BADGE_GREEN
        label = "High Confidence"

    # Generate bullet reasons (prioritize issues)
    bullet_reasons = []

    # Add failures first
    for f in factors:
        if f.status == "fail":
            bullet_reasons.append(f"❌ {f.message}")

    # Add warnings
    for f in factors:
        if f.status == "warning":
            bullet_reasons.append(f"⚠️ {f.message}")

    # Add passes (abbreviated if many)
    passes = [f for f in factors if f.status == "pass"]
    if len(passes) <= 3:
        for f in passes:
            bullet_reasons.append(f"✓ {f.message}")
    else:
        bullet_reasons.append(f"✓ {len(passes)} checks passed")

    badge = ReliabilityBadge(
        color=color,
        label=label,
        score=score,
        factors=factors,
        pass_count=pass_count,
        warning_count=warning_count,
        fail_count=fail_count,
        bullet_reasons=bullet_reasons,
    )

    if print_output:
        print("\n" + "=" * 60)
        print("RELIABILITY BADGE")
        print("=" * 60)
        print(badge.format_for_display())
        print()
        print(f"  Factors: {pass_count} pass, {warning_count} warning, {fail_count} fail")
        print("=" * 60 + "\n")

    return badge


def get_reliability_badge_for_result(
    cam_result: "CAMVolumeResult",
    sanity_result: Optional[SanityCheckResult] = None,
    is_2d_projection: bool = False,
    extrusion_severity: Optional[str] = None,
    print_output: bool = True,
) -> ReliabilityBadge:
    """
    Convenience function to compute reliability badge from CAMVolumeResult.

    Args:
        cam_result: Result from compute_cam_volume
        sanity_result: Result from check_tumor_brain_ratio
        is_2d_projection: Whether detected as 2D projection
        extrusion_severity: Extrusion artifact severity
        print_output: Whether to print results

    Returns:
        ReliabilityBadge
    """
    return compute_reliability_badge(
        spacing=cam_result.spacing,
        cam_3d=cam_result.cam_3d,
        num_components=cam_result.num_components,
        sanity_result=sanity_result,
        is_2d_projection=is_2d_projection,
        extrusion_severity=extrusion_severity,
        print_output=print_output,
    )


# =============================================================================
# MESH TRANSFORMS AND ALIGNMENT
# =============================================================================

@dataclass
class MeshTransform:
    """Affine transform for a mesh (4x4 matrix representation)."""
    # Core affine matrix (4x4)
    affine: np.ndarray  # 4x4 affine matrix

    # Decomposed components (for logging)
    translation: Tuple[float, float, float]  # (x, y, z) offset
    rotation: Optional[np.ndarray] = None  # 3x3 rotation matrix
    scale: Tuple[float, float, float] = (1.0, 1.0, 1.0)  # (sx, sy, sz)

    # Source info
    mesh_type: str = "unknown"  # "brain", "tumor", etc.
    source_file: Optional[str] = None
    spacing_mm: Optional[Tuple[float, float, float]] = None

    # Coordinate system info
    coordinate_system: str = "RAS"  # RAS, LPS, voxel, etc.
    origin_voxel: Optional[Tuple[int, int, int]] = None

    def __post_init__(self):
        """Ensure affine is numpy array."""
        if not isinstance(self.affine, np.ndarray):
            self.affine = np.array(self.affine, dtype=np.float64)
        if self.affine.shape != (4, 4):
            raise ValueError(f"Affine must be 4x4, got {self.affine.shape}")

    @classmethod
    def identity(cls, mesh_type: str = "unknown") -> "MeshTransform":
        """Create identity transform."""
        return cls(
            affine=np.eye(4, dtype=np.float64),
            translation=(0.0, 0.0, 0.0),
            rotation=np.eye(3, dtype=np.float64),
            scale=(1.0, 1.0, 1.0),
            mesh_type=mesh_type,
        )

    @classmethod
    def from_spacing_and_origin(
        cls,
        spacing: Tuple[float, float, float],
        origin: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        mesh_type: str = "unknown",
    ) -> "MeshTransform":
        """Create transform from voxel spacing and world origin."""
        affine = np.eye(4, dtype=np.float64)
        affine[0, 0] = spacing[0]
        affine[1, 1] = spacing[1]
        affine[2, 2] = spacing[2]
        affine[0, 3] = origin[0]
        affine[1, 3] = origin[1]
        affine[2, 3] = origin[2]

        return cls(
            affine=affine,
            translation=origin,
            rotation=np.eye(3, dtype=np.float64),
            scale=spacing,
            mesh_type=mesh_type,
            spacing_mm=spacing,
        )

    def to_dict(self) -> dict:
        return {
            "affine": self.affine.tolist(),
            "translation": list(self.translation),
            "rotation": self.rotation.tolist() if self.rotation is not None else None,
            "scale": list(self.scale),
            "mesh_type": self.mesh_type,
            "source_file": self.source_file,
            "spacing_mm": list(self.spacing_mm) if self.spacing_mm else None,
            "coordinate_system": self.coordinate_system,
            "origin_voxel": list(self.origin_voxel) if self.origin_voxel else None,
        }

    def apply_to_vertices(self, vertices: np.ndarray) -> np.ndarray:
        """Apply transform to vertex array (Nx3)."""
        # Convert to homogeneous coordinates
        n_vertices = len(vertices)
        homogeneous = np.ones((n_vertices, 4), dtype=np.float64)
        homogeneous[:, :3] = vertices

        # Apply transform
        transformed = (self.affine @ homogeneous.T).T

        return transformed[:, :3].astype(vertices.dtype)

    def inverse(self) -> "MeshTransform":
        """Return inverse transform."""
        inv_affine = np.linalg.inv(self.affine)
        inv_translation = tuple(-inv_affine[:3, 3])

        return MeshTransform(
            affine=inv_affine,
            translation=inv_translation,
            rotation=self.rotation.T if self.rotation is not None else None,
            scale=tuple(1.0 / s if s != 0 else 1.0 for s in self.scale),
            mesh_type=self.mesh_type + "_inverse",
        )


@dataclass
class TransformMismatchResult:
    """Result of comparing two mesh transforms."""
    # Meshes compared
    mesh_a_type: str
    mesh_b_type: str

    # Mismatch detection
    has_mismatch: bool
    mismatch_type: str  # "none", "translation", "rotation", "scale", "mixed"

    # Differences
    translation_diff: Tuple[float, float, float]
    translation_diff_mm: float  # Euclidean distance
    rotation_diff_deg: float  # Angular difference
    scale_diff: Tuple[float, float, float]
    max_scale_diff: float

    # Correction info
    correction_applied: bool
    correction_transform: Optional[MeshTransform]

    # Messages
    warning_message: Optional[str]

    def to_dict(self) -> dict:
        return {
            "mesh_a_type": self.mesh_a_type,
            "mesh_b_type": self.mesh_b_type,
            "has_mismatch": self.has_mismatch,
            "mismatch_type": self.mismatch_type,
            "translation_diff": list(self.translation_diff),
            "translation_diff_mm": self.translation_diff_mm,
            "rotation_diff_deg": self.rotation_diff_deg,
            "scale_diff": list(self.scale_diff),
            "max_scale_diff": self.max_scale_diff,
            "correction_applied": self.correction_applied,
            "correction_transform": self.correction_transform.to_dict() if self.correction_transform else None,
            "warning_message": self.warning_message,
        }


def log_mesh_transform(
    transform: MeshTransform,
    print_output: bool = True,
) -> dict:
    """
    Log mesh transform details.

    Args:
        transform: MeshTransform to log
        print_output: Whether to print to console

    Returns:
        Dict with logged information
    """
    log_info = {
        "mesh_type": transform.mesh_type,
        "coordinate_system": transform.coordinate_system,
        "translation": transform.translation,
        "scale": transform.scale,
        "affine_determinant": float(np.linalg.det(transform.affine)),
    }

    if transform.spacing_mm:
        log_info["spacing_mm"] = transform.spacing_mm

    if transform.source_file:
        log_info["source_file"] = transform.source_file

    if print_output:
        print(f"\n  TRANSFORM LOG [{transform.mesh_type.upper()}]:")
        print(f"    Coordinate system: {transform.coordinate_system}")
        print(f"    Translation (mm): ({transform.translation[0]:.3f}, {transform.translation[1]:.3f}, {transform.translation[2]:.3f})")
        print(f"    Scale: ({transform.scale[0]:.6f}, {transform.scale[1]:.6f}, {transform.scale[2]:.6f})")
        if transform.spacing_mm:
            print(f"    Spacing (mm): {transform.spacing_mm}")
        print(f"    Affine determinant: {log_info['affine_determinant']:.6f}")
        print(f"    Affine matrix:")
        for row in transform.affine:
            print(f"      [{row[0]:10.6f} {row[1]:10.6f} {row[2]:10.6f} {row[3]:10.6f}]")

    return log_info


def check_transform_mismatch(
    transform_a: MeshTransform,
    transform_b: MeshTransform,
    translation_tol: float = TRANSFORM_TOLERANCE_TRANSLATION,
    rotation_tol: float = TRANSFORM_TOLERANCE_ROTATION,
    scale_tol: float = TRANSFORM_TOLERANCE_SCALE,
    print_output: bool = True,
) -> TransformMismatchResult:
    """
    Check if two mesh transforms are mismatched.

    Args:
        transform_a: First transform (typically brain mesh)
        transform_b: Second transform (typically tumor mesh)
        translation_tol: Tolerance for translation difference (mm)
        rotation_tol: Tolerance for rotation difference (radians)
        scale_tol: Tolerance for scale difference
        print_output: Whether to print results

    Returns:
        TransformMismatchResult with mismatch details
    """
    if print_output:
        print("\n" + "=" * 60)
        print("TRANSFORM MISMATCH CHECK")
        print("=" * 60)
        print(f"  Comparing: {transform_a.mesh_type} vs {transform_b.mesh_type}")

    # Translation difference
    trans_diff = tuple(
        transform_b.translation[i] - transform_a.translation[i]
        for i in range(3)
    )
    trans_diff_mm = float(np.linalg.norm(trans_diff))

    # Scale difference
    scale_diff = tuple(
        abs(transform_b.scale[i] - transform_a.scale[i])
        for i in range(3)
    )
    max_scale_diff = max(scale_diff)

    # Rotation difference (if available)
    rotation_diff_deg = 0.0
    if transform_a.rotation is not None and transform_b.rotation is not None:
        # Compute relative rotation
        rel_rotation = transform_b.rotation @ transform_a.rotation.T
        # Angle from rotation matrix trace
        trace = np.trace(rel_rotation)
        trace = np.clip(trace, -1.0, 3.0)
        angle_rad = np.arccos((trace - 1.0) / 2.0)
        rotation_diff_deg = float(np.degrees(angle_rad))

    # Determine mismatch type
    has_translation_mismatch = trans_diff_mm > translation_tol
    has_rotation_mismatch = rotation_diff_deg > np.degrees(rotation_tol)
    has_scale_mismatch = max_scale_diff > scale_tol

    has_mismatch = has_translation_mismatch or has_rotation_mismatch or has_scale_mismatch

    if not has_mismatch:
        mismatch_type = "none"
    elif has_translation_mismatch and has_rotation_mismatch and has_scale_mismatch:
        mismatch_type = "mixed"
    elif has_translation_mismatch and has_scale_mismatch:
        mismatch_type = "translation+scale"
    elif has_translation_mismatch and has_rotation_mismatch:
        mismatch_type = "translation+rotation"
    elif has_rotation_mismatch and has_scale_mismatch:
        mismatch_type = "rotation+scale"
    elif has_translation_mismatch:
        mismatch_type = "translation"
    elif has_rotation_mismatch:
        mismatch_type = "rotation"
    else:
        mismatch_type = "scale"

    # Generate warning message
    warning_message = None
    if has_mismatch:
        parts = []
        if has_translation_mismatch:
            parts.append(f"translation differs by {trans_diff_mm:.3f}mm")
        if has_rotation_mismatch:
            parts.append(f"rotation differs by {rotation_diff_deg:.3f}°")
        if has_scale_mismatch:
            parts.append(f"scale differs by {max_scale_diff:.6f}")
        warning_message = f"Transform mismatch detected: {', '.join(parts)}"

    if print_output:
        print(f"\n  Translation difference: {trans_diff_mm:.6f} mm")
        print(f"    Components: ({trans_diff[0]:.6f}, {trans_diff[1]:.6f}, {trans_diff[2]:.6f})")
        print(f"  Rotation difference: {rotation_diff_deg:.6f}°")
        print(f"  Scale difference (max): {max_scale_diff:.6f}")
        print(f"    Components: ({scale_diff[0]:.6f}, {scale_diff[1]:.6f}, {scale_diff[2]:.6f})")
        print(f"\n  Tolerances: trans={translation_tol}mm, rot={np.degrees(rotation_tol):.6f}°, scale={scale_tol}")
        print(f"\n  HAS MISMATCH: {has_mismatch}")
        if has_mismatch:
            print(f"  Mismatch type: {mismatch_type}")
            print(f"  ⚠️  {warning_message}")
        print("=" * 60 + "\n")

    return TransformMismatchResult(
        mesh_a_type=transform_a.mesh_type,
        mesh_b_type=transform_b.mesh_type,
        has_mismatch=has_mismatch,
        mismatch_type=mismatch_type,
        translation_diff=trans_diff,
        translation_diff_mm=trans_diff_mm,
        rotation_diff_deg=rotation_diff_deg,
        scale_diff=scale_diff,
        max_scale_diff=max_scale_diff,
        correction_applied=False,
        correction_transform=None,
        warning_message=warning_message,
    )


def compute_correction_transform(
    source_transform: MeshTransform,
    target_transform: MeshTransform,
) -> MeshTransform:
    """
    Compute transform to align source mesh to target coordinate system.

    Args:
        source_transform: Transform of mesh to be corrected
        target_transform: Transform of reference mesh

    Returns:
        MeshTransform that when applied to source vertices,
        aligns them to target coordinate system
    """
    # Correction = target @ source_inverse
    source_inv = np.linalg.inv(source_transform.affine)
    correction_affine = target_transform.affine @ source_inv

    # Extract translation from correction
    correction_translation = tuple(correction_affine[:3, 3])

    return MeshTransform(
        affine=correction_affine,
        translation=correction_translation,
        mesh_type="correction",
    )


def apply_transform_correction(
    vertices: np.ndarray,
    source_transform: MeshTransform,
    target_transform: MeshTransform,
    print_output: bool = True,
) -> Tuple[np.ndarray, MeshTransform, TransformMismatchResult]:
    """
    Apply transform correction to align source mesh to target.

    Args:
        vertices: Nx3 vertex array to transform
        source_transform: Current transform of vertices
        target_transform: Target transform to align to
        print_output: Whether to print progress

    Returns:
        Tuple of (corrected_vertices, correction_transform, mismatch_result)
    """
    if print_output:
        print("\n" + "=" * 60)
        print("APPLYING TRANSFORM CORRECTION")
        print("=" * 60)

    # Check mismatch
    mismatch_result = check_transform_mismatch(
        source_transform, target_transform, print_output=False
    )

    if not mismatch_result.has_mismatch:
        if print_output:
            print("  No mismatch detected - no correction needed")
            print("=" * 60 + "\n")
        return vertices.copy(), MeshTransform.identity("no_correction"), mismatch_result

    # Compute correction
    correction = compute_correction_transform(source_transform, target_transform)

    if print_output:
        print(f"  Source: {source_transform.mesh_type}")
        print(f"  Target: {target_transform.mesh_type}")
        print(f"  Mismatch type: {mismatch_result.mismatch_type}")
        print(f"\n  Correction transform:")
        print(f"    Translation: ({correction.translation[0]:.6f}, {correction.translation[1]:.6f}, {correction.translation[2]:.6f})")

    # Apply correction to vertices
    corrected_vertices = correction.apply_to_vertices(vertices)

    # Update mismatch result
    mismatch_result.correction_applied = True
    mismatch_result.correction_transform = correction

    if print_output:
        print(f"\n  Corrected {len(vertices)} vertices")
        print("=" * 60 + "\n")

    return corrected_vertices, correction, mismatch_result


# =============================================================================
# CENTROID MARKER OVERLAY
# =============================================================================

@dataclass
class CentroidMarker:
    """Centroid marker for tumor visualization."""
    # Position
    centroid_voxels: Tuple[float, float, float]
    centroid_mm: Optional[Tuple[float, float, float]]

    # Marker properties
    marker_radius_mm: float = 2.0
    marker_color: Tuple[float, float, float] = (1.0, 0.0, 0.0)  # RGB
    marker_opacity: float = 1.0

    # Label
    label: str = "Tumor Centroid"
    component_index: int = 0

    # Transform info
    transform: Optional[MeshTransform] = None

    def to_dict(self) -> dict:
        return {
            "centroid_voxels": list(self.centroid_voxels),
            "centroid_mm": list(self.centroid_mm) if self.centroid_mm else None,
            "marker_radius_mm": self.marker_radius_mm,
            "marker_color": list(self.marker_color),
            "marker_opacity": self.marker_opacity,
            "label": self.label,
            "component_index": self.component_index,
            "transform": self.transform.to_dict() if self.transform else None,
        }

    def get_marker_vertices(self, resolution: int = 16) -> np.ndarray:
        """
        Generate sphere vertices for marker visualization.

        Args:
            resolution: Number of latitude/longitude divisions

        Returns:
            Nx3 array of sphere surface vertices
        """
        # Use centroid_mm if available, otherwise use voxels
        center = self.centroid_mm if self.centroid_mm else self.centroid_voxels
        radius = self.marker_radius_mm

        # Generate sphere points
        phi = np.linspace(0, np.pi, resolution)
        theta = np.linspace(0, 2 * np.pi, resolution * 2)
        phi, theta = np.meshgrid(phi, theta)

        x = center[0] + radius * np.sin(phi) * np.cos(theta)
        y = center[1] + radius * np.sin(phi) * np.sin(theta)
        z = center[2] + radius * np.cos(phi)

        vertices = np.stack([x.ravel(), y.ravel(), z.ravel()], axis=1)

        return vertices.astype(np.float32)


def compute_centroid_markers(
    components: List[ConnectedComponent3D],
    spacing: Optional[SpacingMetadata] = None,
    marker_radius_mm: float = 2.0,
    max_markers: int = 5,
    print_output: bool = True,
) -> List[CentroidMarker]:
    """
    Compute centroid markers for tumor components.

    Args:
        components: List of connected components
        spacing: Voxel spacing metadata
        marker_radius_mm: Radius of marker spheres
        max_markers: Maximum number of markers to create
        print_output: Whether to print progress

    Returns:
        List of CentroidMarker objects
    """
    if print_output:
        print("\n" + "=" * 60)
        print("COMPUTING CENTROID MARKERS")
        print("=" * 60)

    markers = []

    for i, component in enumerate(components[:max_markers]):
        centroid_mm = component.centroid_mm

        # Create transform if spacing available
        transform = None
        if spacing and spacing.is_known and spacing.spacing:
            transform = MeshTransform.from_spacing_and_origin(
                spacing=spacing.spacing,
                origin=(0.0, 0.0, 0.0),
                mesh_type=f"marker_{i}",
            )

        marker = CentroidMarker(
            centroid_voxels=component.centroid_voxels,
            centroid_mm=centroid_mm,
            marker_radius_mm=marker_radius_mm,
            label=f"Tumor {i + 1}" if i > 0 else "Tumor Centroid",
            component_index=i,
            transform=transform,
        )
        markers.append(marker)

        if print_output:
            print(f"\n  Marker {i + 1}:")
            print(f"    Centroid (voxels): ({component.centroid_voxels[0]:.2f}, {component.centroid_voxels[1]:.2f}, {component.centroid_voxels[2]:.2f})")
            if centroid_mm:
                print(f"    Centroid (mm): ({centroid_mm[0]:.2f}, {centroid_mm[1]:.2f}, {centroid_mm[2]:.2f})")
            print(f"    Volume: {component.volume_voxels} voxels")

    if print_output:
        print(f"\n  Total markers: {len(markers)}")
        print("=" * 60 + "\n")

    return markers


def align_centroid_to_mesh(
    marker: CentroidMarker,
    mesh_transform: MeshTransform,
    print_output: bool = True,
) -> CentroidMarker:
    """
    Align centroid marker to mesh coordinate system.

    Args:
        marker: CentroidMarker to align
        mesh_transform: Target mesh transform
        print_output: Whether to print progress

    Returns:
        New CentroidMarker aligned to mesh coordinates
    """
    if marker.transform is None:
        # Marker has no transform, assume it's in same space
        return marker

    # Check for mismatch
    mismatch = check_transform_mismatch(
        marker.transform, mesh_transform, print_output=False
    )

    if not mismatch.has_mismatch:
        return marker

    if print_output:
        print(f"\n  Aligning centroid marker to mesh...")
        print(f"    Mismatch: {mismatch.mismatch_type}")

    # Compute corrected centroid
    if marker.centroid_mm:
        centroid_array = np.array([marker.centroid_mm])
        corrected, _, _ = apply_transform_correction(
            centroid_array,
            marker.transform,
            mesh_transform,
            print_output=False,
        )
        corrected_mm = tuple(corrected[0])
    else:
        corrected_mm = None

    # Create new marker with corrected position
    return CentroidMarker(
        centroid_voxels=marker.centroid_voxels,
        centroid_mm=corrected_mm,
        marker_radius_mm=marker.marker_radius_mm,
        marker_color=marker.marker_color,
        marker_opacity=marker.marker_opacity,
        label=marker.label,
        component_index=marker.component_index,
        transform=mesh_transform,
    )


def extract_connected_components_3d(
    mask: np.ndarray,
    cam_3d: np.ndarray,
    spacing: SpacingMetadata,
    min_volume_voxels: int = DEFAULT_MIN_VOLUME_VOXELS,
) -> List[ConnectedComponent3D]:
    """
    Extract 3D connected components from tumor mask.

    Args:
        mask: Binary 3D mask
        cam_3d: 3D CAM values for computing mean/max
        spacing: Voxel spacing metadata
        min_volume_voxels: Minimum component size in voxels

    Returns:
        List of ConnectedComponent3D objects
    """
    if not HAS_SKIMAGE:
        # Fallback without skimage
        return _extract_components_scipy(mask, cam_3d, spacing, min_volume_voxels)

    # Label connected components
    labeled, num_labels = label(mask, return_num=True)

    if num_labels == 0:
        return []

    # Get region properties
    regions = regionprops(labeled, intensity_image=cam_3d)

    components = []
    for region in regions:
        if region.area < min_volume_voxels:
            continue

        # Volume in mm³
        volume_mm3 = None
        if spacing.is_known and spacing.voxel_volume is not None:
            volume_mm3 = region.area * spacing.voxel_volume

        # Centroid in mm
        centroid_mm = None
        if spacing.is_known and spacing.spacing is not None:
            centroid_voxels = region.centroid
            if spacing.spacing_order == "zyx":
                centroid_mm = tuple(
                    c * s for c, s in zip(centroid_voxels, spacing.spacing)
                )
            else:
                centroid_mm = tuple(
                    c * s for c, s in zip(centroid_voxels, reversed(spacing.spacing))
                )

        # Z extent
        bbox = region.bbox  # (min_z, min_y, min_x, max_z, max_y, max_x)
        z_extent_slices = bbox[3] - bbox[0]
        z_extent_mm = None
        if spacing.is_known and spacing.z_spacing is not None:
            z_extent_mm = z_extent_slices * spacing.z_spacing

        # Handle deprecated property names (skimage 0.26+)
        mean_intensity = getattr(region, 'intensity_mean', None)
        if mean_intensity is None:
            mean_intensity = getattr(region, 'mean_intensity', 0.0)
        max_intensity = getattr(region, 'intensity_max', None)
        if max_intensity is None:
            max_intensity = getattr(region, 'max_intensity', 0.0)

        components.append(ConnectedComponent3D(
            label=region.label,
            volume_voxels=region.area,
            volume_mm3=volume_mm3,
            centroid_voxels=region.centroid,
            centroid_mm=centroid_mm,
            bbox=bbox,
            z_extent_slices=z_extent_slices,
            z_extent_mm=z_extent_mm,
            mean_cam_value=float(mean_intensity),
            max_cam_value=float(max_intensity),
        ))

    # Sort by volume (largest first)
    components.sort(key=lambda c: c.volume_voxels, reverse=True)

    return components


def _extract_components_scipy(
    mask: np.ndarray,
    cam_3d: np.ndarray,
    spacing: SpacingMetadata,
    min_volume_voxels: int,
) -> List[ConnectedComponent3D]:
    """Fallback component extraction using scipy."""
    if not HAS_SCIPY:
        return []

    labeled, num_labels = ndimage.label(mask)

    if num_labels == 0:
        return []

    components = []
    for i in range(1, num_labels + 1):
        component_mask = labeled == i
        volume_voxels = int(np.sum(component_mask))

        if volume_voxels < min_volume_voxels:
            continue

        # Volume in mm³
        volume_mm3 = None
        if spacing.is_known and spacing.voxel_volume is not None:
            volume_mm3 = volume_voxels * spacing.voxel_volume

        # Centroid
        centroid_voxels = tuple(ndimage.center_of_mass(component_mask))
        centroid_mm = None
        if spacing.is_known and spacing.spacing is not None:
            if spacing.spacing_order == "zyx":
                centroid_mm = tuple(
                    c * s for c, s in zip(centroid_voxels, spacing.spacing)
                )

        # Bounding box
        slices = ndimage.find_objects(labeled)[i - 1]
        bbox = (
            slices[0].start, slices[1].start, slices[2].start,
            slices[0].stop, slices[1].stop, slices[2].stop,
        )
        z_extent_slices = bbox[3] - bbox[0]
        z_extent_mm = None
        if spacing.is_known and spacing.z_spacing is not None:
            z_extent_mm = z_extent_slices * spacing.z_spacing

        # CAM values
        cam_values = cam_3d[component_mask]
        mean_cam = float(np.mean(cam_values)) if len(cam_values) > 0 else 0.0
        max_cam = float(np.max(cam_values)) if len(cam_values) > 0 else 0.0

        components.append(ConnectedComponent3D(
            label=i,
            volume_voxels=volume_voxels,
            volume_mm3=volume_mm3,
            centroid_voxels=centroid_voxels,
            centroid_mm=centroid_mm,
            bbox=bbox,
            z_extent_slices=z_extent_slices,
            z_extent_mm=z_extent_mm,
            mean_cam_value=mean_cam,
            max_cam_value=max_cam,
        ))

    components.sort(key=lambda c: c.volume_voxels, reverse=True)
    return components


# =============================================================================
# MAIN FUNCTION
# =============================================================================

def compute_cam_volume(
    volume: np.ndarray,
    spacing: Optional[Union[Tuple[float, float, float], SpacingMetadata]] = None,
    cam_function: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    confidence_function: Optional[Callable[[np.ndarray], float]] = None,
    threshold: float = DEFAULT_CAM_THRESHOLD,
    threshold_method: ThresholdMethod = 'fixed',
    percentile: float = 90.0,
    target_coverage: float = 0.10,
    coverage_tolerance: float = 0.01,
    slice_quality_filter: Optional[SliceQualityFilter] = None,
    apply_morphology: bool = True,
    morphology_radius: int = DEFAULT_MORPHOLOGY_RADIUS,
    min_component_voxels: int = DEFAULT_MIN_VOLUME_VOXELS,
    keep_top_k_components: Optional[int] = None,
    z_axis: int = 0,
    output_dir: Optional[Path] = None,
    prefix: str = "cam_volume",
    print_output: bool = True,
) -> CAMVolumeResult:
    """
    Compute 3D CAM volume from MRI data.

    Iterates through slices, computes 2D CAM per slice, stacks into 3D CAM,
    then applies threshold + 3D morphology + connected components to get
    tumor_mask_3d.

    Args:
        volume: 3D MRI volume array (z, y, x) or specified by z_axis
        spacing: Voxel spacing as tuple (z, y, x) or SpacingMetadata.
                 If None, mm-based metrics will be null with warning.
        cam_function: Function to compute 2D CAM from a slice.
                      Signature: cam_function(slice_2d) -> cam_2d
                      If None, uses default placeholder.
        confidence_function: Optional function to compute model confidence per slice.
                            Signature: confidence_function(slice_2d) -> float
        threshold: Threshold for binarizing CAM (for fixed method)
        threshold_method: 'fixed', 'percentile', 'otsu', or 'target_coverage'
        percentile: Percentile for percentile method (e.g., 90 = top 10%)
        target_coverage: Target coverage for target_coverage method (e.g., 0.10 = 10%)
        coverage_tolerance: Tolerance for target_coverage search
        slice_quality_filter: Optional filter to exclude low-quality slices
        apply_morphology: Whether to apply 3D morphology cleanup
        morphology_radius: Radius for morphological operations
        min_component_voxels: Minimum size for connected components
        keep_top_k_components: If set, only keep top K largest components
        z_axis: Which axis is the slice axis (default 0)
        output_dir: Directory to save outputs
        prefix: Prefix for output files
        print_output: Whether to print progress

    Returns:
        CAMVolumeResult with 3D CAM, tumor mask, and metrics
    """
    if volume.ndim != 3:
        raise ValueError(f"Volume must be 3D, got shape {volume.shape}")

    # Parse spacing metadata
    if spacing is None:
        spacing_meta = SpacingMetadata.unknown()
        spacing_warning = "Spacing unknown - mm-based metrics unavailable"
    elif isinstance(spacing, SpacingMetadata):
        spacing_meta = spacing
        spacing_warning = None if spacing.is_known else "Spacing unknown - mm-based metrics unavailable"
    else:
        spacing_meta = SpacingMetadata.from_tuple(spacing)
        spacing_warning = None

    # Use default CAM function if not provided
    if cam_function is None:
        cam_function = default_cam_2d

    # Get number of slices
    num_slices = volume.shape[z_axis]

    if print_output:
        print("\n" + "=" * 60)
        print("COMPUTING 3D CAM VOLUME")
        print("=" * 60)
        print(f"  Volume shape: {volume.shape}")
        print(f"  Z-axis: {z_axis} ({num_slices} slices)")
        print(f"  Spacing: {spacing_meta.spacing if spacing_meta.is_known else 'UNKNOWN'}")
        if spacing_warning:
            print(f"  ⚠️  {spacing_warning}")

    # Initialize CAM 3D array
    cam_3d = np.zeros_like(volume, dtype=np.float32)

    # Process each slice
    slice_results = []
    for i in range(num_slices):
        # Extract slice
        if z_axis == 0:
            slice_2d = volume[i, :, :]
        elif z_axis == 1:
            slice_2d = volume[:, i, :]
        else:
            slice_2d = volume[:, :, i]

        # Compute CAM for this slice
        cam_2d = cam_function(slice_2d)

        # Ensure proper shape and type
        cam_2d = cam_2d.astype(np.float32)
        if cam_2d.shape != slice_2d.shape:
            raise ValueError(
                f"CAM shape {cam_2d.shape} doesn't match slice shape {slice_2d.shape}"
            )

        # Store in 3D array
        if z_axis == 0:
            cam_3d[i, :, :] = cam_2d
        elif z_axis == 1:
            cam_3d[:, i, :] = cam_2d
        else:
            cam_3d[:, :, i] = cam_2d

        # Compute slice statistics
        has_activation = cam_2d.max() > threshold
        activation_mask = cam_2d > threshold
        activation_area = int(np.sum(activation_mask))

        # Compute quality metrics
        peakiness, coverage, entropy = compute_slice_quality_metrics(cam_2d, threshold)

        # Optionally compute confidence
        confidence = None
        if confidence_function is not None:
            confidence = confidence_function(slice_2d)

        slice_results.append(CAMSliceResult(
            slice_index=i,
            cam_2d=cam_2d,
            has_activation=has_activation,
            max_activation=float(cam_2d.max()),
            mean_activation=float(cam_2d.mean()),
            activation_area_px=activation_area,
            confidence=confidence,
            peakiness=peakiness,
            coverage=coverage,
            entropy=entropy,
        ))

    if print_output:
        slices_with_activation = sum(1 for s in slice_results if s.has_activation)
        print(f"  Slices with activation: {slices_with_activation}/{num_slices}")

    # Apply slice quality filtering
    slice_filter_summary = None
    if slice_quality_filter is not None and slice_quality_filter.enabled:
        slice_filter_summary = filter_slices(slice_results, slice_quality_filter)
        cam_3d = apply_slice_filter_to_volume(cam_3d, slice_filter_summary, z_axis)

        if print_output:
            print(f"\nSLICE FILTERING:")
            print(f"  Kept: {slice_filter_summary.kept_slices}/{slice_filter_summary.total_slices}")
            print(f"  Removed: {slice_filter_summary.removed_slices}")
            if slice_filter_summary.removed_indices:
                print(f"  Removed indices: {slice_filter_summary.removed_indices[:10]}"
                      f"{'...' if len(slice_filter_summary.removed_indices) > 10 else ''}")

    # Threshold to get binary mask using adaptive method
    tumor_mask_3d, thresh_used = threshold_cam_3d(
        cam_3d,
        method=threshold_method,
        threshold=threshold,
        percentile=percentile,
        target_coverage=target_coverage,
        coverage_tolerance=coverage_tolerance,
    )

    if print_output:
        print(f"\nTHRESHOLDING (method={threshold_method}, threshold_used={thresh_used:.4f}):")
        print(f"  Tumor voxels before morphology: {np.sum(tumor_mask_3d)}")

    # Apply 3D morphology
    morphology_applied = False
    if apply_morphology and (HAS_SCIPY or HAS_SKIMAGE):
        tumor_mask_3d = apply_3d_morphology(
            tumor_mask_3d,
            opening_radius=morphology_radius,
            closing_radius=morphology_radius,
        )
        morphology_applied = True
        if print_output:
            print(f"  Tumor voxels after morphology: {np.sum(tumor_mask_3d)}")

    # Extract connected components
    components = extract_connected_components_3d(
        tumor_mask_3d, cam_3d, spacing_meta, min_component_voxels
    )

    if print_output:
        print(f"\nCONNECTED COMPONENTS:")
        print(f"  Total components found: {len(components)}")

    # Optionally keep only top K components
    if keep_top_k_components is not None and len(components) > keep_top_k_components:
        kept_labels = {c.label for c in components[:keep_top_k_components]}
        components = components[:keep_top_k_components]

        # Update mask to only include kept components
        if HAS_SKIMAGE:
            labeled = label(tumor_mask_3d)
            tumor_mask_3d = np.isin(labeled, list(kept_labels)).astype(np.uint8)
        elif HAS_SCIPY:
            labeled, _ = ndimage.label(tumor_mask_3d)
            tumor_mask_3d = np.isin(labeled, list(kept_labels)).astype(np.uint8)

        if print_output:
            print(f"  Kept top {keep_top_k_components} components")

    # Aggregate metrics
    total_tumor_voxels = int(np.sum(tumor_mask_3d))
    total_tumor_volume_mm3 = None
    if spacing_meta.is_known and spacing_meta.voxel_volume is not None:
        total_tumor_volume_mm3 = total_tumor_voxels * spacing_meta.voxel_volume

    # Z extent
    if total_tumor_voxels > 0:
        z_indices = np.any(tumor_mask_3d, axis=(1, 2) if z_axis == 0 else
                          (0, 2) if z_axis == 1 else (0, 1))
        z_extent_slices = int(np.sum(z_indices))
    else:
        z_extent_slices = 0

    z_extent_mm = None
    if spacing_meta.is_known and spacing_meta.z_spacing is not None:
        z_extent_mm = z_extent_slices * spacing_meta.z_spacing

    # Find largest component
    largest_label = components[0].label if components else None

    if print_output:
        print(f"\nAGGREGATE METRICS:")
        print(f"  Total tumor voxels: {total_tumor_voxels}")
        if total_tumor_volume_mm3 is not None:
            print(f"  Total tumor volume: {total_tumor_volume_mm3:.2f} mm³")
        else:
            print(f"  Total tumor volume: [null - spacing unknown]")
        print(f"  Z extent: {z_extent_slices} slices")
        if z_extent_mm is not None:
            print(f"  Z extent: {z_extent_mm:.2f} mm")
        else:
            print(f"  Z extent mm: [null - spacing unknown]")

        if components:
            print(f"\nLARGEST COMPONENT:")
            c = components[0]
            print(f"  Volume: {c.volume_voxels} voxels")
            if c.volume_mm3 is not None:
                print(f"  Volume: {c.volume_mm3:.2f} mm³")
            print(f"  Z extent: {c.z_extent_slices} slices")
            print(f"  Mean CAM: {c.mean_cam_value:.3f}")

    # Create result
    result = CAMVolumeResult(
        volume_shape=volume.shape,
        num_slices_processed=num_slices,
        spacing=spacing_meta,
        cam_3d=cam_3d,
        tumor_mask_3d=tumor_mask_3d,
        slice_results=slice_results,
        components=components,
        num_components=len(components),
        largest_component_label=largest_label,
        total_tumor_voxels=total_tumor_voxels,
        total_tumor_volume_mm3=total_tumor_volume_mm3,
        tumor_z_extent_slices=z_extent_slices,
        tumor_z_extent_mm=z_extent_mm,
        threshold_used=threshold,
        morphology_applied=morphology_applied,
        spacing_warning=spacing_warning,
        slice_filter_summary=slice_filter_summary,
    )

    # Save outputs if requested
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save CAM 3D
        cam_path = output_dir / f"{prefix}_cam_3d.npy"
        np.save(cam_path, cam_3d)
        result.cam_3d_path = cam_path

        # Save tumor mask 3D
        mask_path = output_dir / f"{prefix}_tumor_mask_3d.npy"
        np.save(mask_path, tumor_mask_3d)
        result.tumor_mask_3d_path = mask_path

        # Save metadata
        metadata_path = output_dir / f"{prefix}_metadata.json"
        # Create serializable version (without numpy arrays in slice_results)
        result_dict = result.to_dict()
        with open(metadata_path, 'w') as f:
            json.dump(result_dict, f, indent=2)

        if print_output:
            print(f"\nSAVED:")
            print(f"  CAM 3D: {cam_path}")
            print(f"  Tumor mask: {mask_path}")
            print(f"  Metadata: {metadata_path}")

    if print_output:
        print("=" * 60 + "\n")

    return result


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def compute_cam_volume_with_model(
    volume: np.ndarray,
    model,
    target_layer: str,
    spacing: Optional[Tuple[float, float, float]] = None,
    **kwargs,
) -> CAMVolumeResult:
    """
    Compute 3D CAM volume using a trained model and GradCAM.

    This is a convenience wrapper that creates a CAM function
    from a PyTorch model and target layer.

    Args:
        volume: 3D MRI volume
        model: PyTorch model
        target_layer: Name of layer to extract CAM from
        spacing: Voxel spacing
        **kwargs: Additional arguments for compute_cam_volume

    Returns:
        CAMVolumeResult
    """
    try:
        from pytorch_grad_cam import GradCAM
        import torch
    except ImportError:
        raise ImportError("pytorch-grad-cam and torch required for model-based CAM")

    # Get target layer
    target_layers = [dict(model.named_modules())[target_layer]]

    # Create GradCAM
    cam = GradCAM(model=model, target_layers=target_layers)

    def cam_function(slice_2d: np.ndarray) -> np.ndarray:
        # Prepare input
        input_tensor = torch.from_numpy(slice_2d).float()
        input_tensor = input_tensor.unsqueeze(0).unsqueeze(0)  # Add batch and channel

        # Compute CAM
        with torch.no_grad():
            grayscale_cam = cam(input_tensor=input_tensor, targets=None)

        return grayscale_cam[0, :]

    return compute_cam_volume(volume, spacing, cam_function, **kwargs)


def get_tumor_mask_3d(
    volume: np.ndarray,
    spacing: Optional[Tuple[float, float, float]] = None,
    threshold: float = DEFAULT_CAM_THRESHOLD,
    print_output: bool = False,
) -> Tuple[np.ndarray, CAMVolumeResult]:
    """
    Quick function to get 3D tumor mask from volume.

    Args:
        volume: 3D MRI volume
        spacing: Voxel spacing
        threshold: CAM threshold
        print_output: Whether to print progress

    Returns:
        Tuple of (tumor_mask_3d, CAMVolumeResult)
    """
    result = compute_cam_volume(
        volume,
        spacing=spacing,
        threshold=threshold,
        print_output=print_output,
    )
    return result.tumor_mask_3d, result


# =============================================================================
# DEMO
# =============================================================================

if __name__ == "__main__":
    print("CAM Volume Demo")
    print("=" * 40)

    # Create synthetic MRI volume
    print("\nCreating synthetic MRI volume...")
    volume = np.random.rand(32, 64, 64).astype(np.float32) * 0.3

    # Add a "tumor" region with higher intensity
    z, y, x = np.ogrid[:32, :64, :64]
    tumor = ((z - 16) ** 2 / 64 + (y - 32) ** 2 / 256 + (x - 32) ** 2 / 256) < 1
    volume[tumor] += 0.5 + np.random.rand(*volume[tumor].shape) * 0.2

    print(f"Volume shape: {volume.shape}")

    # Test with known spacing
    print("\n--- Test with known spacing ---")
    result_with_spacing = compute_cam_volume(
        volume,
        spacing=(2.0, 1.0, 1.0),  # 2mm slice thickness, 1mm in-plane
        threshold=0.5,
        print_output=True,
    )

    # Test with unknown spacing
    print("\n--- Test with unknown spacing ---")
    result_no_spacing = compute_cam_volume(
        volume,
        spacing=None,
        threshold=0.5,
        print_output=True,
    )

    print("\nDemo complete!")
