"""
Relative Tumor Burden Metric

Computes a relative (unitless) tumor burden metric by summing tumor mask pixels
across all slices. This metric is useful for longitudinal comparison even when
absolute volume (in mm³) cannot be computed due to unknown voxel spacing.

IMPORTANT: This is a RELATIVE metric - it depends on image resolution and
cannot be compared across different scanners or acquisition protocols.
Only use for comparing scans from the same patient with similar acquisition.
"""

import numpy as np
from typing import Dict, Optional, Tuple, List
from dataclasses import dataclass


@dataclass
class RelativeTumorBurden:
    """
    Relative tumor burden metrics.

    All values are RELATIVE (unitless) and should only be compared
    between scans with the same acquisition parameters.
    """
    # Core metric: sum of tumor mask pixels across all slices
    relative_tumor_burden: int

    # Per-slice breakdown
    slices_with_tumor: int
    total_slices: int
    tumor_pixels_per_slice: List[int]

    # Normalized versions (0-1 range)
    relative_burden_normalized: float  # burden / total_image_pixels

    # For comparison
    baseline_burden: Optional[int] = None
    delta_absolute: Optional[int] = None
    delta_percent: Optional[float] = None

    def to_dict(self) -> Dict:
        """Convert to dictionary for JSON serialization."""
        result = {
            'relative_tumor_burden': self.relative_tumor_burden,
            'relative_burden_normalized': round(self.relative_burden_normalized, 6),
            'slices_with_tumor': self.slices_with_tumor,
            'total_slices': self.total_slices,
            'label': 'relative (unitless)',
            'warning': 'Only compare scans with same acquisition parameters'
        }

        if self.baseline_burden is not None:
            result['baseline_comparison'] = {
                'baseline_relative_burden': self.baseline_burden,
                'delta_absolute': self.delta_absolute,
                'delta_percent': round(self.delta_percent, 2) if self.delta_percent is not None else None,
                'change_direction': self._get_change_direction()
            }

        return result

    def _get_change_direction(self) -> str:
        """Get human-readable change direction."""
        if self.delta_percent is None:
            return 'unknown'
        if self.delta_percent > 5:
            return 'increased'
        elif self.delta_percent < -5:
            return 'decreased'
        else:
            return 'stable'


def compute_relative_tumor_burden(
    tumor_mask: np.ndarray,
    baseline_burden: Optional[int] = None
) -> RelativeTumorBurden:
    """
    Compute relative tumor burden from a tumor mask.

    Args:
        tumor_mask: Binary tumor mask, can be:
            - 2D: (H, W) - single slice
            - 3D: (slices, H, W) or (H, W, slices)
        baseline_burden: Optional baseline relative_tumor_burden for comparison

    Returns:
        RelativeTumorBurden with computed metrics
    """
    # Ensure binary mask
    mask = (tumor_mask > 0).astype(np.uint8)

    # Handle 2D vs 3D
    if mask.ndim == 2:
        # Single slice - wrap in 3D
        mask = mask[np.newaxis, :, :]

    # Assume (slices, H, W) format
    # If third dimension is small, it's likely (H, W, slices)
    if mask.shape[2] < mask.shape[0] and mask.shape[2] < mask.shape[1]:
        # Transpose to (slices, H, W)
        mask = np.transpose(mask, (2, 0, 1))

    num_slices = mask.shape[0]
    total_pixels = mask.size

    # Compute per-slice tumor pixels
    tumor_pixels_per_slice = []
    for i in range(num_slices):
        slice_tumor_pixels = int(np.sum(mask[i]))
        tumor_pixels_per_slice.append(slice_tumor_pixels)

    # Core metric: sum of all tumor pixels
    relative_tumor_burden = sum(tumor_pixels_per_slice)

    # Count slices with tumor
    slices_with_tumor = sum(1 for p in tumor_pixels_per_slice if p > 0)

    # Normalized burden (0-1)
    relative_burden_normalized = relative_tumor_burden / total_pixels if total_pixels > 0 else 0.0

    # Baseline comparison
    delta_absolute = None
    delta_percent = None
    if baseline_burden is not None and baseline_burden > 0:
        delta_absolute = relative_tumor_burden - baseline_burden
        delta_percent = (delta_absolute / baseline_burden) * 100

    return RelativeTumorBurden(
        relative_tumor_burden=relative_tumor_burden,
        slices_with_tumor=slices_with_tumor,
        total_slices=num_slices,
        tumor_pixels_per_slice=tumor_pixels_per_slice,
        relative_burden_normalized=relative_burden_normalized,
        baseline_burden=baseline_burden,
        delta_absolute=delta_absolute,
        delta_percent=delta_percent
    )


def compute_burden_from_cam(
    cam_volume: np.ndarray,
    threshold: float = 0.5,
    baseline_burden: Optional[int] = None
) -> RelativeTumorBurden:
    """
    Compute relative tumor burden from a CAM volume.

    Args:
        cam_volume: CAM heatmap volume (slices, H, W) with values 0-1
        threshold: Threshold to convert CAM to binary mask
        baseline_burden: Optional baseline for comparison

    Returns:
        RelativeTumorBurden
    """
    # Threshold to create binary mask
    tumor_mask = (cam_volume >= threshold).astype(np.uint8)
    return compute_relative_tumor_burden(tumor_mask, baseline_burden)


def get_burden_summary(burden: RelativeTumorBurden) -> str:
    """Get a human-readable summary of the tumor burden."""
    lines = [
        f"Relative Tumor Burden: {burden.relative_tumor_burden:,} pixels (RELATIVE)",
        f"  Normalized: {burden.relative_burden_normalized:.4%}",
        f"  Slices with tumor: {burden.slices_with_tumor}/{burden.total_slices}"
    ]

    if burden.baseline_burden is not None:
        lines.append(f"  Baseline burden: {burden.baseline_burden:,} pixels")
        lines.append(f"  Delta vs baseline: {burden.delta_absolute:+,} pixels ({burden.delta_percent:+.1f}%)")
        lines.append(f"  Change: {burden._get_change_direction()}")

    return "\n".join(lines)
