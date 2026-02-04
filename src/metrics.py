#!/usr/bin/env python3
"""
Centralized Metrics Computation Module
======================================

Provides consistent metrics computation for 2D and 3D tumor masks.
Replaces scattered inline computations across the codebase.

Usage:
    from metrics import compute_2d_metrics, compute_3d_metrics

    # 2D metrics
    metrics_2d = compute_2d_metrics(mask_2d, brain_mask=brain_mask)

    # 3D metrics
    metrics_3d = compute_3d_metrics(mask_3d, spacing=(1.0, 1.0, 1.0))

Author: AutoScanAI Team
Date: January 2025
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Tuple, List, Dict, Any, Union

try:
    from scipy import ndimage
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

try:
    from skimage.measure import label, regionprops
    HAS_SKIMAGE = True
except ImportError:
    HAS_SKIMAGE = False


# =============================================================================
# DATACLASSES FOR METRICS RESULTS
# =============================================================================

@dataclass
class Metrics2D:
    """
    Container for 2D mask metrics.

    Invariants:
        - If mask is empty (mask_sum == 0): area_px=0, centroid=None, component_count=0
        - If brain_mask is empty: tumor_ratio=None, coverage_percent=None
        - component_count and largest_component_area only computed when mask_sum > 0
    """
    # Basic area metrics
    area_px: int = 0
    total_pixels: int = 0
    area_ratio: Optional[float] = None  # None if total_pixels == 0

    # Tumor/brain ratio
    brain_area_px: Optional[int] = None
    tumor_ratio: Optional[float] = None  # None if brain empty or mask empty
    coverage_percent: Optional[float] = None  # None if brain empty or mask empty

    # Centroid (None if mask empty)
    centroid: Optional[Tuple[float, float]] = None  # (y, x) in pixel coordinates

    # Connected components (only computed when mask non-empty)
    component_count: int = 0
    largest_component_area: int = 0
    component_areas: List[int] = field(default_factory=list)

    # Bounding box (None if mask empty)
    bbox: Optional[Tuple[int, int, int, int]] = None  # (min_y, min_x, max_y, max_x)
    width_px: int = 0
    height_px: int = 0

    # Intensity stats (if CAM/intensity image provided)
    mean_intensity: Optional[float] = None
    max_intensity: Optional[float] = None

    # Entropy (Shannon entropy of mask distribution)
    entropy: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            'area_px': self.area_px,
            'total_pixels': self.total_pixels,
            'area_ratio': self.area_ratio,
            'brain_area_px': self.brain_area_px,
            'tumor_ratio': self.tumor_ratio,
            'coverage_percent': self.coverage_percent,
            'centroid': self.centroid,
            'component_count': self.component_count,
            'largest_component_area': self.largest_component_area,
            'component_areas': self.component_areas,
            'bbox': self.bbox,
            'width_px': self.width_px,
            'height_px': self.height_px,
            'mean_intensity': self.mean_intensity,
            'max_intensity': self.max_intensity,
            'entropy': self.entropy,
        }


@dataclass
class Metrics3D:
    """
    Container for 3D mask metrics.

    Invariants:
        - If mask is empty (voxel_count == 0): all metrics are 0 or None
        - If spacing is None: mm-based metrics are None
        - component_count only computed when voxel_count > 0
    """
    # Voxel-based metrics
    voxel_count: int = 0
    total_voxels: int = 0
    voxel_ratio: Optional[float] = None  # None if total_voxels == 0

    # Physical metrics (None if spacing unknown)
    volume_mm3: Optional[float] = None
    spacing_mm: Optional[Tuple[float, float, float]] = None  # (z, y, x) or (x, y, z)
    spacing_order: str = "zyx"

    # Brain metrics (if brain_mask provided)
    brain_voxels: Optional[int] = None
    tumor_brain_ratio: Optional[float] = None  # None if brain empty or mask empty

    # Centroid
    centroid_voxels: Optional[Tuple[float, float, float]] = None  # (z, y, x)
    centroid_mm: Optional[Tuple[float, float, float]] = None  # In physical coords

    # Z-extent (slice coverage)
    z_extent_slices: int = 0
    z_extent_mm: Optional[float] = None  # None if spacing unknown
    z_bounds: Optional[Tuple[int, int]] = None  # (z_min, z_max)

    # Bounding box
    bbox: Optional[Tuple[int, int, int, int, int, int]] = None  # (z_min, y_min, x_min, z_max, y_max, x_max)
    dimensions_voxels: Optional[Tuple[int, int, int]] = None  # (z, y, x)
    dimensions_mm: Optional[Tuple[float, float, float]] = None  # (z, y, x) in mm

    # Connected components
    component_count: int = 0
    largest_component_voxels: int = 0
    component_volumes: List[int] = field(default_factory=list)

    # Shape metrics
    volume_efficiency: float = 0.0  # voxel_count / bbox_volume
    surface_area_mm2: Optional[float] = None  # Requires marching cubes
    compactness: Optional[float] = None  # Sphericity metric

    # Intensity stats (if CAM/intensity volume provided)
    mean_intensity: Optional[float] = None
    max_intensity: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            'voxel_count': self.voxel_count,
            'total_voxels': self.total_voxels,
            'voxel_ratio': self.voxel_ratio,
            'volume_mm3': self.volume_mm3,
            'spacing_mm': list(self.spacing_mm) if self.spacing_mm else None,
            'spacing_order': self.spacing_order,
            'brain_voxels': self.brain_voxels,
            'tumor_brain_ratio': self.tumor_brain_ratio,
            'centroid_voxels': self.centroid_voxels,
            'centroid_mm': self.centroid_mm,
            'z_extent_slices': self.z_extent_slices,
            'z_extent_mm': self.z_extent_mm,
            'z_bounds': self.z_bounds,
            'bbox': self.bbox,
            'dimensions_voxels': self.dimensions_voxels,
            'dimensions_mm': self.dimensions_mm,
            'component_count': self.component_count,
            'largest_component_voxels': self.largest_component_voxels,
            'component_volumes': self.component_volumes,
            'volume_efficiency': self.volume_efficiency,
            'surface_area_mm2': self.surface_area_mm2,
            'compactness': self.compactness,
            'mean_intensity': self.mean_intensity,
            'max_intensity': self.max_intensity,
        }


# =============================================================================
# 2D METRICS COMPUTATION
# =============================================================================

def compute_2d_metrics(
    mask: np.ndarray,
    brain_mask: Optional[np.ndarray] = None,
    intensity_image: Optional[np.ndarray] = None,
    compute_components: bool = True,
) -> Metrics2D:
    """
    Compute comprehensive 2D metrics from a binary mask.

    Invariants:
        - If mask_sum == 0: area_px=0, centroid=None, component_count=0, largest_component_area=0
        - If brain_mask is provided but empty: tumor_ratio=None, coverage_percent=None
        - If total_pixels == 0: area_ratio=None
        - Connected components only computed when mask_sum > 0 and compute_components=True

    Args:
        mask: Binary 2D mask (H, W). Values > 0 are considered foreground.
        brain_mask: Optional binary brain mask for tumor/brain ratio.
        intensity_image: Optional intensity image (e.g., CAM) for intensity stats.
        compute_components: Whether to compute connected component analysis.

    Returns:
        Metrics2D with all computed metrics.
    """
    result = Metrics2D()

    # Ensure mask is 2D binary
    if mask.ndim != 2:
        raise ValueError(f"Expected 2D mask, got shape {mask.shape}")

    binary_mask = (mask > 0).astype(np.uint8)
    mask_sum = int(binary_mask.sum())
    total_pixels = int(binary_mask.size)

    result.total_pixels = total_pixels
    result.area_px = mask_sum

    # INVARIANT: If total_pixels == 0, area_ratio is None
    if total_pixels == 0:
        result.area_ratio = None
    else:
        result.area_ratio = mask_sum / total_pixels

    # INVARIANT: If mask is empty, return early with defaults
    if mask_sum == 0:
        result.component_count = 0
        result.largest_component_area = 0
        result.centroid = None
        result.bbox = None
        result.tumor_ratio = None
        result.coverage_percent = None
        return result

    # Compute brain metrics if brain_mask provided
    if brain_mask is not None:
        brain_binary = (brain_mask > 0).astype(np.uint8)
        brain_area = int(brain_binary.sum())
        result.brain_area_px = brain_area

        # INVARIANT: If brain_mask empty, tumor_ratio and coverage_percent are None
        if brain_area == 0:
            result.tumor_ratio = None
            result.coverage_percent = None
        else:
            result.tumor_ratio = mask_sum / brain_area
            result.coverage_percent = round((mask_sum / brain_area) * 100, 2)

    # Compute centroid
    coords = np.where(binary_mask > 0)
    if len(coords[0]) > 0:
        center_y = float(np.mean(coords[0]))
        center_x = float(np.mean(coords[1]))
        result.centroid = (center_y, center_x)

    # Compute bounding box
    y_coords, x_coords = coords
    min_y, max_y = int(y_coords.min()), int(y_coords.max())
    min_x, max_x = int(x_coords.min()), int(x_coords.max())
    result.bbox = (min_y, min_x, max_y + 1, max_x + 1)
    result.height_px = max_y - min_y + 1
    result.width_px = max_x - min_x + 1

    # Compute intensity stats if intensity_image provided
    if intensity_image is not None:
        if intensity_image.shape == mask.shape:
            masked_values = intensity_image[binary_mask > 0]
            if len(masked_values) > 0:
                result.mean_intensity = float(masked_values.mean())
                result.max_intensity = float(masked_values.max())

    # INVARIANT: Connected components only computed when mask_sum > 0
    if compute_components and mask_sum > 0:
        _compute_2d_components(binary_mask, result)

    # Compute entropy
    result.entropy = _compute_entropy_2d(binary_mask)

    return result


def _compute_2d_components(mask: np.ndarray, result: Metrics2D) -> None:
    """Compute connected component metrics for 2D mask."""
    if HAS_SKIMAGE:
        labeled = label(mask)
        regions = regionprops(labeled)
        result.component_count = len(regions)

        if result.component_count > 0:
            areas = [r.area for r in regions]
            result.component_areas = sorted(areas, reverse=True)
            result.largest_component_area = max(areas)
    elif HAS_SCIPY:
        labeled, num_labels = ndimage.label(mask)
        result.component_count = num_labels

        if num_labels > 0:
            areas = []
            for i in range(1, num_labels + 1):
                area = int(np.sum(labeled == i))
                areas.append(area)
            result.component_areas = sorted(areas, reverse=True)
            result.largest_component_area = max(areas)


def _compute_entropy_2d(mask: np.ndarray) -> float:
    """Compute Shannon entropy of mask distribution."""
    flat = mask.flatten().astype(np.float32)
    positive = flat[flat > 0]

    if len(positive) == 0:
        return 0.0

    # Normalize to probability distribution
    total = positive.sum()
    if total == 0:
        return 0.0

    prob = positive / total
    entropy = -np.sum(prob * np.log2(prob + 1e-10))
    return round(float(entropy), 4)


# =============================================================================
# 3D METRICS COMPUTATION
# =============================================================================

def compute_3d_metrics(
    mask: np.ndarray,
    spacing: Optional[Tuple[float, float, float]] = None,
    spacing_order: str = "zyx",
    brain_mask: Optional[np.ndarray] = None,
    intensity_volume: Optional[np.ndarray] = None,
    compute_components: bool = True,
    compute_surface: bool = False,
) -> Metrics3D:
    """
    Compute comprehensive 3D metrics from a binary mask.

    Invariants:
        - If voxel_count == 0: all metrics are 0 or None, component_count=0
        - If spacing is None: mm-based metrics (volume_mm3, dimensions_mm, etc.) are None
        - If brain_mask provided but empty: tumor_brain_ratio=None
        - Connected components only computed when voxel_count > 0 and compute_components=True

    Args:
        mask: Binary 3D mask (Z, Y, X) or (D, H, W). Values > 0 are foreground.
        spacing: Voxel spacing in mm as (z, y, x) or (x, y, z) depending on spacing_order.
        spacing_order: Order of spacing dimensions: "zyx" (default) or "xyz".
        brain_mask: Optional binary brain mask for tumor/brain ratio.
        intensity_volume: Optional intensity volume (e.g., 3D CAM) for intensity stats.
        compute_components: Whether to compute connected component analysis.
        compute_surface: Whether to compute surface area (requires marching cubes).

    Returns:
        Metrics3D with all computed metrics.
    """
    result = Metrics3D()

    # Ensure mask is 3D
    if mask.ndim != 3:
        raise ValueError(f"Expected 3D mask, got shape {mask.shape}")

    binary_mask = (mask > 0).astype(np.uint8)
    voxel_count = int(binary_mask.sum())
    total_voxels = int(binary_mask.size)

    result.voxel_count = voxel_count
    result.total_voxels = total_voxels
    result.spacing_order = spacing_order

    # INVARIANT: If total_voxels == 0, voxel_ratio is None
    if total_voxels == 0:
        result.voxel_ratio = None
    else:
        result.voxel_ratio = voxel_count / total_voxels

    # Store spacing if provided
    if spacing is not None:
        result.spacing_mm = tuple(spacing)

        # Compute volume in mm³
        voxel_volume = float(np.prod(spacing))
        result.volume_mm3 = round(voxel_count * voxel_volume, 3)

    # INVARIANT: If mask is empty, return early with defaults
    if voxel_count == 0:
        result.component_count = 0
        result.largest_component_voxels = 0
        result.centroid_voxels = None
        result.centroid_mm = None
        result.tumor_brain_ratio = None
        result.z_extent_slices = 0
        return result

    # Compute brain metrics if brain_mask provided
    if brain_mask is not None:
        brain_binary = (brain_mask > 0).astype(np.uint8)
        brain_voxels = int(brain_binary.sum())
        result.brain_voxels = brain_voxels

        # INVARIANT: If brain_mask empty, tumor_brain_ratio is None
        if brain_voxels == 0:
            result.tumor_brain_ratio = None
        else:
            result.tumor_brain_ratio = round(voxel_count / brain_voxels, 6)

    # Compute centroid
    coords = np.where(binary_mask > 0)
    if len(coords[0]) > 0:
        center_z = float(np.mean(coords[0]))
        center_y = float(np.mean(coords[1]))
        center_x = float(np.mean(coords[2]))
        result.centroid_voxels = (center_z, center_y, center_x)

        # Centroid in mm
        if spacing is not None:
            if spacing_order == "zyx":
                result.centroid_mm = (
                    round(center_z * spacing[0], 3),
                    round(center_y * spacing[1], 3),
                    round(center_x * spacing[2], 3),
                )
            else:  # xyz
                result.centroid_mm = (
                    round(center_z * spacing[2], 3),
                    round(center_y * spacing[1], 3),
                    round(center_x * spacing[0], 3),
                )

    # Compute bounding box and z-extent
    z_coords, y_coords, x_coords = coords
    z_min, z_max = int(z_coords.min()), int(z_coords.max())
    y_min, y_max = int(y_coords.min()), int(y_coords.max())
    x_min, x_max = int(x_coords.min()), int(x_coords.max())

    result.bbox = (z_min, y_min, x_min, z_max + 1, y_max + 1, x_max + 1)
    result.z_bounds = (z_min, z_max)
    result.z_extent_slices = z_max - z_min + 1

    # Dimensions in voxels
    dim_z = z_max - z_min + 1
    dim_y = y_max - y_min + 1
    dim_x = x_max - x_min + 1
    result.dimensions_voxels = (dim_z, dim_y, dim_x)

    # Dimensions in mm
    if spacing is not None:
        if spacing_order == "zyx":
            result.dimensions_mm = (
                round(dim_z * spacing[0], 3),
                round(dim_y * spacing[1], 3),
                round(dim_x * spacing[2], 3),
            )
            result.z_extent_mm = round(result.z_extent_slices * spacing[0], 3)
        else:  # xyz
            result.dimensions_mm = (
                round(dim_z * spacing[2], 3),
                round(dim_y * spacing[1], 3),
                round(dim_x * spacing[0], 3),
            )
            result.z_extent_mm = round(result.z_extent_slices * spacing[2], 3)

    # Volume efficiency (how much of the bbox is filled)
    bbox_volume = dim_z * dim_y * dim_x
    if bbox_volume > 0:
        result.volume_efficiency = round(voxel_count / bbox_volume, 4)

    # Compute intensity stats if intensity_volume provided
    if intensity_volume is not None:
        if intensity_volume.shape == mask.shape:
            masked_values = intensity_volume[binary_mask > 0]
            if len(masked_values) > 0:
                result.mean_intensity = round(float(masked_values.mean()), 4)
                result.max_intensity = round(float(masked_values.max()), 4)

    # INVARIANT: Connected components only computed when voxel_count > 0
    if compute_components and voxel_count > 0:
        _compute_3d_components(binary_mask, result)

    # Surface area computation (optional, expensive)
    if compute_surface and spacing is not None and voxel_count > 0:
        result.surface_area_mm2 = _compute_surface_area(binary_mask, spacing, spacing_order)
        if result.surface_area_mm2 is not None and result.volume_mm3 is not None:
            result.compactness = _compute_compactness(result.volume_mm3, result.surface_area_mm2)

    return result


def _compute_3d_components(mask: np.ndarray, result: Metrics3D) -> None:
    """Compute connected component metrics for 3D mask."""
    if HAS_SKIMAGE:
        labeled = label(mask)
        regions = regionprops(labeled)
        result.component_count = len(regions)

        if result.component_count > 0:
            volumes = [r.area for r in regions]  # In 3D, area is actually volume in voxels
            result.component_volumes = sorted(volumes, reverse=True)
            result.largest_component_voxels = max(volumes)
    elif HAS_SCIPY:
        labeled, num_labels = ndimage.label(mask)
        result.component_count = num_labels

        if num_labels > 0:
            volumes = []
            for i in range(1, num_labels + 1):
                vol = int(np.sum(labeled == i))
                volumes.append(vol)
            result.component_volumes = sorted(volumes, reverse=True)
            result.largest_component_voxels = max(volumes)


def _compute_surface_area(
    mask: np.ndarray,
    spacing: Tuple[float, float, float],
    spacing_order: str,
) -> Optional[float]:
    """Compute surface area using marching cubes."""
    try:
        from skimage.measure import marching_cubes
    except ImportError:
        return None

    try:
        # Marching cubes expects spacing in (z, y, x) order
        if spacing_order == "xyz":
            mc_spacing = (spacing[2], spacing[1], spacing[0])
        else:
            mc_spacing = spacing

        verts, faces, _, _ = marching_cubes(mask, level=0.5, spacing=mc_spacing)

        # Compute surface area from mesh
        v0 = verts[faces[:, 0]]
        v1 = verts[faces[:, 1]]
        v2 = verts[faces[:, 2]]
        cross = np.cross(v1 - v0, v2 - v0)
        area = 0.5 * np.sum(np.linalg.norm(cross, axis=1))
        return round(float(area), 3)
    except Exception:
        return None


def _compute_compactness(volume_mm3: float, surface_area_mm2: float) -> Optional[float]:
    """Compute compactness (sphericity) from volume and surface area."""
    if surface_area_mm2 <= 0:
        return None

    # Compactness = (36 * pi * V^2) / S^3
    # For a perfect sphere, compactness = 1
    pi = 3.14159265359
    compactness = (36 * pi * volume_mm3 ** 2) / (surface_area_mm2 ** 3)
    return round(min(compactness, 1.0), 4)  # Cap at 1.0


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def compute_coverage_percent(
    mask: np.ndarray,
    brain_mask: Optional[np.ndarray] = None,
) -> Optional[float]:
    """
    Compute tumor coverage percentage.

    Args:
        mask: Binary mask (2D or 3D)
        brain_mask: Optional brain mask for brain-relative coverage

    Returns:
        Coverage percentage, or None if brain_mask is empty or not provided
    """
    mask_sum = int((mask > 0).sum())

    if mask_sum == 0:
        return 0.0

    if brain_mask is not None:
        brain_sum = int((brain_mask > 0).sum())
        if brain_sum == 0:
            return None
        return round((mask_sum / brain_sum) * 100, 2)
    else:
        total = mask.size
        if total == 0:
            return None
        return round((mask_sum / total) * 100, 2)


def compute_tumor_ratio(
    tumor_mask: np.ndarray,
    brain_mask: np.ndarray,
) -> Optional[float]:
    """
    Compute tumor/brain ratio.

    Args:
        tumor_mask: Binary tumor mask
        brain_mask: Binary brain mask

    Returns:
        Tumor/brain ratio, or None if either mask is empty
    """
    tumor_sum = int((tumor_mask > 0).sum())
    brain_sum = int((brain_mask > 0).sum())

    if tumor_sum == 0:
        return None

    if brain_sum == 0:
        return None

    return round(tumor_sum / brain_sum, 6)


def estimate_volume_from_2d(
    width_mm: float,
    height_mm: float,
    depth_mm: Optional[float] = None,
    method: str = "ellipsoid",
) -> float:
    """
    Estimate 3D volume from 2D measurements using ellipsoid formula.

    Args:
        width_mm: Width in mm
        height_mm: Height in mm
        depth_mm: Depth in mm (if None, estimated as average of width/height)
        method: "ellipsoid" (ABC/2 * 0.52) or "sphere" (4/3 * pi * r^3)

    Returns:
        Estimated volume in mm³
    """
    if depth_mm is None:
        depth_mm = (width_mm + height_mm) / 2

    if method == "ellipsoid":
        # ABC/2 formula (commonly used in radiology)
        return round(width_mm * height_mm * depth_mm * 0.52, 3)
    elif method == "sphere":
        # Equivalent sphere radius
        r = (width_mm * height_mm * depth_mm) ** (1/3) / 2
        return round(4/3 * 3.14159 * r ** 3, 3)
    else:
        raise ValueError(f"Unknown method: {method}")


# =============================================================================
# MODULE EXPORTS
# =============================================================================

__all__ = [
    'Metrics2D',
    'Metrics3D',
    'compute_2d_metrics',
    'compute_3d_metrics',
    'compute_coverage_percent',
    'compute_tumor_ratio',
    'estimate_volume_from_2d',
]
