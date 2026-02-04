#!/usr/bin/env python3
"""
Quantitative Geometry Metrics for 3D Tumor Masks

Phase 2, Commit 3: Provides objective metrics to quantify reconstruction quality.

Metrics computed:
1. Dice coefficient - overlap between two masks
2. Z-asymmetry - upper vs lower extent ratio
3. Surface area - from marching cubes mesh
4. Compactness - sphere-likeness (dimensionless)
5. Surface roughness - Laplacian-based smoothness proxy

All metrics are deterministic and CPU-friendly (no PyVista required).

Author: AutoScanAI Team
"""

import numpy as np
from typing import Dict, Optional, Tuple
from collections import defaultdict


def dice_coefficient(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """
    Compute Dice coefficient between two binary masks.

    Dice = 2 * |A ∩ B| / (|A| + |B|)

    Args:
        mask_a: First binary mask
        mask_b: Second binary mask

    Returns:
        Dice coefficient in [0, 1]. 1.0 = identical, 0.0 = no overlap.
    """
    mask_a = mask_a.astype(bool)
    mask_b = mask_b.astype(bool)

    intersection = (mask_a & mask_b).sum()
    total = mask_a.sum() + mask_b.sum()

    if total == 0:
        return 1.0  # Both empty = identical

    return float(2 * intersection / total)


def compute_z_asymmetry(mask_3d: np.ndarray) -> float:
    """
    Compute Z-axis asymmetry of the tumor mask.

    Finds z_center (mean z-index of tumor voxels), then:
    - upper = max_z - z_center
    - lower = z_center - min_z
    - asymmetry = (upper + eps) / (lower + eps)

    For symmetric tumors, ratio ≈ 1.0.
    Ratio > 1 means more extent toward high z, < 1 means more toward low z.

    Args:
        mask_3d: 3D boolean mask (H, W, D)

    Returns:
        Z-asymmetry ratio. Returns 1.0 for empty masks.
    """
    eps = 1e-6

    if not mask_3d.any():
        return 1.0

    # Get z-coordinates of all tumor voxels
    z_coords = np.where(mask_3d)[2]  # Third axis is z

    if len(z_coords) == 0:
        return 1.0

    z_center = float(z_coords.mean())
    z_min = float(z_coords.min())
    z_max = float(z_coords.max())

    upper = z_max - z_center
    lower = z_center - z_min

    asymmetry = (upper + eps) / (lower + eps)

    return float(asymmetry)


def compute_surface_area(
    mask_3d: np.ndarray,
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)
) -> float:
    """
    Compute surface area of the mask using marching cubes.

    Uses skimage.measure.marching_cubes to extract a mesh, then
    computes the total triangle surface area.

    Args:
        mask_3d: 3D boolean mask (H, W, D)
        spacing: Voxel spacing (dy, dx, dz) in physical units

    Returns:
        Surface area in squared physical units. Returns 0.0 for empty masks.
    """
    if not mask_3d.any():
        return 0.0

    try:
        from skimage.measure import marching_cubes
    except ImportError:
        return 0.0

    # Convert to float for marching cubes
    volume = mask_3d.astype(np.float32)

    try:
        verts, faces, _, _ = marching_cubes(volume, level=0.5, spacing=spacing)
    except (ValueError, RuntimeError):
        # marching_cubes can fail for very small or degenerate volumes
        return 0.0

    if len(faces) == 0:
        return 0.0

    # Compute triangle areas
    # faces is (N, 3) array of vertex indices
    # verts is (M, 3) array of vertex positions
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]

    # Cross product gives 2x triangle area
    cross = np.cross(v1 - v0, v2 - v0)
    triangle_areas = 0.5 * np.linalg.norm(cross, axis=1)

    return float(triangle_areas.sum())


def compute_compactness(
    mask_3d: np.ndarray,
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)
) -> float:
    """
    Compute compactness (sphericity) of the mask.

    Compactness = (36 * pi * V^2) / (SA^3)

    For a perfect sphere, compactness = 1.0.
    For irregular shapes, compactness < 1.0.

    Args:
        mask_3d: 3D boolean mask (H, W, D)
        spacing: Voxel spacing (dy, dx, dz) in physical units

    Returns:
        Compactness in [0, 1]. Returns 0.0 for empty masks or SA=0.
    """
    if not mask_3d.any():
        return 0.0

    # Compute volume
    voxel_volume = spacing[0] * spacing[1] * spacing[2]
    volume = float(mask_3d.sum()) * voxel_volume

    # Compute surface area
    surface_area = compute_surface_area(mask_3d, spacing)

    if surface_area == 0.0 or volume == 0.0:
        return 0.0

    # Compactness formula
    compactness = (36.0 * np.pi * volume ** 2) / (surface_area ** 3)

    # Clamp to [0, 1] in case of numerical issues
    return float(np.clip(compactness, 0.0, 1.0))


def compute_surface_roughness(
    mask_3d: np.ndarray,
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)
) -> float:
    """
    Compute surface roughness using surface area to volume ratio.

    Roughness = SA / V^(2/3)

    This is the inverse of compactness (sphericity). Jagged shapes have
    higher surface area for a given volume, so higher SA/V^(2/3) ratio.
    Gaussian smoothing reduces surface complexity, lowering this ratio.

    For a sphere: SA/V^(2/3) = (4*pi*r^2) / ((4/3*pi*r^3)^(2/3)) ≈ 4.84
    Jagged shapes will have higher values due to more surface area.

    Args:
        mask_3d: 3D boolean mask (H, W, D)
        spacing: Voxel spacing (dy, dx, dz) in physical units

    Returns:
        Surface roughness (SA/V^(2/3)). Returns 0.0 for empty masks.
    """
    if not mask_3d.any():
        return 0.0

    # Compute volume
    voxel_volume = spacing[0] * spacing[1] * spacing[2]
    volume = float(mask_3d.sum()) * voxel_volume

    if volume == 0:
        return 0.0

    # Compute surface area
    surface_area = compute_surface_area(mask_3d, spacing)

    if surface_area == 0:
        return 0.0

    # Roughness = SA / V^(2/3)
    # Higher for jagged shapes, lower for smooth/compact shapes
    roughness = surface_area / (volume ** (2.0 / 3.0))

    return float(roughness)


def compute_all_metrics(
    mask_3d: np.ndarray,
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    reference_mask_3d: Optional[np.ndarray] = None
) -> Dict[str, float]:
    """
    Compute all geometry metrics for a 3D mask.

    Args:
        mask_3d: 3D boolean mask (H, W, D)
        spacing: Voxel spacing (dy, dx, dz) in physical units
        reference_mask_3d: Optional reference mask for Dice computation

    Returns:
        Dictionary with all metrics:
        - volume_voxels: Number of voxels in mask
        - volume_mm3: Volume in cubic physical units
        - surface_area_mm2: Surface area in squared physical units
        - compactness: Sphericity [0, 1]
        - z_asymmetry: Upper/lower extent ratio
        - roughness: Mean Laplacian norm
        - dice_vs_reference: Dice with reference (1.0 if no reference)
    """
    mask_3d = mask_3d.astype(bool)

    voxel_volume = spacing[0] * spacing[1] * spacing[2]
    volume_voxels = float(mask_3d.sum())
    volume_mm3 = volume_voxels * voxel_volume

    surface_area = compute_surface_area(mask_3d, spacing)
    compactness = compute_compactness(mask_3d, spacing)
    z_asymmetry = compute_z_asymmetry(mask_3d)
    roughness = compute_surface_roughness(mask_3d, spacing)

    if reference_mask_3d is not None:
        dice_vs_ref = dice_coefficient(mask_3d, reference_mask_3d)
    else:
        dice_vs_ref = 1.0

    return {
        "volume_voxels": volume_voxels,
        "volume_mm3": volume_mm3,
        "surface_area_mm2": surface_area,
        "compactness": compactness,
        "z_asymmetry": z_asymmetry,
        "roughness": roughness,
        "dice_vs_reference": dice_vs_ref
    }


def print_metrics_summary(metrics: Dict[str, float], prefix: str = "") -> None:
    """
    Print a concise summary of geometry metrics.

    Args:
        metrics: Dictionary of metrics from compute_all_metrics
        prefix: Optional prefix for each line
    """
    print(f"{prefix}Geometry Metrics:")
    print(f"{prefix}  Volume: {metrics['volume_voxels']:.0f} voxels ({metrics['volume_mm3']:.2f} mm³)")
    print(f"{prefix}  Surface Area: {metrics['surface_area_mm2']:.2f} mm²")
    print(f"{prefix}  Compactness: {metrics['compactness']:.4f} (1.0 = sphere)")
    print(f"{prefix}  Z-Asymmetry: {metrics['z_asymmetry']:.4f} (1.0 = symmetric)")
    print(f"{prefix}  Roughness: {metrics['roughness']:.4f}")
    if 'dice_stability' in metrics:
        print(f"{prefix}  Dice Stability: {metrics['dice_stability']:.6f} (1.0 = deterministic)")


def tumor_irregularity_score(
    mask_3d: np.ndarray,
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)
) -> float:
    """
    Compute a single irregularity score for a 3D tumor mask.

    This metric quantifies how far a 3D shape deviates from an ideal ellipsoid.
    The score combines:
    1. Compactness deviation (1 - compactness): how non-spherical the shape is
    2. Normalized roughness: surface complexity relative to a sphere

    For a perfect sphere/ellipsoid:
        - compactness ≈ 1.0, roughness ≈ 4.84
        - irregularity score ≈ 0.0

    For irregular shapes:
        - compactness < 1.0, roughness > 4.84
        - irregularity score > 0.0 (higher = more irregular)

    The score is deterministic and fast to compute.

    Args:
        mask_3d: 3D boolean mask (H, W, D)
        spacing: Voxel spacing (dy, dx, dz) in physical units

    Returns:
        Irregularity score in [0, ~2]. Higher values indicate more
        deviation from an ellipsoidal shape.
        Returns 0.0 for empty masks.
    """
    if not mask_3d.any():
        return 0.0

    # Compute base metrics
    compactness = compute_compactness(mask_3d, spacing)
    roughness = compute_surface_roughness(mask_3d, spacing)

    # Component 1: Compactness deviation (1.0 for sphere -> 0.0 deviation)
    # Range: [0, 1], higher = less compact = more irregular
    compactness_deviation = 1.0 - compactness

    # Component 2: Normalized roughness above sphere baseline
    # For a sphere, roughness ≈ 4.836 (36*pi)^(1/3)
    # We normalize so that sphere baseline = 0
    SPHERE_ROUGHNESS = 4.836
    roughness_excess = max(0.0, (roughness - SPHERE_ROUGHNESS) / SPHERE_ROUGHNESS)

    # Combine components with equal weight
    # Final score: 0.0 for perfect sphere, higher for irregular shapes
    irregularity = compactness_deviation + roughness_excess

    return float(irregularity)
