#!/usr/bin/env python3
"""
Volume Plausibility Checks Module

Validates 3D tumor mask volumes before mesh generation to ensure
anatomically plausible results. Blocks 3D mesh generation if checks fail,
falling back to 2D-only visualization.

Checks performed:
1. Minimum z-extent: Volume must span enough slices
2. Connected component continuity: Main component must be spatially coherent
3. Volume bounds: Total volume must be within anatomical limits

Usage:
    from volume_plausibility import check_volume_plausibility

    result = check_volume_plausibility(
        mask_volume,
        spacing_mm=(1.0, 1.0, 1.0),
        min_z_extent_mm=5.0,
        max_volume_mm3=100000.0
    )

    if result.passed:
        # Proceed with 3D mesh generation
        mesh = generate_mesh(...)
    else:
        # Fall back to 2D visualization
        print(f"3D blocked: {result.summary}")
"""

import logging
from dataclasses import dataclass, field
from typing import Tuple, List, Dict, Any, Optional, Union
import numpy as np

logger = logging.getLogger(__name__)


# Default anatomical bounds for brain tumors
DEFAULT_MIN_Z_EXTENT_MM = 3.0  # Minimum 3mm z-extent
DEFAULT_MIN_VOLUME_MM3 = 10.0  # Minimum 10 mm^3 (tiny lesion threshold)
DEFAULT_MAX_VOLUME_MM3 = 200000.0  # Maximum 200 cm^3 (extreme upper bound)
DEFAULT_MIN_CONTIGUOUS_RATIO = 0.7  # 70% of voxels must be in main component


@dataclass
class PlausibilityCheckResult:
    """Result of a single plausibility check."""
    name: str
    passed: bool
    message: str
    value: Optional[float] = None
    threshold: Optional[float] = None
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class VolumePlausibilityResult:
    """Complete volume plausibility assessment."""
    passed: bool
    allow_3d_mesh: bool
    checks: List[PlausibilityCheckResult]
    summary: str
    recommendation: str
    volume_stats: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            'passed': self.passed,
            'allow_3d_mesh': self.allow_3d_mesh,
            'summary': self.summary,
            'recommendation': self.recommendation,
            'checks': [
                {
                    'name': c.name,
                    'passed': c.passed,
                    'message': c.message,
                    'value': c.value,
                    'threshold': c.threshold,
                    'details': c.details
                }
                for c in self.checks
            ],
            'volume_stats': self.volume_stats
        }

    def get_failed_checks(self) -> List[PlausibilityCheckResult]:
        """Get list of failed checks."""
        return [c for c in self.checks if not c.passed]

    def get_failure_reasons(self) -> List[str]:
        """Get human-readable list of failure reasons."""
        return [c.message for c in self.checks if not c.passed]


def _compute_connected_components_3d(mask: np.ndarray) -> Tuple[np.ndarray, int]:
    """
    Label connected components in 3D binary mask.

    Uses scipy.ndimage.label with 6-connectivity (face-adjacent voxels).

    Args:
        mask: 3D binary array (D, H, W) or (H, W, D)

    Returns:
        Tuple of (labeled array, number of components)
    """
    from scipy.ndimage import label, generate_binary_structure

    # 6-connectivity structure (face-adjacent only)
    struct = generate_binary_structure(3, 1)

    labeled, num_components = label(mask.astype(bool), structure=struct)
    return labeled, num_components


def _get_component_sizes(labeled: np.ndarray, num_components: int) -> List[int]:
    """
    Get sizes of all connected components.

    Args:
        labeled: Labeled array from scipy.ndimage.label
        num_components: Number of components

    Returns:
        List of component sizes (voxel counts), sorted descending
    """
    if num_components == 0:
        return []

    sizes = []
    for i in range(1, num_components + 1):
        size = np.sum(labeled == i)
        sizes.append(size)

    return sorted(sizes, reverse=True)


def check_min_z_extent(
    mask: np.ndarray,
    spacing_mm: Tuple[float, float, float],
    min_z_extent_mm: float = DEFAULT_MIN_Z_EXTENT_MM
) -> PlausibilityCheckResult:
    """
    Check if volume spans minimum z-extent.

    Args:
        mask: 3D binary mask array (D, H, W) where D is z/slice dimension
        spacing_mm: (x, y, z) voxel spacing in mm
        min_z_extent_mm: Minimum required z-extent in mm

    Returns:
        PlausibilityCheckResult
    """
    # Find slices with any mask content
    z_dim = mask.shape[0]
    slices_with_mask = []

    for z in range(z_dim):
        if np.any(mask[z] > 0):
            slices_with_mask.append(z)

    if len(slices_with_mask) == 0:
        return PlausibilityCheckResult(
            name="min_z_extent",
            passed=False,
            message="No mask voxels found in volume",
            value=0.0,
            threshold=min_z_extent_mm,
            details={'slices_with_mask': 0, 'z_dim': z_dim}
        )

    # Calculate z-extent in mm
    z_min = min(slices_with_mask)
    z_max = max(slices_with_mask)
    z_extent_voxels = z_max - z_min + 1
    z_extent_mm = z_extent_voxels * spacing_mm[2]

    passed = z_extent_mm >= min_z_extent_mm

    return PlausibilityCheckResult(
        name="min_z_extent",
        passed=passed,
        message=(
            f"Z-extent {z_extent_mm:.2f} mm is sufficient (>= {min_z_extent_mm:.2f} mm)"
            if passed else
            f"Z-extent {z_extent_mm:.2f} mm is too small (< {min_z_extent_mm:.2f} mm required)"
        ),
        value=z_extent_mm,
        threshold=min_z_extent_mm,
        details={
            'z_min_slice': z_min,
            'z_max_slice': z_max,
            'z_extent_voxels': z_extent_voxels,
            'z_extent_mm': z_extent_mm,
            'slices_with_mask': len(slices_with_mask),
            'total_slices': z_dim
        }
    )


def check_connected_component_continuity(
    mask: np.ndarray,
    min_contiguous_ratio: float = DEFAULT_MIN_CONTIGUOUS_RATIO
) -> PlausibilityCheckResult:
    """
    Check if the volume has proper connected component continuity.

    The main connected component should contain at least min_contiguous_ratio
    of all mask voxels. This prevents meshes from fragmented/scattered voxels.

    Args:
        mask: 3D binary mask array
        min_contiguous_ratio: Minimum fraction of voxels in main component

    Returns:
        PlausibilityCheckResult
    """
    total_voxels = np.sum(mask > 0)

    if total_voxels == 0:
        return PlausibilityCheckResult(
            name="connected_component_continuity",
            passed=False,
            message="No mask voxels found",
            value=0.0,
            threshold=min_contiguous_ratio,
            details={'total_voxels': 0, 'num_components': 0}
        )

    labeled, num_components = _compute_connected_components_3d(mask)
    component_sizes = _get_component_sizes(labeled, num_components)

    if num_components == 0:
        return PlausibilityCheckResult(
            name="connected_component_continuity",
            passed=False,
            message="No connected components found",
            value=0.0,
            threshold=min_contiguous_ratio,
            details={'total_voxels': int(total_voxels), 'num_components': 0}
        )

    # Largest component ratio
    main_component_size = component_sizes[0]
    contiguous_ratio = main_component_size / total_voxels

    passed = contiguous_ratio >= min_contiguous_ratio

    return PlausibilityCheckResult(
        name="connected_component_continuity",
        passed=passed,
        message=(
            f"Main component contains {contiguous_ratio:.1%} of voxels (>= {min_contiguous_ratio:.1%})"
            if passed else
            f"Volume is fragmented: main component has only {contiguous_ratio:.1%} of voxels "
            f"(< {min_contiguous_ratio:.1%} required)"
        ),
        value=contiguous_ratio,
        threshold=min_contiguous_ratio,
        details={
            'total_voxels': int(total_voxels),
            'num_components': num_components,
            'main_component_size': int(main_component_size),
            'contiguous_ratio': contiguous_ratio,
            'component_sizes': [int(s) for s in component_sizes[:5]]  # Top 5
        }
    )


def check_volume_bounds(
    mask: np.ndarray,
    spacing_mm: Tuple[float, float, float],
    min_volume_mm3: float = DEFAULT_MIN_VOLUME_MM3,
    max_volume_mm3: float = DEFAULT_MAX_VOLUME_MM3
) -> PlausibilityCheckResult:
    """
    Check if total volume is within anatomical bounds.

    Args:
        mask: 3D binary mask array
        spacing_mm: (x, y, z) voxel spacing in mm
        min_volume_mm3: Minimum valid volume in mm^3
        max_volume_mm3: Maximum valid volume in mm^3

    Returns:
        PlausibilityCheckResult
    """
    total_voxels = np.sum(mask > 0)
    voxel_volume_mm3 = spacing_mm[0] * spacing_mm[1] * spacing_mm[2]
    volume_mm3 = total_voxels * voxel_volume_mm3

    # Check bounds
    too_small = volume_mm3 < min_volume_mm3
    too_large = volume_mm3 > max_volume_mm3
    passed = not too_small and not too_large

    if passed:
        message = f"Volume {volume_mm3:.2f} mm^3 is within bounds [{min_volume_mm3:.2f}, {max_volume_mm3:.2f}]"
    elif too_small:
        message = f"Volume {volume_mm3:.2f} mm^3 is too small (< {min_volume_mm3:.2f} mm^3 minimum)"
    else:
        message = f"Volume {volume_mm3:.2f} mm^3 exceeds maximum ({max_volume_mm3:.2f} mm^3)"

    return PlausibilityCheckResult(
        name="volume_bounds",
        passed=passed,
        message=message,
        value=volume_mm3,
        threshold=max_volume_mm3 if too_large else min_volume_mm3,
        details={
            'total_voxels': int(total_voxels),
            'voxel_volume_mm3': voxel_volume_mm3,
            'volume_mm3': volume_mm3,
            'volume_cm3': volume_mm3 / 1000.0,
            'min_volume_mm3': min_volume_mm3,
            'max_volume_mm3': max_volume_mm3,
            'too_small': too_small,
            'too_large': too_large
        }
    )


def check_volume_plausibility(
    mask: np.ndarray,
    spacing_mm: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    min_z_extent_mm: float = DEFAULT_MIN_Z_EXTENT_MM,
    min_volume_mm3: float = DEFAULT_MIN_VOLUME_MM3,
    max_volume_mm3: float = DEFAULT_MAX_VOLUME_MM3,
    min_contiguous_ratio: float = DEFAULT_MIN_CONTIGUOUS_RATIO,
    strict_mode: bool = True
) -> VolumePlausibilityResult:
    """
    Run all plausibility checks on a 3D mask volume.

    Determines whether the volume is suitable for 3D mesh generation.
    If any check fails, 3D mesh is blocked and 2D-only result is recommended.

    Args:
        mask: 3D binary mask array (D, H, W)
        spacing_mm: (x, y, z) voxel spacing in millimeters
        min_z_extent_mm: Minimum z-extent required for 3D
        min_volume_mm3: Minimum acceptable volume
        max_volume_mm3: Maximum acceptable volume
        min_contiguous_ratio: Minimum fraction in main connected component
        strict_mode: If True, all checks must pass. If False, only critical
                    checks (z-extent, volume bounds) block 3D.

    Returns:
        VolumePlausibilityResult with pass/fail status and recommendations
    """
    logger.info(f"Running volume plausibility checks on shape {mask.shape}, spacing {spacing_mm}")

    checks = []

    # Run all checks
    z_extent_check = check_min_z_extent(mask, spacing_mm, min_z_extent_mm)
    checks.append(z_extent_check)

    component_check = check_connected_component_continuity(mask, min_contiguous_ratio)
    checks.append(component_check)

    volume_check = check_volume_bounds(mask, spacing_mm, min_volume_mm3, max_volume_mm3)
    checks.append(volume_check)

    # Determine overall pass/fail
    failed_checks = [c for c in checks if not c.passed]
    all_passed = len(failed_checks) == 0

    # In non-strict mode, only z-extent and volume bounds are critical
    if strict_mode:
        allow_3d = all_passed
    else:
        critical_checks = ['min_z_extent', 'volume_bounds']
        critical_failures = [c for c in failed_checks if c.name in critical_checks]
        allow_3d = len(critical_failures) == 0

    # Build summary and recommendation
    if all_passed:
        summary = "All plausibility checks passed"
        recommendation = "3D mesh generation is recommended"
    elif allow_3d:
        warning_names = [c.name for c in failed_checks]
        summary = f"Passed with warnings: {', '.join(warning_names)}"
        recommendation = "3D mesh generation allowed with caution"
    else:
        failure_names = [c.name for c in failed_checks]
        summary = f"Failed checks: {', '.join(failure_names)}"
        recommendation = "Block 3D mesh generation, return 2D-only result"

    # Collect volume statistics
    total_voxels = int(np.sum(mask > 0))
    voxel_volume = spacing_mm[0] * spacing_mm[1] * spacing_mm[2]

    volume_stats = {
        'shape': list(mask.shape),
        'spacing_mm': list(spacing_mm),
        'total_voxels': total_voxels,
        'voxel_volume_mm3': voxel_volume,
        'total_volume_mm3': total_voxels * voxel_volume,
        'total_volume_cm3': (total_voxels * voxel_volume) / 1000.0
    }

    result = VolumePlausibilityResult(
        passed=all_passed,
        allow_3d_mesh=allow_3d,
        checks=checks,
        summary=summary,
        recommendation=recommendation,
        volume_stats=volume_stats
    )

    logger.info(f"Plausibility result: passed={all_passed}, allow_3d={allow_3d}, summary='{summary}'")

    return result


def get_2d_only_result(
    mask: np.ndarray,
    plausibility_result: VolumePlausibilityResult,
    slices_to_include: Optional[List[int]] = None
) -> Dict[str, Any]:
    """
    Generate 2D-only result when 3D mesh is blocked.

    Args:
        mask: 3D mask array
        plausibility_result: Result from check_volume_plausibility
        slices_to_include: Optional list of slice indices to include

    Returns:
        Dictionary with 2D visualization data
    """
    # Find slices with mask content
    slices_with_content = []
    for z in range(mask.shape[0]):
        if np.any(mask[z] > 0):
            pixel_count = int(np.sum(mask[z] > 0))
            slices_with_content.append({
                'index': z,
                'pixel_count': pixel_count
            })

    # Select slices to return (all with content, or specified subset)
    if slices_to_include is not None:
        selected_slices = [s for s in slices_with_content if s['index'] in slices_to_include]
    else:
        selected_slices = slices_with_content

    return {
        'mode': '2d_only',
        'reason': plausibility_result.summary,
        'failure_details': plausibility_result.get_failure_reasons(),
        'recommendation': plausibility_result.recommendation,
        'slices_with_content': selected_slices,
        'total_slices': mask.shape[0],
        'volume_stats': plausibility_result.volume_stats,
        'mesh_blocked': True,
        'mesh_data': None
    }


def validate_and_decide(
    mask: np.ndarray,
    spacing_mm: Tuple[float, float, float],
    min_z_extent_mm: float = DEFAULT_MIN_Z_EXTENT_MM,
    min_volume_mm3: float = DEFAULT_MIN_VOLUME_MM3,
    max_volume_mm3: float = DEFAULT_MAX_VOLUME_MM3,
    min_contiguous_ratio: float = DEFAULT_MIN_CONTIGUOUS_RATIO
) -> Tuple[bool, VolumePlausibilityResult, Optional[Dict[str, Any]]]:
    """
    Convenience function to validate volume and return decision.

    This is the main entry point for pipeline integration.

    Args:
        mask: 3D binary mask array
        spacing_mm: Voxel spacing in mm
        min_z_extent_mm: Minimum z-extent for 3D
        min_volume_mm3: Minimum volume threshold
        max_volume_mm3: Maximum volume threshold
        min_contiguous_ratio: Minimum contiguity ratio

    Returns:
        Tuple of:
        - allow_3d: Boolean indicating if 3D mesh generation should proceed
        - result: Full VolumePlausibilityResult
        - fallback_2d: If 3D blocked, contains 2D-only result data; else None
    """
    result = check_volume_plausibility(
        mask=mask,
        spacing_mm=spacing_mm,
        min_z_extent_mm=min_z_extent_mm,
        min_volume_mm3=min_volume_mm3,
        max_volume_mm3=max_volume_mm3,
        min_contiguous_ratio=min_contiguous_ratio,
        strict_mode=True
    )

    if result.allow_3d_mesh:
        return True, result, None
    else:
        fallback = get_2d_only_result(mask, result)
        return False, result, fallback


def print_plausibility_report(result: VolumePlausibilityResult, prefix: str = "") -> None:
    """
    Print human-readable plausibility report.

    Args:
        result: VolumePlausibilityResult from check_volume_plausibility
        prefix: Optional prefix for each line
    """
    status = "PASSED" if result.passed else "FAILED"
    mesh_status = "ALLOWED" if result.allow_3d_mesh else "BLOCKED"

    print(f"{prefix}{'='*60}")
    print(f"{prefix}VOLUME PLAUSIBILITY REPORT")
    print(f"{prefix}{'='*60}")
    print(f"{prefix}Overall Status: {status}")
    print(f"{prefix}3D Mesh: {mesh_status}")
    print(f"{prefix}Summary: {result.summary}")
    print(f"{prefix}")
    print(f"{prefix}--- Individual Checks ---")

    for check in result.checks:
        status_icon = "[PASS]" if check.passed else "[FAIL]"
        print(f"{prefix}  {status_icon} {check.name}")
        print(f"{prefix}         {check.message}")
        if check.value is not None:
            print(f"{prefix}         Value: {check.value:.2f}, Threshold: {check.threshold:.2f}")

    print(f"{prefix}")
    print(f"{prefix}--- Volume Statistics ---")
    stats = result.volume_stats
    print(f"{prefix}  Shape: {stats.get('shape', 'N/A')}")
    print(f"{prefix}  Spacing: {stats.get('spacing_mm', 'N/A')} mm")
    print(f"{prefix}  Total voxels: {stats.get('total_voxels', 0):,}")
    print(f"{prefix}  Volume: {stats.get('total_volume_mm3', 0):.2f} mm^3 ({stats.get('total_volume_cm3', 0):.3f} cm^3)")

    print(f"{prefix}")
    print(f"{prefix}--- Recommendation ---")
    print(f"{prefix}  {result.recommendation}")
    print(f"{prefix}{'='*60}")


if __name__ == '__main__':
    # Test volume plausibility checks
    print("Testing volume plausibility checks...\n")

    # Test 1: Valid volume (should pass all checks)
    print("=" * 60)
    print("TEST 1: Valid ellipsoid tumor volume")
    print("=" * 60)
    volume_valid = np.zeros((32, 64, 64), dtype=np.uint8)
    for z in range(8, 24):
        z_rel = (z - 16) / 8.0
        radius = int(20 * np.sqrt(max(0, 1 - z_rel**2)))
        if radius > 0:
            y, x = np.ogrid[:64, :64]
            mask = ((x - 32)**2 + (y - 32)**2) <= radius**2
            volume_valid[z, mask] = 1

    result1 = check_volume_plausibility(
        volume_valid,
        spacing_mm=(1.0, 1.0, 2.0),
        min_z_extent_mm=5.0
    )
    print_plausibility_report(result1)

    # Test 2: Too thin in z (should fail z-extent check)
    print("\n" + "=" * 60)
    print("TEST 2: Too thin volume (only 2 slices)")
    print("=" * 60)
    volume_thin = np.zeros((32, 64, 64), dtype=np.uint8)
    volume_thin[15:17, 20:44, 20:44] = 1  # Only 2 slices

    result2 = check_volume_plausibility(
        volume_thin,
        spacing_mm=(1.0, 1.0, 1.0),
        min_z_extent_mm=5.0
    )
    print_plausibility_report(result2)

    # Test 3: Fragmented volume (should fail continuity check)
    print("\n" + "=" * 60)
    print("TEST 3: Fragmented volume (multiple disconnected components)")
    print("=" * 60)
    volume_fragmented = np.zeros((32, 64, 64), dtype=np.uint8)
    # Component 1
    volume_fragmented[10:15, 10:20, 10:20] = 1
    # Component 2 (disconnected)
    volume_fragmented[10:15, 40:50, 40:50] = 1
    # Component 3 (disconnected)
    volume_fragmented[20:25, 25:35, 25:35] = 1

    result3 = check_volume_plausibility(
        volume_fragmented,
        spacing_mm=(1.0, 1.0, 1.0),
        min_contiguous_ratio=0.7
    )
    print_plausibility_report(result3)

    # Test 4: Volume too large (should fail bounds check)
    print("\n" + "=" * 60)
    print("TEST 4: Volume exceeds maximum bounds")
    print("=" * 60)
    volume_large = np.ones((64, 128, 128), dtype=np.uint8)  # Huge volume

    result4 = check_volume_plausibility(
        volume_large,
        spacing_mm=(1.0, 1.0, 1.0),
        max_volume_mm3=100000.0  # 100 cm^3 max
    )
    print_plausibility_report(result4)

    # Test 5: Using validate_and_decide for pipeline integration
    print("\n" + "=" * 60)
    print("TEST 5: Pipeline integration with validate_and_decide()")
    print("=" * 60)
    allow_3d, result5, fallback = validate_and_decide(
        volume_valid,
        spacing_mm=(1.0, 1.0, 2.0)
    )
    print(f"Allow 3D mesh: {allow_3d}")
    print(f"Fallback data: {fallback}")

    print("\n" + "=" * 60)
    print("All tests complete!")
    print("=" * 60)
