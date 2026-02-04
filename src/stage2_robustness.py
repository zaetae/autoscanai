#!/usr/bin/env python3
"""
Stage-2 Robustness Module

Provides robust handling for:
1. Empty brain masks with fallback extraction
2. Empty tumor masks (valid case - no tumor)
3. Graceful mesh export rules
4. Pipeline success criteria

Author: AutoScanAI Team
"""

import numpy as np
import warnings
from dataclasses import dataclass
from typing import Tuple, Optional, Dict, Any
from scipy.ndimage import (
    binary_fill_holes,
    binary_closing,
    binary_opening,
    binary_erosion,
    binary_dilation,
    gaussian_filter,
    label
)
from skimage.morphology import remove_small_objects
from skimage.filters import threshold_otsu


@dataclass
class Stage2Status:
    """Status container for Stage-2 processing."""

    success: bool
    brain_volume_valid: bool
    brain_mask_valid: bool
    tumor_mask_valid: bool  # False is OK if no tumor
    brain_mesh_exported: bool
    tumor_mesh_exported: bool

    tumor_coverage_pct: float
    brain_coverage_pct: float

    warnings: list
    errors: list

    def to_dict(self) -> Dict[str, Any]:
        return {
            'success': self.success,
            'brain_volume_valid': self.brain_volume_valid,
            'brain_mask_valid': self.brain_mask_valid,
            'tumor_mask_valid': self.tumor_mask_valid,
            'brain_mesh_exported': self.brain_mesh_exported,
            'tumor_mesh_exported': self.tumor_mesh_exported,
            'tumor_coverage_pct': self.tumor_coverage_pct,
            'brain_coverage_pct': self.brain_coverage_pct,
            'warnings': self.warnings,
            'errors': self.errors
        }


class RobustBrainMaskExtractor:
    """
    Robust brain mask extraction with multiple fallback strategies.

    Priority order:
    1. Atlas-based mask (if available)
    2. Intensity thresholding (primary fallback)
    3. Adaptive percentile (secondary fallback)
    4. Center region (last resort)
    """

    def __init__(self, verbose: bool = True):
        self.verbose = verbose

    def extract(
        self,
        brain_volume: np.ndarray,
        atlas_mask: Optional[np.ndarray] = None,
        threshold: float = 0.3,
        min_coverage: float = 0.05,
        max_coverage: float = 0.85
    ) -> Tuple[np.ndarray, str]:
        """
        Extract brain mask with fallbacks.

        Args:
            brain_volume: 3D brain volume (H, W, D), values in [0, 1]
            atlas_mask: Optional pre-computed atlas-based mask
            threshold: Initial intensity threshold
            min_coverage: Minimum acceptable brain coverage ratio
            max_coverage: Maximum acceptable brain coverage ratio

        Returns:
            brain_mask: 3D binary brain mask
            method: String describing which method succeeded
        """
        total_voxels = brain_volume.size

        # Strategy 1: Use atlas mask if provided and valid
        if atlas_mask is not None:
            coverage = atlas_mask.sum() / total_voxels
            if min_coverage <= coverage <= max_coverage:
                if self.verbose:
                    print(f"[BRAIN MASK] Atlas mask: {coverage*100:.1f}% coverage")
                return atlas_mask.astype(bool), "atlas"
            elif self.verbose:
                print(f"[BRAIN MASK] Atlas mask rejected: {coverage*100:.1f}% coverage out of range")

        # Strategy 2: Intensity thresholding
        mask = self._intensity_threshold(brain_volume, threshold)
        coverage = mask.sum() / total_voxels

        if min_coverage <= coverage <= max_coverage:
            if self.verbose:
                print(f"[BRAIN MASK] Intensity threshold ({threshold}): {coverage*100:.1f}% coverage")
            return mask, f"intensity_thresh_{threshold}"

        # Strategy 3: Otsu thresholding
        try:
            mask = self._otsu_threshold(brain_volume)
            coverage = mask.sum() / total_voxels

            if min_coverage <= coverage <= max_coverage:
                if self.verbose:
                    print(f"[BRAIN MASK] Otsu threshold: {coverage*100:.1f}% coverage")
                return mask, "otsu"
        except Exception as e:
            if self.verbose:
                print(f"[BRAIN MASK] Otsu failed: {e}")

        # Strategy 4: Adaptive percentile
        for percentile in [75, 70, 65, 60, 55, 50]:
            try:
                mask = self._percentile_threshold(brain_volume, percentile)
                coverage = mask.sum() / total_voxels

                if min_coverage <= coverage <= max_coverage:
                    if self.verbose:
                        print(f"[BRAIN MASK] Percentile {percentile}: {coverage*100:.1f}% coverage")
                    return mask, f"percentile_{percentile}"
            except Exception as e:
                if self.verbose:
                    print(f"[BRAIN MASK] Percentile {percentile} failed: {e}")
                break  # If one percentile fails, they all will

        # Strategy 5: Gradient-based (edges of brain)
        mask = self._gradient_based(brain_volume)
        coverage = mask.sum() / total_voxels

        if coverage > min_coverage:
            if self.verbose:
                print(f"[BRAIN MASK] Gradient-based: {coverage*100:.1f}% coverage")
            return mask, "gradient"

        # Strategy 6: Last resort - central ellipsoid
        if self.verbose:
            print("[BRAIN MASK] All methods failed, using central ellipsoid fallback")
        mask = self._central_ellipsoid(brain_volume.shape)
        return mask, "central_ellipsoid_fallback"

    def _intensity_threshold(self, volume: np.ndarray, threshold: float) -> np.ndarray:
        """Simple intensity thresholding with cleanup."""
        mask = volume > threshold
        mask = self._cleanup_mask(mask)
        return mask

    def _otsu_threshold(self, volume: np.ndarray) -> np.ndarray:
        """Otsu's method for automatic threshold selection."""
        # Flatten and filter near-zero values
        flat = volume.flatten()
        nonzero = flat[flat > 0.01]

        if len(nonzero) < 1000:
            raise ValueError("Not enough non-zero voxels for Otsu")

        threshold = threshold_otsu(nonzero)
        mask = volume > threshold
        mask = self._cleanup_mask(mask)
        return mask

    def _percentile_threshold(self, volume: np.ndarray, percentile: float) -> np.ndarray:
        """Percentile-based thresholding."""
        nonzero = volume[volume > 0.01]
        if len(nonzero) == 0:
            raise ValueError("No non-zero voxels for percentile thresholding")
        threshold = np.percentile(nonzero, 100 - percentile)
        mask = volume > threshold
        mask = self._cleanup_mask(mask)
        return mask

    def _gradient_based(self, volume: np.ndarray) -> np.ndarray:
        """Gradient magnitude-based brain extraction."""
        from scipy.ndimage import sobel

        # Compute gradient magnitude
        grad_x = sobel(volume, axis=0)
        grad_y = sobel(volume, axis=1)
        grad_z = sobel(volume, axis=2)
        grad_mag = np.sqrt(grad_x**2 + grad_y**2 + grad_z**2)

        # High gradient = brain boundary
        # Fill inside the boundary
        boundary = grad_mag > np.percentile(grad_mag, 85)
        boundary = binary_dilation(boundary, iterations=3)

        # Fill holes to get brain interior
        mask = binary_fill_holes(boundary)
        mask = self._cleanup_mask(mask)
        return mask

    def _central_ellipsoid(self, shape: Tuple[int, int, int]) -> np.ndarray:
        """Generate central ellipsoid as last-resort brain mask."""
        H, W, D = shape
        z, y, x = np.ogrid[:D, :H, :W]

        # Center coordinates
        cz, cy, cx = D // 2, H // 2, W // 2

        # Radii (slightly smaller than half dimensions)
        rz, ry, rx = D // 2.5, H // 2.5, W // 2.5

        # Ellipsoid equation
        ellipsoid = (
            ((x - cx) / rx) ** 2 +
            ((y - cy) / ry) ** 2 +
            ((z - cz) / rz) ** 2
        ) <= 1.0

        return ellipsoid.transpose(1, 2, 0)  # Back to (H, W, D)

    def _cleanup_mask(self, mask: np.ndarray) -> np.ndarray:
        """Clean up mask with morphological operations."""
        if mask.sum() == 0:
            return mask

        # Fill holes
        mask = binary_fill_holes(mask)

        # Morphological cleanup
        mask = binary_closing(mask, iterations=2)
        mask = binary_opening(mask, iterations=1)

        # Keep largest connected component
        labeled, n_components = label(mask)
        if n_components > 1:
            sizes = np.bincount(labeled.ravel())[1:]  # Skip background
            largest_label = sizes.argmax() + 1
            mask = labeled == largest_label

        # Remove small objects
        try:
            mask = remove_small_objects(mask, min_size=100)
        except Exception:
            pass

        return mask.astype(bool)


class RobustTumorHandler:
    """
    Robust handling for tumor masks.

    Key principle: Empty tumor mask is VALID (no tumor case).
    Stage-2 should NOT fail due to empty tumor mask.
    """

    def __init__(self, verbose: bool = True):
        self.verbose = verbose

    def validate_and_process(
        self,
        tumor_mask_2d: Optional[np.ndarray],
        tumor_mask_3d: Optional[np.ndarray],
        min_area_px: int = 50,
        image_shape: Optional[Tuple[int, int]] = None
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        """
        Validate and process tumor masks.

        Args:
            tumor_mask_2d: 2D tumor mask (H, W)
            tumor_mask_3d: 3D tumor mask (H, W, D)
            min_area_px: Minimum valid tumor area
            image_shape: Original image shape for fallback

        Returns:
            tumor_mask_2d: Validated 2D mask (may be empty)
            tumor_mask_3d: Validated 3D mask (may be empty)
            info: Dictionary with processing info
        """
        info = {
            'tumor_detected': False,
            'tumor_pixels_2d': 0,
            'tumor_voxels_3d': 0,
            'tumor_coverage_pct': 0.0,
            'status': 'no_tumor',
            'warnings': []
        }

        # Handle None inputs
        if tumor_mask_2d is None:
            if image_shape is not None:
                tumor_mask_2d = np.zeros(image_shape, dtype=bool)
            else:
                tumor_mask_2d = np.zeros((224, 224), dtype=bool)
            info['warnings'].append("No 2D tumor mask provided, using empty mask")

        if tumor_mask_3d is None:
            H, W = tumor_mask_2d.shape
            tumor_mask_3d = np.zeros((H, W, 16), dtype=bool)
            info['warnings'].append("No 3D tumor mask provided, using empty mask")

        # Ensure boolean type
        tumor_mask_2d = tumor_mask_2d.astype(bool)
        tumor_mask_3d = tumor_mask_3d.astype(bool)

        # Count pixels/voxels
        pixels_2d = tumor_mask_2d.sum()
        voxels_3d = tumor_mask_3d.sum()

        info['tumor_pixels_2d'] = int(pixels_2d)
        info['tumor_voxels_3d'] = int(voxels_3d)
        info['tumor_coverage_pct'] = float(pixels_2d / tumor_mask_2d.size * 100)

        # Determine status
        if pixels_2d == 0 and voxels_3d == 0:
            info['status'] = 'no_tumor'
            if self.verbose:
                print("[TUMOR] No tumor detected (mask empty) - this is valid")
        elif pixels_2d < min_area_px:
            info['status'] = 'minimal_tumor'
            info['warnings'].append(f"Tumor mask very small ({pixels_2d} pixels)")
            if self.verbose:
                print(f"[TUMOR] Minimal tumor: {pixels_2d} pixels (below {min_area_px} threshold)")
        else:
            info['status'] = 'tumor_detected'
            info['tumor_detected'] = True
            if self.verbose:
                print(f"[TUMOR] Tumor detected: {pixels_2d} pixels ({info['tumor_coverage_pct']:.2f}%)")

        return tumor_mask_2d, tumor_mask_3d, info


class RobustMeshExporter:
    """
    Robust mesh export with proper handling of empty masks.

    Rules:
    - Brain mesh: Export if brain mask valid
    - Tumor mesh: Export ONLY if tumor mask non-empty
    """

    def __init__(self, verbose: bool = True):
        self.verbose = verbose

    def should_export_brain_mesh(self, brain_mask: np.ndarray) -> bool:
        """Determine if brain mesh should be exported."""
        if brain_mask is None:
            return False

        coverage = brain_mask.sum() / brain_mask.size
        valid = coverage > 0.01  # At least 1% coverage

        if self.verbose:
            if valid:
                print(f"[MESH] Brain mesh: will export ({coverage*100:.1f}% coverage)")
            else:
                print(f"[MESH] Brain mesh: skipping (insufficient coverage: {coverage*100:.2f}%)")

        return valid

    def should_export_tumor_mesh(self, tumor_mask: np.ndarray) -> bool:
        """Determine if tumor mesh should be exported."""
        if tumor_mask is None:
            return False

        has_tumor = tumor_mask.sum() > 0

        if self.verbose:
            if has_tumor:
                print(f"[MESH] Tumor mesh: will export ({tumor_mask.sum()} voxels)")
            else:
                print("[MESH] Tumor mesh: skipping (no tumor detected)")

        return has_tumor


def determine_stage2_success(
    brain_volume: Optional[np.ndarray],
    brain_mask: Optional[np.ndarray],
    tumor_mask_3d: Optional[np.ndarray],
    brain_mesh_path: Optional[str],
    tumor_mesh_path: Optional[str],
    visualizations_exist: bool = True
) -> Stage2Status:
    """
    Determine Stage-2 success based on robust criteria.

    SUCCESS requires:
    1. Valid brain volume (non-empty)
    2. Valid brain mask (can be generated via fallback)
    3. Visualizations generated

    Tumor mask CAN be empty (no tumor case).
    Tumor mesh export is OPTIONAL (depends on tumor presence).

    Args:
        brain_volume: 3D brain volume
        brain_mask: 3D brain mask
        tumor_mask_3d: 3D tumor mask
        brain_mesh_path: Path to brain mesh (or None)
        tumor_mesh_path: Path to tumor mesh (or None)
        visualizations_exist: Whether visualizations were generated

    Returns:
        Stage2Status with success determination
    """
    warnings_list = []
    errors_list = []

    # Check brain volume
    brain_volume_valid = (
        brain_volume is not None and
        brain_volume.size > 0 and
        brain_volume.max() > 0
    )
    if not brain_volume_valid:
        errors_list.append("Brain volume is empty or invalid")

    # Check brain mask
    brain_mask_valid = (
        brain_mask is not None and
        brain_mask.sum() > 0
    )
    brain_coverage = 0.0
    if brain_mask is not None:
        brain_coverage = brain_mask.sum() / brain_mask.size * 100
    if not brain_mask_valid:
        errors_list.append("Brain mask is empty")

    # Check tumor mask (empty is OK)
    tumor_mask_valid = tumor_mask_3d is not None  # Just needs to exist
    tumor_coverage = 0.0
    if tumor_mask_3d is not None and tumor_mask_3d.size > 0:
        tumor_coverage = tumor_mask_3d.sum() / tumor_mask_3d.size * 100
        if tumor_coverage == 0:
            warnings_list.append("No tumor detected (tumor mask empty)")

    # Check meshes
    brain_mesh_exported = brain_mesh_path is not None
    tumor_mesh_exported = tumor_mesh_path is not None

    if not brain_mesh_exported and brain_mask_valid:
        warnings_list.append("Brain mesh not exported despite valid brain mask")

    # Determine overall success
    # SUCCESS = brain volume + brain mask + visualizations
    # Tumor is OPTIONAL
    success = (
        brain_volume_valid and
        brain_mask_valid and
        visualizations_exist
    )

    return Stage2Status(
        success=success,
        brain_volume_valid=brain_volume_valid,
        brain_mask_valid=brain_mask_valid,
        tumor_mask_valid=tumor_mask_valid,
        brain_mesh_exported=brain_mesh_exported,
        tumor_mesh_exported=tumor_mesh_exported,
        tumor_coverage_pct=tumor_coverage,
        brain_coverage_pct=brain_coverage,
        warnings=warnings_list,
        errors=errors_list
    )


# Convenience function for pipeline integration
def ensure_robust_stage2(
    brain_volume: np.ndarray,
    tumor_mask_2d: np.ndarray,
    tumor_mask_3d: np.ndarray,
    verbose: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Ensure robust Stage-2 processing with all fallbacks.

    Args:
        brain_volume: 3D brain volume
        tumor_mask_2d: 2D tumor mask
        tumor_mask_3d: 3D tumor mask
        verbose: Print debug info

    Returns:
        brain_mask: Robust brain mask (with fallback)
        tumor_mask_2d: Validated tumor mask
        tumor_mask_3d: Validated tumor mask
        status: Processing status info
    """
    # Extract robust brain mask
    brain_extractor = RobustBrainMaskExtractor(verbose=verbose)
    brain_mask, brain_method = brain_extractor.extract(brain_volume)

    # Handle tumor mask
    tumor_handler = RobustTumorHandler(verbose=verbose)
    tumor_mask_2d, tumor_mask_3d, tumor_info = tumor_handler.validate_and_process(
        tumor_mask_2d, tumor_mask_3d
    )

    status = {
        'brain_mask_method': brain_method,
        'brain_coverage_pct': float(brain_mask.sum() / brain_mask.size * 100),
        **tumor_info
    }

    return brain_mask, tumor_mask_2d, tumor_mask_3d, status


if __name__ == "__main__":
    print("Stage-2 Robustness Module - Self Test")
    print("=" * 50)

    # Test with synthetic data
    print("\nTest 1: Normal case with tumor")
    brain = np.random.rand(64, 64, 32) * 0.5 + 0.3
    tumor_2d = np.zeros((64, 64), dtype=bool)
    tumor_2d[20:40, 25:45] = True
    tumor_3d = np.zeros((64, 64, 32), dtype=bool)
    tumor_3d[20:40, 25:45, 10:20] = True

    brain_mask, t2d, t3d, status = ensure_robust_stage2(brain, tumor_2d, tumor_3d)
    print(f"  Brain mask coverage: {status['brain_coverage_pct']:.1f}%")
    print(f"  Tumor status: {status['status']}")
    print(f"  ✅ PASS" if status['tumor_detected'] else "  ❌ Expected tumor")

    print("\nTest 2: No tumor case")
    tumor_2d_empty = np.zeros((64, 64), dtype=bool)
    tumor_3d_empty = np.zeros((64, 64, 32), dtype=bool)

    brain_mask, t2d, t3d, status = ensure_robust_stage2(brain, tumor_2d_empty, tumor_3d_empty)
    print(f"  Tumor status: {status['status']}")
    print(f"  ✅ PASS" if status['status'] == 'no_tumor' else "  ❌ Expected no_tumor status")

    print("\nTest 3: Empty brain volume (should use fallback)")
    brain_empty = np.zeros((64, 64, 32))
    brain_mask, t2d, t3d, status = ensure_robust_stage2(brain_empty, tumor_2d, tumor_3d)
    print(f"  Brain mask method: {status['brain_mask_method']}")
    print(f"  Brain mask coverage: {status['brain_coverage_pct']:.1f}%")
    print(f"  ✅ PASS" if 'fallback' in status['brain_mask_method'] or brain_mask.sum() > 0 else "  ❌ Expected fallback")

    print("\n" + "=" * 50)
    print("Self-test complete!")
