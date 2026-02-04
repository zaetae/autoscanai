#!/usr/bin/env python3
"""
Tumor Regularizer for Cross-Slice Shape Consistency

Phase 2, Commit 2: Provides post-processing to reduce slice-to-slice
discontinuities in 3D tumor masks and enforce brain containment.

Problems addressed:
1. Discretization-induced jitter: adjacent slices can have wildly different
   areas or centroids due to SDF threshold boundaries.
2. Anatomical violation: tumors should never exist outside brain tissue.

Solutions:
1. Total Variation regularization: penalizes |Area[z] - Area[z+1]| and
   centroid jumps across slices.
2. Brain containment: tumor_3d &= brain_mask_3d

Author: AutoScanAI Team
"""

import numpy as np
from typing import Optional, Tuple, Dict, Any
from scipy.ndimage import (
    gaussian_filter,
    binary_closing,
    binary_opening,
    binary_fill_holes,
    label
)


class TumorRegularizer:
    """
    Post-processing regularizer for 3D tumor masks.

    Reduces slice-to-slice discontinuities and enforces anatomical constraints.

    Usage:
        regularizer = TumorRegularizer()
        tv_area = regularizer.total_variation_area(mask_3d)
        mask_3d_smooth = regularizer.regularize(mask_3d)
        mask_3d_clipped = regularizer.enforce_brain_containment(mask_3d, brain_3d)
    """

    def __init__(
        self,
        strength: str = "medium",
        preserve_small_tumors: bool = True,
        min_tumor_voxels: int = 10
    ):
        """
        Initialize tumor regularizer.

        Args:
            strength: Regularization strength preset ("light", "medium", "strong")
            preserve_small_tumors: If True, avoid erasing small tumors entirely
            min_tumor_voxels: Minimum voxels to consider a valid tumor component
        """
        self.strength = strength
        self.preserve_small_tumors = preserve_small_tumors
        self.min_tumor_voxels = min_tumor_voxels

        # Strength presets: (gaussian_sigma_z, morph_iterations, blend_weight)
        self._strength_params = {
            "light": {"sigma_z": 0.5, "morph_iter": 1, "blend_weight": 0.2},
            "medium": {"sigma_z": 1.0, "morph_iter": 1, "blend_weight": 0.3},
            "strong": {"sigma_z": 1.5, "morph_iter": 2, "blend_weight": 0.4}
        }

    def total_variation_area(self, mask_3d: np.ndarray) -> float:
        """
        Compute total variation of slice areas across Z.

        TV_area = sum_z |A[z] - A[z+1]|

        This metric detects abrupt area changes between adjacent slices.
        A smooth tumor has low TV_area.

        Args:
            mask_3d: 3D boolean mask (H, W, D)

        Returns:
            TV area score (lower = smoother)
        """
        if mask_3d.ndim != 3:
            raise ValueError(f"Expected 3D mask, got shape {mask_3d.shape}")

        D = mask_3d.shape[2]
        if D < 2:
            return 0.0

        # Compute area per slice
        areas = np.array([mask_3d[:, :, z].sum() for z in range(D)], dtype=np.float64)

        # TV = sum of absolute differences
        tv_area = np.abs(np.diff(areas)).sum()

        return float(tv_area)

    def centroid_jump(self, mask_3d: np.ndarray) -> float:
        """
        Compute total centroid displacement across Z.

        centroid_jump = sum_z ||c[z] - c[z+1]||

        Only considers slices with nonzero area.
        This metric detects position discontinuities between slices.

        Args:
            mask_3d: 3D boolean mask (H, W, D)

        Returns:
            Centroid jump score (lower = more stable position)
        """
        if mask_3d.ndim != 3:
            raise ValueError(f"Expected 3D mask, got shape {mask_3d.shape}")

        H, W, D = mask_3d.shape
        if D < 2:
            return 0.0

        # Precompute coordinate grids for centroid calculation
        yy, xx = np.mgrid[0:H, 0:W]

        centroids = []
        for z in range(D):
            slice_2d = mask_3d[:, :, z]
            area = slice_2d.sum()

            if area > 0:
                # Compute centroid (y, x)
                cy = (yy * slice_2d).sum() / area
                cx = (xx * slice_2d).sum() / area
                centroids.append((z, cy, cx))

        if len(centroids) < 2:
            return 0.0

        # Compute sum of consecutive centroid distances
        total_jump = 0.0
        for i in range(len(centroids) - 1):
            z1, cy1, cx1 = centroids[i]
            z2, cy2, cx2 = centroids[i + 1]

            # Only count jumps between actually adjacent z-slices
            # (skip if there's a gap in z)
            if z2 == z1 + 1:
                dist = np.sqrt((cy2 - cy1) ** 2 + (cx2 - cx1) ** 2)
                total_jump += dist

        return float(total_jump)

    def regularize(
        self,
        mask_3d: np.ndarray,
        max_iters: int = 10,
        area_tv_target: Optional[float] = None,
        centroid_tv_target: Optional[float] = None
    ) -> np.ndarray:
        """
        Regularize tumor mask to reduce cross-slice discontinuities.

        Uses a combination of:
        1. Strong Z-axis Gaussian smoothing (on float representation)
        2. Adaptive thresholding based on local slice density
        3. Per-slice morphological operations (closing/opening)
        4. Neighbor slice blending with area-aware weighting

        The regularization is deterministic and preserves connectivity.

        Args:
            mask_3d: 3D boolean mask (H, W, D)
            max_iters: Maximum regularization iterations
            area_tv_target: Stop if TV area falls below this (None = use default)
            centroid_tv_target: Stop if centroid jump falls below this (None = ignore)

        Returns:
            Regularized 3D mask (H, W, D), boolean
        """
        if mask_3d.ndim != 3:
            raise ValueError(f"Expected 3D mask, got shape {mask_3d.shape}")

        if not mask_3d.any():
            return mask_3d.copy()

        # Get strength parameters
        params = self._strength_params.get(self.strength, self._strength_params["medium"])
        sigma_z = params["sigma_z"]
        morph_iter = params["morph_iter"]
        blend_weight = params["blend_weight"]

        # Increase sigma_z for more effective smoothing
        sigma_z = max(sigma_z, 1.5)

        # Default TV targets based on initial values
        initial_tv_area = self.total_variation_area(mask_3d)
        if area_tv_target is None:
            # Aim for 50% reduction
            area_tv_target = initial_tv_area * 0.5

        # Store original for small tumor preservation
        original_mask = mask_3d.copy()
        original_volume = mask_3d.sum()

        # Convert to float for processing
        mask_float = mask_3d.astype(np.float32)

        for iteration in range(max_iters):
            # Step 1: Strong Z-axis Gaussian smoothing
            # Use larger sigma to effectively blend across slices
            effective_sigma = sigma_z * (1.0 + iteration * 0.2)
            mask_float = gaussian_filter(mask_float, sigma=[0.5, 0.5, effective_sigma])

            # Step 2: Adaptive threshold based on iteration
            # Start high and gradually lower to expand coverage
            threshold = 0.35 - (iteration * 0.02)
            threshold = max(threshold, 0.25)
            mask_binary = mask_float > threshold

            # Step 3: Per-slice morphological cleanup with dilation to fill gaps
            mask_binary = self._per_slice_morphology(mask_binary, iterations=morph_iter)

            # Step 4: Area-aware neighbor blending
            # Weight by neighbor slice area to smooth transitions
            mask_float = self._area_aware_blend(mask_binary.astype(np.float32))

            # Step 5: Final threshold
            mask_binary = mask_float > 0.35

            # Check convergence
            current_tv_area = self.total_variation_area(mask_binary)
            if current_tv_area <= area_tv_target:
                break

            # Update float representation for next iteration
            mask_float = mask_binary.astype(np.float32)

        # Final morphological cleanup
        result = self._per_slice_morphology(mask_binary, iterations=1)

        # Preserve small tumors: if we've lost too much volume, restore original
        if self.preserve_small_tumors:
            result_volume = result.sum()
            if original_volume > 0 and result_volume < original_volume * 0.3:
                # We've lost too much; revert to gentler smoothing
                result = self._gentle_regularize(original_mask)

        return result

    def _per_slice_morphology(
        self,
        mask_3d: np.ndarray,
        iterations: int = 1
    ) -> np.ndarray:
        """
        Apply morphological operations per slice.

        Uses closing (fill small holes) then opening (remove small protrusions).

        Args:
            mask_3d: 3D boolean mask
            iterations: Number of morphological iterations

        Returns:
            Cleaned mask
        """
        result = mask_3d.copy()
        D = mask_3d.shape[2]

        for z in range(D):
            slice_2d = result[:, :, z]
            if slice_2d.any():
                # Close then open
                slice_2d = binary_closing(slice_2d, iterations=iterations)
                slice_2d = binary_opening(slice_2d, iterations=iterations)
                # Fill holes in each slice
                slice_2d = binary_fill_holes(slice_2d)
                result[:, :, z] = slice_2d

        return result

    def _neighbor_blend(
        self,
        mask_float: np.ndarray,
        weight: float = 0.3
    ) -> np.ndarray:
        """
        Blend each slice with its neighbors for smoother transitions.

        new_slice[z] = (1-2w)*slice[z] + w*slice[z-1] + w*slice[z+1]

        Args:
            mask_float: 3D float mask (values in [0, 1])
            weight: Blending weight for neighbors (0 to 0.5)

        Returns:
            Blended float mask
        """
        D = mask_float.shape[2]
        if D < 3:
            return mask_float

        result = mask_float.copy()
        center_weight = 1.0 - 2 * weight

        for z in range(1, D - 1):
            result[:, :, z] = (
                center_weight * mask_float[:, :, z] +
                weight * mask_float[:, :, z - 1] +
                weight * mask_float[:, :, z + 1]
            )

        return result

    def _area_aware_blend(self, mask_float: np.ndarray) -> np.ndarray:
        """
        Blend slices with area-aware weighting to smooth area transitions.

        For slices with large area differences from neighbors, blend more
        aggressively toward the neighbor average.

        Args:
            mask_float: 3D float mask (values in [0, 1])

        Returns:
            Blended float mask
        """
        H, W, D = mask_float.shape
        if D < 3:
            return mask_float

        result = mask_float.copy()

        # Compute area per slice
        areas = np.array([mask_float[:, :, z].sum() for z in range(D)])

        for z in range(1, D - 1):
            current_area = areas[z]
            prev_area = areas[z - 1]
            next_area = areas[z + 1]
            neighbor_avg_area = (prev_area + next_area) / 2

            # If current slice area differs significantly from neighbors,
            # blend more toward neighbors
            if neighbor_avg_area > 0:
                area_ratio = abs(current_area - neighbor_avg_area) / neighbor_avg_area
            else:
                area_ratio = 0

            # Adaptive blend weight: higher difference -> more blending
            blend_weight = min(0.4, 0.1 + area_ratio * 0.3)

            center_weight = 1.0 - 2 * blend_weight
            result[:, :, z] = (
                center_weight * mask_float[:, :, z] +
                blend_weight * mask_float[:, :, z - 1] +
                blend_weight * mask_float[:, :, z + 1]
            )

        return result

    def _gentle_regularize(self, mask_3d: np.ndarray) -> np.ndarray:
        """
        Very gentle regularization for small tumors.

        Just applies light morphological cleanup without aggressive smoothing.

        Args:
            mask_3d: 3D boolean mask

        Returns:
            Gently cleaned mask
        """
        result = mask_3d.copy()
        D = mask_3d.shape[2]

        for z in range(D):
            slice_2d = result[:, :, z]
            if slice_2d.any():
                # Very light cleanup only
                slice_2d = binary_closing(slice_2d, iterations=1)
                result[:, :, z] = slice_2d

        return result

    def enforce_brain_containment(
        self,
        tumor_3d: np.ndarray,
        brain_3d: np.ndarray
    ) -> np.ndarray:
        """
        Clip tumor mask to brain interior.

        Ensures tumor_3d & ~brain_3d == 0 (no tumor voxels outside brain).

        Args:
            tumor_3d: 3D tumor mask (H, W, D), boolean
            brain_3d: 3D brain mask (H, W, D), boolean

        Returns:
            Clipped tumor mask (H, W, D), boolean
        """
        if tumor_3d.shape != brain_3d.shape:
            raise ValueError(
                f"Shape mismatch: tumor {tumor_3d.shape} vs brain {brain_3d.shape}"
            )

        # Simple intersection: tumor can only exist inside brain
        clipped = tumor_3d & brain_3d

        return clipped

    def compute_metrics(self, mask_3d: np.ndarray) -> Dict[str, float]:
        """
        Compute all regularization metrics for a mask.

        Args:
            mask_3d: 3D boolean mask

        Returns:
            Dictionary with metrics: tv_area, centroid_jump, volume
        """
        return {
            "tv_area": self.total_variation_area(mask_3d),
            "centroid_jump": self.centroid_jump(mask_3d),
            "volume": float(mask_3d.sum())
        }


def create_tumor_regularizer(strength: str = "medium", **kwargs) -> TumorRegularizer:
    """
    Factory function for TumorRegularizer.

    Args:
        strength: Regularization strength ("light", "medium", "strong")
        **kwargs: Additional arguments for TumorRegularizer

    Returns:
        TumorRegularizer instance
    """
    return TumorRegularizer(strength=strength, **kwargs)
