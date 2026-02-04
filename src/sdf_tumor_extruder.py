#!/usr/bin/env python3
"""
SDF-Based Tumor Extrusion for 3D Mask Generation

Replaces the naive Gaussian Z-falloff with a Signed Distance Field (SDF)
based approach that preserves tumor boundary shape during extrusion.

The old approach used:
    for z in range(num_slices):
        w = exp(-((z - z0)^2) / (2 * sigma_z^2))
        mask_3d[:, :, z] = tumor_mask_2d * w

This produces axis-aligned ellipsoids regardless of the actual tumor shape.
An irregular 2D tumor boundary becomes a smooth 3D blob.

The SDF approach:
1. Compute 2D signed distance field from tumor boundary
2. As Z moves away from center, progressively erode the 2D contour
3. Erosion follows the SDF gradient, preserving shape features

This means:
- Elongated tumors stay elongated in 3D
- Spiculated margins are preserved (to a degree)
- Irregular shapes produce irregular 3D volumes

V2 Enhancements:
- Area-dependent thickness: larger 2D tumors produce thicker 3D volumes
- Confidence-based modulation: low-confidence predictions produce thinner volumes
- Gaussian depth profile: smooth Z-falloff instead of linear
- Explicit slice_index centering: tumor placed at specified slice

Author: AutoScanAI Team
"""

import numpy as np
import warnings
import logging
from typing import Tuple, Optional, Dict, Any
from scipy.ndimage import (
    distance_transform_edt,
    gaussian_filter,
    binary_closing,
    binary_opening,
    label as ndimage_label
)

# Import unified config
try:
    from extrusion_config import ExtrusionConfig, DEFAULT_EXTRUSION_CONFIG
    HAS_CONFIG = True
except ImportError:
    HAS_CONFIG = False
    DEFAULT_EXTRUSION_CONFIG = None

# Setup logger
logger = logging.getLogger(__name__)


class SDFTumorExtruder:
    """
    Signed Distance Field based 3D tumor mask generator.

    Given a 2D tumor mask, extrudes it to 3D while preserving boundary
    shape using SDF-guided erosion at increasing Z-distances.

    V2 Features:
    - Area-dependent thickness: larger 2D masks produce thicker 3D volumes
    - Confidence-based modulation: low-confidence predictions are thinner
    - Gaussian depth profile: smooth Z-falloff instead of linear
    - Explicit slice_index: tumor placed at specified Z-slice

    Usage:
        extruder = SDFTumorExtruder()
        mask_3d, stats = extruder.extrude(
            tumor_2d, depth_map, num_slices=64,
            slice_index=32, confidence=0.85
        )
    """

    def __init__(
        self,
        max_depth_extent: float = 0.4,
        min_depth_slices: int = 3,
        erosion_mode: str = "sdf",
        smoothing_sigma: Tuple[float, float, float] = (0.5, 0.5, 1.0),
        threshold: float = 0.3,
        use_perpixel_depth: bool = False,
        use_regularization: bool = False,
        regularization_strength: str = "medium",
        enforce_containment: bool = False,
        config: Optional['ExtrusionConfig'] = None,
        min_thickness_slices: int = 6,
        viz_thickness_boost: float = 0.2,
    ):
        """
        Initialize SDF tumor extruder.

        Args:
            max_depth_extent: Maximum fraction of volume depth for tumor (default: 0.4)
            min_depth_slices: Minimum number of slices for tumor (default: 3)
            erosion_mode: "sdf" for shape-preserving, "gaussian" for legacy (default: "sdf")
            smoothing_sigma: 3D Gaussian smoothing sigma (default: (0.5, 0.5, 1.0))
            threshold: Final threshold for binary mask (default: 0.3)
            use_perpixel_depth: If True, each pixel gets its own z-center from the
                depth map instead of using a single scalar z0. This makes the 3D
                tumor follow depth contours (tilt/curvature). (default: False)
            use_regularization: If True, apply cross-slice regularization to reduce
                discontinuities in area and centroid across Z. (default: False)
            regularization_strength: Strength preset for regularization:
                "light", "medium", or "strong". (default: "medium")
            enforce_containment: If True and brain_mask_3d is provided, clip tumor
                to brain interior. (default: False)
            config: Optional ExtrusionConfig for unified parameters. If provided,
                overrides individual parameters.
            min_thickness_slices: Minimum thickness floor in slices (default: 6).
                Final half_extent will never go below this / 2.
            viz_thickness_boost: Fractional boost for visualization only (default: 0.2 = +20%).
                Applied when for_visualization=True in extrude(). Does not affect metrics.
        """
        # Use config if provided, otherwise use individual parameters
        if config is not None and HAS_CONFIG:
            self.config = config
            self.max_depth_extent = config.max_depth_extent
            self.min_depth_slices = config.min_depth_slices
            self.smoothing_sigma = config.smoothing_sigma
            self.threshold = config.post_smoothing_threshold
        else:
            self.config = DEFAULT_EXTRUSION_CONFIG if HAS_CONFIG else None
            self.max_depth_extent = max_depth_extent
            self.min_depth_slices = min_depth_slices
            self.smoothing_sigma = smoothing_sigma
            self.threshold = threshold

        self.erosion_mode = erosion_mode
        self.use_perpixel_depth = use_perpixel_depth
        self.use_regularization = use_regularization
        self.regularization_strength = regularization_strength
        self.enforce_containment = enforce_containment

        # V2.2: Thickness floor and visualization boost
        self.min_thickness_slices = min_thickness_slices
        self.viz_thickness_boost = viz_thickness_boost

    def compute_sdf_2d(self, mask_2d: np.ndarray) -> np.ndarray:
        """
        Compute 2D Signed Distance Field from tumor mask.

        SDF values:
        - Positive inside tumor (distance to boundary)
        - Negative outside tumor (negative distance to boundary)
        - Zero on boundary

        Args:
            mask_2d: Binary 2D mask (H, W)

        Returns:
            sdf: Signed distance field (H, W), float32
        """
        mask = mask_2d.astype(bool)

        if not mask.any():
            return np.zeros_like(mask_2d, dtype=np.float32)

        # Distance transform for inside and outside
        dist_inside = distance_transform_edt(mask)
        dist_outside = distance_transform_edt(~mask)

        # SDF: positive inside, negative outside
        sdf = dist_inside - dist_outside

        return sdf.astype(np.float32)

    def estimate_tumor_depth(
        self,
        tumor_mask_2d: np.ndarray,
        depth_map: np.ndarray,
        num_slices: int = 64,
        spacing: Optional[Tuple[float, float, float]] = None,
        confidence: Optional[float] = None,
        tumor_type: str = 'glioma'
    ) -> Tuple[float, float, dict]:
        """
        Estimate tumor center depth and extent from 2D mask and depth map.

        V2 UPGRADES:
        - Area-dependent thickness: larger 2D tumors produce thicker 3D volumes
        - Confidence-based modulation: low confidence reduces thickness
        - Tumor-type adjustments: different tumor types have different depth profiles

        Args:
            tumor_mask_2d: Binary 2D tumor mask (H, W)
            depth_map: Depth map (H, W) with values in [0, 1]
            num_slices: Number of Z-slices in output volume
            spacing: Voxel spacing (sx, sy, sz) in mm. If None, uses slice-based heuristic.
            confidence: Model prediction confidence (0 to 1). If provided, modulates thickness.
            tumor_type: Tumor type for type-specific adjustments.

        Returns:
            z0_frac: Center depth as fraction [0, 1]
            extent_frac: Depth extent as fraction of volume
            info: Dict with diagnostic info (depth_spread, extent_mm, etc.)
        """
        info = {}

        if not tumor_mask_2d.any():
            return 0.5, 0.1, {'warning': 'empty_mask'}

        # Extract depth values under tumor
        tumor_depths = depth_map[tumor_mask_2d]
        z0_frac = float(tumor_depths.mean())
        info['z0_frac'] = z0_frac

        # Compute depth spread (std or percentile range)
        depth_spread = float(tumor_depths.std())
        depth_p10, depth_p90 = np.percentile(tumor_depths, [10, 90])
        depth_range = depth_p90 - depth_p10
        info['depth_spread_std'] = depth_spread
        info['depth_range_p10_p90'] = depth_range

        # Warn if depth is nearly constant (spread ~ 0)
        if depth_spread < 0.02 and depth_range < 0.05:
            warnings.warn(
                f"[EXTRUSION WARNING] Depth map is nearly constant within tumor region "
                f"(std={depth_spread:.4f}, range={depth_range:.4f}). "
                f"3D extent may not reflect true tumor depth. Consider using per-pixel depth.",
                UserWarning
            )
            info['warning'] = 'constant_depth'

        # =====================================================================
        # V2: AREA-DEPENDENT THICKNESS
        # =====================================================================
        H, W = tumor_mask_2d.shape
        tumor_area = tumor_mask_2d.sum()
        total_area = H * W
        area_ratio = float(tumor_area / total_area)
        info['area_ratio'] = area_ratio
        info['area_px'] = int(tumor_area)

        # Compute area-based thickness factor using config if available
        if self.config is not None:
            area_thickness_factor = self.config.compute_area_thickness_factor(area_ratio)
        else:
            # Fallback: simple sqrt scaling
            area_thickness_factor = 0.3 + 0.7 * np.sqrt(min(area_ratio / 0.15, 1.0))

        info['area_thickness_factor'] = float(area_thickness_factor)

        # =====================================================================
        # V2: CONFIDENCE-BASED MODULATION
        # =====================================================================
        confidence_factor = 1.0
        should_flag = False

        if confidence is not None:
            if self.config is not None:
                confidence_factor, should_flag = self.config.compute_confidence_factor(
                    confidence, return_flag=True
                )
            else:
                # Fallback: simple linear modulation
                if confidence < 0.5:
                    confidence_factor = 0.6 + 0.8 * confidence
                    should_flag = confidence < 0.4

        info['confidence'] = confidence
        info['confidence_factor'] = float(confidence_factor)
        info['flagged_low_confidence'] = should_flag

        # =====================================================================
        # V2: TUMOR-TYPE ADJUSTMENT
        # =====================================================================
        if self.config is not None:
            tumor_type_factor = self.config.get_tumor_depth_factor(tumor_type)
        else:
            # Fallback: default factors
            type_factors = {
                'glioma': 1.0,
                'meningioma': 0.7,
                'pituitary': 0.8,
                'notumor': 0.0
            }
            tumor_type_factor = type_factors.get(tumor_type.lower(), 1.0)

        info['tumor_type'] = tumor_type
        info['tumor_type_factor'] = float(tumor_type_factor)

        # =====================================================================
        # COMBINED EXTENT COMPUTATION
        # =====================================================================
        # Depth-driven base extent
        k_depth = 2.5  # multiplier for depth spread
        k_area = 0.3   # weight for direct area contribution

        extent_from_depth = k_depth * max(depth_spread, depth_range * 0.5) * self.max_depth_extent
        extent_from_area = k_area * np.sqrt(area_ratio) * self.max_depth_extent
        base_extent = extent_from_depth + extent_from_area

        # Apply all modulation factors
        extent_frac = (
            base_extent *
            area_thickness_factor *
            confidence_factor *
            tumor_type_factor
        )

        info['base_extent_frac'] = float(base_extent)

        # If spacing provided, convert to physical mm and apply constraints
        if spacing is not None:
            sz = spacing[2]  # z-spacing in mm
            volume_depth_mm = num_slices * sz

            # Convert extent_frac to mm
            extent_mm = extent_frac * volume_depth_mm

            # Apply physical constraints: min 3mm, max 40% of volume depth
            min_extent_mm = 3.0
            max_extent_mm = 0.4 * volume_depth_mm
            extent_mm = np.clip(extent_mm, min_extent_mm, max_extent_mm)

            # Convert back to fraction
            extent_frac = extent_mm / volume_depth_mm
            info['extent_mm'] = float(extent_mm)
            info['sz_mm'] = float(sz)

        # Clamp to reasonable range
        extent_frac = np.clip(extent_frac, 0.05, self.max_depth_extent)
        info['extent_frac'] = float(extent_frac)

        return z0_frac, extent_frac, info

    def _check_depth_informativeness(
        self,
        tumor_mask_2d: np.ndarray,
        depth_map: np.ndarray,
        threshold: float = 0.02
    ) -> Dict[str, Any]:
        """
        Check if depth map provides informative localization signal.

        Compares mean depth inside mask vs outside mask. If the difference
        is smaller than threshold, the depth map doesn't help localize the
        tumor in Z and we should fall back to a default (middle slice).

        Args:
            tumor_mask_2d: Binary 2D tumor mask (H, W)
            depth_map: Depth map (H, W) with values in [0, 1]
            threshold: Minimum difference to consider depth informative (default: 0.02)

        Returns:
            Dict with keys:
                - inside_mean: Mean depth inside mask
                - outside_mean: Mean depth outside mask
                - difference: Absolute difference
                - is_informative: Whether depth provides useful signal
        """
        result = {
            'inside_mean': 0.5,
            'outside_mean': 0.5,
            'difference': 0.0,
            'is_informative': True
        }

        if not tumor_mask_2d.any():
            result['is_informative'] = False
            return result

        # Compute mean depth inside and outside mask
        mask_bool = tumor_mask_2d > 0
        inside_mean = float(depth_map[mask_bool].mean())
        outside_mean = float(depth_map[~mask_bool].mean())
        difference = abs(inside_mean - outside_mean)

        result['inside_mean'] = inside_mean
        result['outside_mean'] = outside_mean
        result['difference'] = difference
        result['is_informative'] = difference >= threshold

        return result

    def extrude(
        self,
        tumor_mask_2d: np.ndarray,
        depth_map: np.ndarray,
        num_slices: int = 64,
        spacing: Optional[Tuple[float, float, float]] = None,
        tumor_depth_ratio: Optional[float] = None,
        use_perpixel_depth: Optional[bool] = None,
        brain_mask_3d: Optional[np.ndarray] = None,
        use_regularization: Optional[bool] = None,
        enforce_containment: Optional[bool] = None,
        cleanup_cc: bool = True,
        slice_index: Optional[int] = None,
        confidence: Optional[float] = None,
        tumor_type: str = 'glioma',
        return_stats: bool = False,
        for_visualization: bool = False,
    ) -> np.ndarray:
        """
        Extrude 2D tumor mask to 3D using SDF-based erosion.

        V2 FEATURES:
        - slice_index: Explicit Z-position for tumor centering
        - confidence: Model confidence for thickness modulation
        - tumor_type: Tumor type for type-specific adjustments
        - return_stats: Return (mask, stats) tuple with extrusion metadata

        V2.2 FEATURES:
        - min_thickness_slices: Ensures tumor never thinner than floor (default: 6)
        - viz_thickness_boost: +20% thickness for visualization only
        - for_visualization: Apply viz boost (does not affect metrics)

        V1 FEATURES:
        - spacing parameter enables mm-correct physical extent computation
        - Depth map spread (not just area) drives z-extent estimation
        - Connected component cleanup removes disconnected artifacts
        - Morphological closing ensures stable thickness

        The key insight: instead of uniformly scaling the 2D mask down
        (which produces an ellipsoid), we erode the contour using the SDF.
        This preserves shape features because erosion follows the distance
        field gradient.

        Phase 2 Enhancement: Per-pixel depth anchoring
        When use_perpixel_depth=True, each (x,y) pixel gets its own z-center
        from depth_map[y,x] instead of using a single scalar z0 = mean(depth).
        This makes the 3D tumor surface follow depth contours (tilt/curvature).

        Phase 2 Enhancement: Cross-slice regularization + brain containment
        When use_regularization=True, applies post-processing to reduce
        discontinuities in area and centroid across Z-slices.
        When enforce_containment=True and brain_mask_3d is provided, clips
        the tumor to stay inside the brain.

        Args:
            tumor_mask_2d: Binary 2D tumor mask (H, W)
            depth_map: Depth map (H, W) with values in [0, 1]
            num_slices: Number of Z-slices in output volume
            spacing: Voxel spacing (sx, sy, sz) in mm. Required for clinically
                    correct physical extent. If None, uses heuristic with warning.
            tumor_depth_ratio: Override depth extent (None = auto from depth map)
            use_perpixel_depth: Override instance setting for per-pixel depth.
                If None, uses self.use_perpixel_depth.
            brain_mask_3d: Optional 3D brain mask for containment enforcement.
                Shape must be (H, W, num_slices).
            use_regularization: Override instance setting for regularization.
                If None, uses self.use_regularization.
            enforce_containment: Override instance setting for containment.
                If None, uses self.enforce_containment.
            cleanup_cc: If True (default), keep only largest connected component
                       to remove disconnected artifacts.
            slice_index: Explicit Z-index for tumor centering. If provided,
                overrides depth_map-based center estimation.
            confidence: Model prediction confidence (0 to 1). Lower confidence
                produces thinner extrusion.
            tumor_type: Tumor type ('glioma', 'meningioma', 'pituitary', 'notumor')
                for type-specific depth and smoothing adjustments.
            return_stats: If True, return (mask_3d, stats_dict) tuple.
            for_visualization: If True, apply viz_thickness_boost (+20%) for
                better visibility in renders. Does not affect metrics mode.

        Returns:
            mask_3d: 3D tumor mask (H, W, D), boolean
            OR (if return_stats=True):
            (mask_3d, stats): Tuple of mask and statistics dictionary
        """
        H, W = tumor_mask_2d.shape
        mask_3d_float = np.zeros((H, W, num_slices), dtype=np.float32)

        # Initialize stats for tracking
        stats = {
            'input_mask_area_px': int(tumor_mask_2d.sum()),
            'num_slices': num_slices,
            'slice_index_provided': slice_index,
            'confidence_provided': confidence,
            'tumor_type': tumor_type,
            'empty_input': False,
            'voxel_count': 0,
            'z_extent': 0,
            'centroid_3d': None,
            'flagged_low_confidence': False
        }

        # Handle empty mask with warning
        if not tumor_mask_2d.any():
            warnings.warn(
                "[SEGMENTATION WARNING] Empty 2D tumor mask received. "
                "This typically indicates tumor segmentation failed or image contains no tumor. "
                "Returning empty 3D mask. Check input image and segmentation parameters.",
                UserWarning
            )
            stats['empty_input'] = True
            if return_stats:
                return mask_3d_float.astype(bool), stats
            return mask_3d_float.astype(bool)

        # Resize depth map if needed
        if depth_map.shape != (H, W):
            from PIL import Image
            depth_img = Image.fromarray((depth_map * 255).astype(np.uint8))
            depth_img = depth_img.resize((W, H), Image.BILINEAR)
            depth_map = np.array(depth_img).astype(np.float32) / 255.0

        # Determine whether to use per-pixel depth
        perpixel = use_perpixel_depth if use_perpixel_depth is not None else self.use_perpixel_depth

        # Determine regularization and containment settings
        do_regularization = use_regularization if use_regularization is not None else self.use_regularization
        do_containment = enforce_containment if enforce_containment is not None else self.enforce_containment

        # Warn if spacing not provided
        if spacing is None:
            warnings.warn(
                "[EXTRUSION WARNING] No spacing provided to extrude(). "
                "Using heuristic slice-based extent. For clinically correct "
                "physical mm extent, provide spacing=(sx, sy, sz).",
                UserWarning
            )

        # Estimate tumor depth center and extent (V2: with confidence and type modulation)
        z0_frac, extent_frac, depth_info = self.estimate_tumor_depth(
            tumor_mask_2d, depth_map, num_slices, spacing,
            confidence=confidence, tumor_type=tumor_type
        )

        # =====================================================================
        # V2.1: DEPTH INFORMATIVENESS CHECK
        # =====================================================================
        # Compare mean depth inside vs outside mask. If difference is tiny,
        # the depth map provides no useful localization signal.
        depth_check = self._check_depth_informativeness(
            tumor_mask_2d, depth_map, threshold=0.02
        )
        depth_info['depth_inside_mean'] = depth_check['inside_mean']
        depth_info['depth_outside_mean'] = depth_check['outside_mean']
        depth_info['depth_difference'] = depth_check['difference']
        depth_info['depth_informative'] = depth_check['is_informative']

        if not depth_check['is_informative']:
            # Fall back to middle slice
            original_z0 = z0_frac
            z0_frac = 0.5
            depth_info['z0_fallback_applied'] = True
            depth_info['z0_original'] = original_z0
            warnings.warn(
                f"[DEPTH UNINFORMATIVE] Mean depth inside mask ({depth_check['inside_mean']:.4f}) "
                f"vs outside mask ({depth_check['outside_mean']:.4f}) differs by only "
                f"{depth_check['difference']:.4f} (<0.02). Falling back to middle slice (z=0.5). "
                f"Original depth estimate was z={original_z0:.4f}.",
                UserWarning
            )

        # Update stats with depth info
        stats.update({
            'area_ratio': depth_info.get('area_ratio'),
            'area_thickness_factor': depth_info.get('area_thickness_factor'),
            'confidence_factor': depth_info.get('confidence_factor'),
            'tumor_type_factor': depth_info.get('tumor_type_factor'),
            'flagged_low_confidence': depth_info.get('flagged_low_confidence', False),
            'base_extent_frac': depth_info.get('base_extent_frac'),
            'final_extent_frac': depth_info.get('extent_frac'),
            # Depth informativeness check results
            'depth_inside_mean': depth_info.get('depth_inside_mean'),
            'depth_outside_mean': depth_info.get('depth_outside_mean'),
            'depth_difference': depth_info.get('depth_difference'),
            'depth_informative': depth_info.get('depth_informative', True),
            'z0_fallback_applied': depth_info.get('z0_fallback_applied', False),
        })

        # Override extent if provided
        if tumor_depth_ratio is not None:
            extent_frac = tumor_depth_ratio

        # =====================================================================
        # V2: SLICE_INDEX CENTERING
        # =====================================================================
        # If slice_index is explicitly provided, use it instead of depth_map estimate
        if slice_index is not None:
            z0 = float(np.clip(slice_index, 0, num_slices - 1))
            stats['z0_source'] = 'provided_slice_index'
        else:
            z0 = z0_frac * (num_slices - 1)
            z0 = np.clip(z0, 0, num_slices - 1)
            stats['z0_source'] = 'depth_map_estimate'

        stats['z0_used'] = float(z0)

        # =====================================================================
        # V2.2: THICKNESS COMPUTATION WITH FLOOR AND VIZ BOOST
        # =====================================================================
        # Base depth extent from confidence/area/type modulation
        depth_extent_slices_raw = max(
            self.min_depth_slices,
            int(extent_frac * num_slices)
        )

        # Apply visualization boost if requested (+20% for renders)
        if for_visualization and self.viz_thickness_boost > 0:
            boosted_extent = int(depth_extent_slices_raw * (1.0 + self.viz_thickness_boost))
            stats['viz_boost_applied'] = True
            stats['viz_boost_pct'] = self.viz_thickness_boost * 100
            stats['extent_before_boost'] = depth_extent_slices_raw
            depth_extent_slices = boosted_extent
        else:
            stats['viz_boost_applied'] = False
            depth_extent_slices = depth_extent_slices_raw

        # Enforce minimum thickness floor (never thinner than min_thickness_slices)
        min_floor = self.min_thickness_slices
        extent_before_floor = depth_extent_slices
        if depth_extent_slices < min_floor:
            depth_extent_slices = min_floor
            stats['thickness_floor_applied'] = True
            stats['extent_before_floor'] = extent_before_floor
            logger.debug(
                f"[THICKNESS FLOOR] Enforced min_thickness_slices={min_floor}. "
                f"Original extent={extent_before_floor} → {depth_extent_slices}"
            )
        else:
            stats['thickness_floor_applied'] = False

        half_extent = depth_extent_slices // 2
        stats['half_extent_slices'] = half_extent
        stats['depth_extent_slices'] = depth_extent_slices
        stats['min_thickness_slices'] = self.min_thickness_slices

        # Warn for extremely thin tumors (even with floor, in case floor is set low)
        if half_extent < 2:
            warnings.warn(
                f"[EXTRUSION WARNING] Very thin tumor: half_extent={half_extent} slices. "
                f"Tumor may appear as single slice. Consider increasing min_thickness_slices.",
                UserWarning
            )

        # Compute 2D SDF
        sdf_2d = self.compute_sdf_2d(tumor_mask_2d)

        # Normalize SDF by maximum interior distance
        max_sdf = sdf_2d.max()
        if max_sdf > 0:
            sdf_2d_norm = sdf_2d / max_sdf  # Now in range [-inf, 1]
        else:
            sdf_2d_norm = sdf_2d

        # Build 3D mask using SDF-guided erosion
        if self.erosion_mode == "sdf":
            if perpixel:
                # Phase 2: Per-pixel depth anchoring
                mask_3d_float = self._extrude_sdf_perpixel(
                    sdf_2d_norm, depth_map, half_extent, num_slices, H, W
                )
            else:
                # Phase 1: Scalar depth anchoring (original behavior)
                mask_3d_float = self._extrude_sdf(
                    sdf_2d_norm, z0, half_extent, num_slices, H, W
                )
        else:
            # Fallback to Gaussian for comparison
            mask_3d_float = self._extrude_gaussian(
                tumor_mask_2d, z0, half_extent, num_slices, H, W
            )

        # Apply light 3D smoothing for continuity
        if self.smoothing_sigma is not None:
            mask_3d_float = gaussian_filter(
                mask_3d_float,
                sigma=self.smoothing_sigma
            )

        # Adaptive threshold for thin tumors (small half_extent) or visualization mode
        # With small half_extent, z_falloff caps max values (e.g., 0.5 for half_extent=1)
        # After smoothing, this drops further. Use lower threshold to preserve mask.
        adaptive_threshold = self.threshold
        if half_extent <= 2:
            # For thin tumors, lower threshold to preserve more voxels
            # Scale threshold by half_extent: half_extent=1 -> 0.1, half_extent=2 -> 0.2
            adaptive_threshold = min(0.1 + 0.05 * half_extent, self.threshold * 0.5)
        elif for_visualization:
            # For visualization mode, use a slightly lower threshold to ensure visibility
            # This helps when floor/boost increase half_extent beyond the thin tumor case
            adaptive_threshold = self.threshold * 0.7  # 30% lower for better visibility

        stats['adaptive_threshold'] = float(adaptive_threshold)

        # Threshold to binary
        mask_3d = mask_3d_float > adaptive_threshold

        # =================================================================
        # MORPHOLOGICAL CLEANUP - CAUTION: SHAPE PRESERVATION
        # =================================================================
        # The following morphological operations (closing, opening) are
        # deliberately kept MINIMAL (iterations=1) to preserve tumor shape.
        #
        # WARNING: Increasing iterations or adding aggressive smoothing
        # can collapse irregular tumor shapes into ellipsoids, defeating
        # the purpose of SDF-based extrusion. This is tested by:
        #   tests/test_tumor_shape_realism.py
        #
        # If you observe tumors becoming too spherical, check:
        # 1. smoothing_sigma values (default: 0.5, 0.5, 1.0)
        # 2. Morphological iteration counts below
        # 3. threshold value (lower preserves more detail)
        # =================================================================
        mask_3d = binary_closing(mask_3d, iterations=1)

        # Only apply opening if z-extent is sufficient to survive it
        # With half_extent <= 2, opening can wipe out thin structures
        if mask_3d.sum() > 50 and half_extent > 2:
            mask_3d = binary_opening(mask_3d, iterations=1)

        # Connected component cleanup: keep only largest component
        if cleanup_cc and mask_3d.any():
            mask_3d = self._keep_largest_cc_3d(mask_3d)

        # Phase 2: Cross-slice regularization (optional)
        if do_regularization and mask_3d.any():
            try:
                from tumor_regularizer import TumorRegularizer
                regularizer = TumorRegularizer(strength=self.regularization_strength)
                mask_3d = regularizer.regularize(mask_3d)
            except ImportError:
                pass  # Skip if regularizer not available

        # Phase 2: Brain containment enforcement (optional)
        if do_containment and brain_mask_3d is not None and mask_3d.any():
            try:
                from tumor_regularizer import TumorRegularizer
                regularizer = TumorRegularizer()
                mask_3d = regularizer.enforce_brain_containment(mask_3d, brain_mask_3d)
            except ImportError:
                # Fallback: simple intersection
                mask_3d = mask_3d & brain_mask_3d

        # =====================================================================
        # V2: COMPUTE FINAL STATISTICS
        # =====================================================================
        voxel_count = int(mask_3d.sum())
        stats['voxel_count'] = voxel_count

        if voxel_count > 0:
            # Find Z-extent
            z_present = np.any(mask_3d, axis=(0, 1))
            z_indices = np.where(z_present)[0]
            z_min, z_max = int(z_indices.min()), int(z_indices.max())
            stats['z_extent'] = z_max - z_min + 1
            stats['z_min'] = z_min
            stats['z_max'] = z_max

            # Compute 3D centroid
            coords = np.where(mask_3d)
            stats['centroid_3d'] = (
                float(coords[0].mean()),  # Y centroid
                float(coords[1].mean()),  # X centroid
                float(coords[2].mean())   # Z centroid
            )
        else:
            stats['z_extent'] = 0
            stats['z_min'] = None
            stats['z_max'] = None
            stats['centroid_3d'] = None

        # =====================================================================
        # DEBUG LOG: Confidence → Thickness → Voxel Count
        # =====================================================================
        # Log extrusion details for debugging confidence-based modulation
        #
        # Confidence mapping (from ExtrusionConfig):
        #   - high_confidence_threshold: 0.85 → factor = 1.0 (full thickness)
        #   - low_confidence_threshold:  0.50 → factor = 0.6 (minimum thickness)
        #   - Between 0.5 and 0.85: linear interpolation
        #   - confidence_flag_threshold: 0.4 → flagged for review
        #
        # Formula (between thresholds):
        #   t = (confidence - 0.5) / (0.85 - 0.5)
        #   factor = 0.6 + t * (1.0 - 0.6)
        #
        # Fallback (no config):
        #   if confidence < 0.5: factor = 0.6 + 0.8 * confidence
        #
        logger.debug(
            f"[EXTRUSION] confidence={confidence}, "
            f"base_extent={stats.get('base_extent_frac', 0):.4f}, "
            f"confidence_factor={stats.get('confidence_factor', 1.0):.3f}, "
            f"final_extent={stats.get('final_extent_frac', 0):.4f}, "
            f"half_extent_slices={stats.get('half_extent_slices', 0)}, "
            f"voxel_count={voxel_count:,}, "
            f"z_extent={stats.get('z_extent', 0)} slices, "
            f"flagged={stats.get('flagged_low_confidence', False)}"
        )

        if return_stats:
            return mask_3d, stats
        return mask_3d

    def _extrude_sdf(
        self,
        sdf_2d_norm: np.ndarray,
        z0: float,
        half_extent: int,
        num_slices: int,
        H: int,
        W: int
    ) -> np.ndarray:
        """
        SDF-based extrusion: erode contour based on Z-distance.

        V2: Uses GAUSSIAN depth profile instead of linear falloff for
        smoother, more realistic tumor shapes.

        As Z moves away from center (z0), we increase the threshold
        on the normalized SDF. This erodes the contour inward while
        preserving the shape of the boundary.

        Args:
            sdf_2d_norm: Normalized SDF (max interior = 1.0)
            z0: Center Z-slice (float)
            half_extent: Half-depth in slices
            num_slices: Total Z-slices
            H, W: Spatial dimensions

        Returns:
            mask_3d_float: Float mask before thresholding
        """
        mask_3d_float = np.zeros((H, W, num_slices), dtype=np.float32)

        # V2: Compute Gaussian sigma for smooth depth profile
        if self.config is not None:
            sigma_z = self.config.compute_depth_sigma(half_extent)
        else:
            # Fallback: sigma = half_extent / 2
            sigma_z = max(half_extent / 2.0, 1.0)

        for z in range(num_slices):
            z_dist = abs(z - z0)

            if z_dist > half_extent * 1.5:
                # Well outside tumor depth range (allow some tail)
                continue

            # V2: GAUSSIAN Z-falloff instead of linear
            # exp(-(z_dist^2) / (2 * sigma^2))
            # At center (z_dist=0): falloff = 1.0
            # At z_dist = sigma: falloff = ~0.606
            # At z_dist = 2*sigma: falloff = ~0.135
            z_falloff = np.exp(-(z_dist ** 2) / (2.0 * sigma_z ** 2))

            # Clip very small values for efficiency
            if z_falloff < 0.01:
                continue

            # SDF erosion threshold: 0.0 at center (full shape), approaches 1.0 at edges
            # Use (1 - falloff) so that when falloff=1 (center), threshold=0 (keep all)
            # and when falloff approaches 0, threshold approaches 1 (keep nothing)
            erosion_threshold = 1.0 - z_falloff

            # Create eroded slice
            # Voxels with SDF > erosion_threshold are kept
            # The intensity is the SDF value (clamped) * z_falloff
            slice_mask = (sdf_2d_norm > erosion_threshold).astype(np.float32)

            # Modulate by how much "inside" each voxel is (softer boundaries)
            # sdf_2d_norm is 1.0 at deepest interior, decreases toward boundary
            inside_factor = np.clip(sdf_2d_norm - erosion_threshold, 0, 1)
            denom = max(1.0 - erosion_threshold, 0.01)
            inside_factor = inside_factor / denom  # renormalize
            inside_factor = np.clip(inside_factor, 0, 1)

            mask_3d_float[:, :, z] = slice_mask * inside_factor * z_falloff

        return mask_3d_float

    def _extrude_sdf_perpixel(
        self,
        sdf_2d_norm: np.ndarray,
        depth_map: np.ndarray,
        half_extent: int,
        num_slices: int,
        H: int,
        W: int
    ) -> np.ndarray:
        """
        Per-pixel depth-anchored SDF extrusion (Phase 2).

        V2: Uses GAUSSIAN depth profile for smooth falloff.

        Instead of using a single scalar z0 for all pixels, each (x,y) gets
        its own z-center from depth_map[y,x]. This makes the 3D tumor surface
        follow depth contours (tilt/curvature when depth varies spatially).

        The algorithm is vectorized: for each z-slice, we compute per-pixel
        z_dist, z_falloff, and erosion_threshold as 2D arrays.

        Args:
            sdf_2d_norm: Normalized SDF (max interior = 1.0), shape (H, W)
            depth_map: Depth map with values in [0, 1], shape (H, W)
            half_extent: Half-depth in slices (same for all pixels)
            num_slices: Total Z-slices
            H, W: Spatial dimensions

        Returns:
            mask_3d_float: Float mask before thresholding, shape (H, W, D)
        """
        mask_3d_float = np.zeros((H, W, num_slices), dtype=np.float32)

        # Compute per-pixel z-centers from depth map
        # z0_map[y, x] = depth_map[y, x] * (num_slices - 1)
        z0_map = depth_map * (num_slices - 1)
        z0_map = np.clip(z0_map, 0, num_slices - 1)

        # V2: Compute Gaussian sigma for smooth depth profile
        if self.config is not None:
            sigma_z = self.config.compute_depth_sigma(half_extent)
        else:
            sigma_z = max(half_extent / 2.0, 1.0)

        # Allow some tail beyond half_extent for Gaussian
        effective_range = half_extent * 1.5

        for z in range(num_slices):
            # Per-pixel z-distance: |z - z0_map[y, x]|
            z_dist_map = np.abs(z - z0_map)

            # Create mask for pixels within effective depth range
            in_range_mask = z_dist_map <= effective_range

            if not in_range_mask.any():
                # No pixels are within range at this z-slice
                continue

            # V2: GAUSSIAN Z-falloff instead of linear
            # exp(-(z_dist^2) / (2 * sigma^2))
            z_falloff_map = np.exp(-(z_dist_map ** 2) / (2.0 * sigma_z ** 2))

            # Clip very small falloff values for efficiency
            significant_mask = z_falloff_map > 0.01
            in_range_mask = in_range_mask & significant_mask

            if not in_range_mask.any():
                continue

            # Per-pixel erosion threshold
            # erosion_threshold = 1 - z_falloff
            # At z=z0 (z_falloff=1): threshold=0 -> keep full shape
            # As z moves away (z_falloff decreases): threshold increases
            erosion_threshold_map = 1.0 - z_falloff_map

            # Create eroded slice (vectorized)
            # Voxels with SDF > erosion_threshold are kept
            slice_mask = (sdf_2d_norm > erosion_threshold_map).astype(np.float32)

            # Modulate by how much "inside" each voxel is (softer boundaries)
            inside_factor = np.clip(sdf_2d_norm - erosion_threshold_map, 0, 1)
            # Renormalize: divide by (1 - erosion_threshold) with safety clamp
            denom = np.maximum(1.0 - erosion_threshold_map, 0.01)
            inside_factor = inside_factor / denom
            inside_factor = np.clip(inside_factor, 0, 1)

            # Final slice value: combine mask, inside_factor, and z_falloff
            # Only apply where in_range_mask is True (outside range stays 0)
            slice_value = slice_mask * inside_factor * z_falloff_map
            slice_value = np.where(in_range_mask, slice_value, 0.0)

            mask_3d_float[:, :, z] = slice_value

        return mask_3d_float

    def _extrude_gaussian(
        self,
        tumor_mask_2d: np.ndarray,
        z0: float,
        half_extent: int,
        num_slices: int,
        H: int,
        W: int
    ) -> np.ndarray:
        """
        Legacy Gaussian extrusion for comparison.

        This is the old method that produces ellipsoids.

        Args:
            tumor_mask_2d: Binary 2D mask
            z0: Center Z-slice
            half_extent: Half-depth in slices
            num_slices: Total Z-slices
            H, W: Spatial dimensions

        Returns:
            mask_3d_float: Float mask before thresholding
        """
        mask_3d_float = np.zeros((H, W, num_slices), dtype=np.float32)
        base = tumor_mask_2d.astype(np.float32)

        sigma_z = max(1.0, half_extent / 2.0)

        for z in range(num_slices):
            w = np.exp(-((z - z0) ** 2) / (2.0 * sigma_z ** 2))
            mask_3d_float[:, :, z] = base * w

        return mask_3d_float

    def _keep_largest_cc_3d(self, mask_3d: np.ndarray) -> np.ndarray:
        """
        Keep only the largest connected component in a 3D binary mask.

        This removes disconnected artifacts (small blobs) that can appear
        during SDF-based extrusion, especially near the tumor boundary.

        Args:
            mask_3d: 3D binary mask (H, W, D)

        Returns:
            Cleaned mask with only largest connected component
        """
        if not mask_3d.any():
            return mask_3d

        # Label connected components
        labeled, num_features = ndimage_label(mask_3d)

        if num_features <= 1:
            # 0 or 1 component, nothing to clean
            return mask_3d

        # Find largest component by voxel count
        component_sizes = np.bincount(labeled.ravel())
        # component_sizes[0] is background, skip it
        component_sizes[0] = 0
        largest_cc = np.argmax(component_sizes)

        # Keep only largest
        cleaned = (labeled == largest_cc)

        return cleaned

    def _morph_close_3d(
        self,
        mask_3d: np.ndarray,
        radius: int = 1
    ) -> np.ndarray:
        """
        Apply 3D morphological closing for stable thickness.

        Closing fills small holes and gaps, producing more robust tumor shapes.

        Args:
            mask_3d: 3D binary mask
            radius: Structuring element radius (default: 1)

        Returns:
            Closed mask
        """
        if radius <= 0 or not mask_3d.any():
            return mask_3d

        # Use binary_closing with specified iterations
        # iterations approximates structuring element size
        return binary_closing(mask_3d, iterations=radius)


def create_sdf_extruder(**kwargs) -> SDFTumorExtruder:
    """
    Factory function for SDFTumorExtruder.

    Args:
        **kwargs: Arguments passed to SDFTumorExtruder constructor

    Returns:
        SDFTumorExtruder instance
    """
    return SDFTumorExtruder(**kwargs)


# TODO (Phase 2): Add learned shape prior integration
# The SDF extrusion preserves shape but doesn't know about tumor anatomy.
# A VAE trained on BraTS tumor shapes could:
# 1. Take the 2D SDF as input
# 2. Output a plausible 3D SDF conditioned on the 2D shape
# This would produce anatomically realistic tumor shapes.
#
# Interface would be:
#   class LearnedShapeExtruder(SDFTumorExtruder):
#       def __init__(self, vae_checkpoint: Path, ...):
#           self.vae = load_vae(vae_checkpoint)
#
#       def extrude(self, tumor_mask_2d, ...):
#           sdf_2d = self.compute_sdf_2d(tumor_mask_2d)
#           sdf_3d = self.vae.predict_3d(sdf_2d)
#           return sdf_3d > 0
