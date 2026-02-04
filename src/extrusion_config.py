#!/usr/bin/env python3
"""
Unified Configuration for Tumor Extrusion

This module centralizes all thresholds and parameters used across the
2D→3D tumor extrusion pipeline to ensure consistency.

Previously, different stages used different thresholds:
- GradCAM mask binarization: 0.5 (in project_tumor_to_3d)
- Mesh extraction: 0.15 (in extract_tumor_mesh)
- Tumor volume detection: 0.3 (in various places)

Now all thresholds come from this single config.

Author: AutoScanAI Team
"""

from dataclasses import dataclass, field
from typing import Tuple, Optional, Dict, Any
import numpy as np


@dataclass
class ExtrusionConfig:
    """
    Unified configuration for tumor extrusion pipeline.

    This centralizes all thresholds, scaling factors, and parameters
    to ensure consistency across the pipeline.
    """

    # =====================================================================
    # MASK BINARIZATION THRESHOLDS
    # =====================================================================
    # Threshold for converting GradCAM/heatmap to binary 2D mask
    mask_binarization_threshold: float = 0.4

    # =====================================================================
    # TUMOR VOLUME OCCUPANCY THRESHOLDS
    # =====================================================================
    # Threshold for detecting tumor presence in 3D volume
    # Used for: counting voxels, finding centroid, measuring extent
    tumor_occupancy_threshold: float = 0.3

    # =====================================================================
    # MESH EXTRACTION THRESHOLDS
    # =====================================================================
    # Threshold for marching cubes mesh extraction from tumor volume
    mesh_extraction_threshold: float = 0.2

    # =====================================================================
    # EXTRUSION DEPTH PARAMETERS
    # =====================================================================
    # Maximum fraction of volume depth tumor can occupy
    max_depth_extent: float = 0.4

    # Minimum number of slices for any tumor (prevents single-slice artifacts)
    min_depth_slices: int = 3

    # =====================================================================
    # AREA-DEPENDENT THICKNESS SCALING
    # =====================================================================
    # How much 2D mask area affects 3D thickness
    # Higher values = larger 2D tumors produce thicker 3D volumes
    area_thickness_scale: float = 0.5

    # Minimum thickness factor (prevents too-thin tumors for small masks)
    min_thickness_factor: float = 0.3

    # Maximum thickness factor (prevents excessive depth for large masks)
    max_thickness_factor: float = 1.0

    # Area ratio thresholds for scaling
    small_tumor_area_ratio: float = 0.01  # Below this = small tumor
    large_tumor_area_ratio: float = 0.15  # Above this = large tumor

    # =====================================================================
    # CONFIDENCE-BASED MODULATION
    # =====================================================================
    # Enable confidence-based thickness modulation
    use_confidence_modulation: bool = True

    # Confidence threshold below which tumor thickness is reduced
    low_confidence_threshold: float = 0.5

    # Minimum thickness multiplier for low-confidence predictions
    low_confidence_thickness_factor: float = 0.6

    # High confidence threshold (above this, full thickness used)
    high_confidence_threshold: float = 0.85

    # Flag tumors with confidence below this for review
    confidence_flag_threshold: float = 0.4

    # =====================================================================
    # GAUSSIAN DEPTH PROFILE
    # =====================================================================
    # Sigma for Gaussian Z-profile (as fraction of half_extent)
    # 0.5 = standard Gaussian, lower = sharper falloff
    depth_profile_sigma_factor: float = 0.5

    # Minimum sigma in slices (prevents too-sharp transitions)
    min_depth_sigma_slices: float = 1.0

    # =====================================================================
    # MORPHOLOGICAL OPERATIONS
    # =====================================================================
    # 3D smoothing sigma (x, y, z)
    smoothing_sigma: Tuple[float, float, float] = (0.5, 0.5, 1.0)

    # Final threshold after smoothing
    post_smoothing_threshold: float = 0.3

    # Morphological closing iterations
    closing_iterations: int = 1

    # Morphological opening iterations (only for thick tumors)
    opening_iterations: int = 1

    # Minimum half_extent to apply opening (prevents thin tumor erasure)
    min_half_extent_for_opening: int = 3

    # =====================================================================
    # CONNECTED COMPONENT CLEANUP
    # =====================================================================
    # Keep only largest connected component
    cleanup_connected_components: bool = True

    # Minimum voxels to keep component (smaller are removed)
    min_component_voxels: int = 50

    # =====================================================================
    # TUMOR TYPE ADJUSTMENTS
    # =====================================================================
    # Per-tumor-type depth ratio multipliers
    tumor_type_depth_factors: Dict[str, float] = field(default_factory=lambda: {
        'glioma': 1.0,       # Gliomas can be deep/infiltrative
        'meningioma': 0.7,   # Meningiomas more surface-attached
        'pituitary': 0.8,    # Pituitary tumors are compact
        'notumor': 0.0       # No tumor
    })

    # Per-tumor-type smoothing adjustments
    tumor_type_smoothing_factors: Dict[str, Tuple[float, float, float]] = field(
        default_factory=lambda: {
            'glioma': (1.5, 1.5, 1.0),      # More XY smoothing for diffuse boundaries
            'meningioma': (1.0, 1.0, 0.8),  # Sharper boundaries
            'pituitary': (0.8, 0.8, 0.8),   # Compact, less smoothing
            'notumor': (0.0, 0.0, 0.0)
        }
    )

    def get_tumor_depth_factor(self, tumor_type: str) -> float:
        """Get depth factor for tumor type."""
        return self.tumor_type_depth_factors.get(
            tumor_type.lower(),
            self.tumor_type_depth_factors['glioma']
        )

    def get_tumor_smoothing(self, tumor_type: str) -> Tuple[float, float, float]:
        """Get smoothing sigma for tumor type."""
        base_smoothing = self.tumor_type_smoothing_factors.get(
            tumor_type.lower(),
            self.tumor_type_smoothing_factors['glioma']
        )
        # Combine with global smoothing
        return tuple(
            b * s for b, s in zip(base_smoothing, self.smoothing_sigma)
        )

    def compute_area_thickness_factor(self, area_ratio: float) -> float:
        """
        Compute thickness factor based on 2D mask area ratio.

        Args:
            area_ratio: 2D mask area / total image area (0 to 1)

        Returns:
            Thickness multiplier (min_thickness_factor to max_thickness_factor)
        """
        if area_ratio <= self.small_tumor_area_ratio:
            # Small tumor: use minimum thickness
            return self.min_thickness_factor
        elif area_ratio >= self.large_tumor_area_ratio:
            # Large tumor: use maximum thickness
            return self.max_thickness_factor
        else:
            # Linear interpolation
            t = (area_ratio - self.small_tumor_area_ratio) / (
                self.large_tumor_area_ratio - self.small_tumor_area_ratio
            )
            return self.min_thickness_factor + t * (
                self.max_thickness_factor - self.min_thickness_factor
            )

    def compute_confidence_factor(
        self,
        confidence: float,
        return_flag: bool = False
    ) -> float:
        """
        Compute thickness factor based on model confidence.

        Low confidence predictions get thinner extrusions to reduce
        false positive impact.

        Args:
            confidence: Model prediction confidence (0 to 1)
            return_flag: If True, also return whether to flag for review

        Returns:
            Thickness multiplier (low_confidence_thickness_factor to 1.0)
            Optionally: (multiplier, should_flag) tuple
        """
        if not self.use_confidence_modulation:
            return (1.0, False) if return_flag else 1.0

        should_flag = confidence < self.confidence_flag_threshold

        if confidence >= self.high_confidence_threshold:
            factor = 1.0
        elif confidence <= self.low_confidence_threshold:
            factor = self.low_confidence_thickness_factor
        else:
            # Linear interpolation
            t = (confidence - self.low_confidence_threshold) / (
                self.high_confidence_threshold - self.low_confidence_threshold
            )
            factor = self.low_confidence_thickness_factor + t * (
                1.0 - self.low_confidence_thickness_factor
            )

        return (factor, should_flag) if return_flag else factor

    def compute_depth_sigma(self, half_extent: int) -> float:
        """
        Compute Gaussian sigma for depth profile.

        Args:
            half_extent: Half of the tumor depth extent in slices

        Returns:
            Sigma in slices for Gaussian Z-profile
        """
        sigma = self.depth_profile_sigma_factor * half_extent
        return max(sigma, self.min_depth_sigma_slices)

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary for serialization."""
        return {
            'mask_binarization_threshold': self.mask_binarization_threshold,
            'tumor_occupancy_threshold': self.tumor_occupancy_threshold,
            'mesh_extraction_threshold': self.mesh_extraction_threshold,
            'max_depth_extent': self.max_depth_extent,
            'min_depth_slices': self.min_depth_slices,
            'area_thickness_scale': self.area_thickness_scale,
            'use_confidence_modulation': self.use_confidence_modulation,
            'low_confidence_threshold': self.low_confidence_threshold,
            'depth_profile_sigma_factor': self.depth_profile_sigma_factor,
            'smoothing_sigma': list(self.smoothing_sigma),
            'cleanup_connected_components': self.cleanup_connected_components
        }


# Default configuration instance
DEFAULT_EXTRUSION_CONFIG = ExtrusionConfig()


def get_extrusion_config(**overrides) -> ExtrusionConfig:
    """
    Get extrusion config with optional overrides.

    Args:
        **overrides: Config parameters to override

    Returns:
        ExtrusionConfig instance
    """
    if not overrides:
        return DEFAULT_EXTRUSION_CONFIG

    # Create new config with overrides
    return ExtrusionConfig(**overrides)
