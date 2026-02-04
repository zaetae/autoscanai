#!/usr/bin/env python3
"""
CaseFacts: Structured container for all facts about a tumor analysis case.

Collects 2D, 3D, and quality metrics in a single typed structure for:
- Medical LLM explanation generation
- Report generation
- Logging and debugging
- WHO classification layer

All fields have safe defaults so extraction never crashes on missing data.
"""

from dataclasses import dataclass, field, asdict
from typing import Optional, Tuple, Dict, Any, List
import json


@dataclass
class CaseFacts:
    """
    Comprehensive case facts for a tumor analysis session.

    All fields have default values to ensure safe extraction from partial data.

    Attributes:
        # Classification
        predicted_class: Tumor class (glioma, meningioma, pituitary, notumor)
        confidence: Model confidence (0.0 to 1.0)

        # 2D Metrics (from mask postprocessing)
        area_px: Tumor area in pixels
        area_ratio: Tumor area as fraction of image area
        centroid_2d: (x, y) centroid in pixel coordinates
        threshold_used: Threshold used for binarization
        components_found: Number of connected components detected
        kept_components: Number of components kept after filtering

        # 3D Metrics (from volume reconstruction)
        voxel_count: Number of tumor voxels in 3D volume
        z_extent: Number of slices tumor spans
        z_bounds: (z_min, z_max) slice indices
        centroid_3d: (x, y, z) centroid in voxel coordinates
        volume_efficiency: Ratio of actual voxels to bounding box volume

        # Spatial/Physical Metrics
        spacing_mm: (x, y, z) voxel spacing in mm
        dimensions_mm: (A, B, C) tumor dimensions in mm
        volume_mm3: Estimated tumor volume in cubic mm
        tumor_percentage: Tumor area as percentage of analyzed slice

        # Quality Flags
        motion_detected: Whether motion artifact was detected
        noise_detected: Whether excessive noise was detected
        low_confidence_flag: Whether confidence is below threshold (0.6)

        # Session Info
        scan_id: Unique scan identifier
        output_dir: Output directory path
        tumor_type: Same as predicted_class (for compatibility)
        input_type: '2D_jpg', 'nifti_volume', or 'unknown'
        mode: 'atlas-only', 'patient-specific', or 'hybrid'
    """

    # Classification
    predicted_class: str = "unknown"
    confidence: float = 0.0

    # 2D Metrics
    area_px: int = 0
    area_ratio: float = 0.0
    centroid_2d: Optional[Tuple[float, float]] = None
    threshold_used: Optional[float] = None
    components_found: int = 0
    kept_components: int = 0

    # 3D Metrics
    voxel_count: int = 0
    z_extent: int = 0
    z_bounds: Optional[Tuple[int, int]] = None
    centroid_3d: Optional[Tuple[float, float, float]] = None
    volume_efficiency: float = 0.0

    # Spatial/Physical Metrics
    spacing_mm: Optional[Tuple[float, float, float]] = None
    dimensions_mm: Optional[Tuple[float, float, float]] = None
    volume_mm3: float = 0.0
    tumor_percentage: float = 0.0

    # Quality Flags
    motion_detected: bool = False
    noise_detected: bool = False
    low_confidence_flag: bool = False

    # Session Info
    scan_id: Optional[str] = None
    output_dir: Optional[str] = None
    tumor_type: Optional[str] = None  # Alias for predicted_class
    input_type: str = "unknown"
    mode: str = "unknown"

    # Raw status dict (for additional fields not explicitly modeled)
    _raw_status: Dict[str, Any] = field(default_factory=dict, repr=False)

    def __post_init__(self):
        """Post-initialization validation and derived fields."""
        # Set low_confidence_flag based on confidence
        if self.confidence < 0.6:
            self.low_confidence_flag = True

        # Ensure tumor_type is set from predicted_class if not provided
        if self.tumor_type is None:
            self.tumor_type = self.predicted_class

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary, excluding private fields."""
        d = asdict(self)
        d.pop('_raw_status', None)
        return d

    def to_json(self, indent: int = 2) -> str:
        """Convert to JSON string."""
        return json.dumps(self.to_dict(), indent=indent, default=str)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CaseFacts":
        """
        Create CaseFacts from a dictionary.

        Safely extracts fields, using defaults for missing keys.
        Handles None values gracefully by using defaults.
        """
        # Helper to safely get with fallback for None values
        def safe_get(key: str, default: Any, converter=None):
            val = data.get(key)
            if val is None:
                return default
            if converter:
                try:
                    return converter(val)
                except (TypeError, ValueError):
                    return default
            return val

        # Get predicted_class with fallback to tumor_type
        pred_class = data.get("predicted_class")
        if pred_class is None:
            pred_class = data.get("tumor_type", "unknown")
        if pred_class is None:
            pred_class = "unknown"

        # Get tumor_type with fallback to predicted_class
        tumor_type = data.get("tumor_type")
        if tumor_type is None:
            tumor_type = data.get("predicted_class")

        return cls(
            # Classification
            predicted_class=pred_class,
            confidence=safe_get("confidence", 0.0, float),

            # 2D Metrics
            area_px=safe_get("area_px", 0, int),
            area_ratio=safe_get("area_ratio", 0.0, float),
            centroid_2d=_to_tuple(data.get("centroid_2d"), 2),
            threshold_used=data.get("threshold_used"),
            components_found=safe_get("components_found", 0, int),
            kept_components=safe_get("kept_components", 0, int),

            # 3D Metrics
            voxel_count=safe_get("voxel_count", 0, int),
            z_extent=safe_get("z_extent", 0, int),
            z_bounds=_to_tuple(data.get("z_bounds"), 2),
            centroid_3d=_to_tuple(data.get("centroid_3d"), 3),
            volume_efficiency=safe_get("volume_efficiency", 0.0, float),

            # Spatial/Physical Metrics
            spacing_mm=_to_tuple(data.get("spacing_mm"), 3),
            dimensions_mm=_to_tuple(data.get("dimensions_mm"), 3),
            volume_mm3=safe_get("volume_mm3", 0.0, float),
            tumor_percentage=safe_get("tumor_percentage", 0.0, float),

            # Quality Flags
            motion_detected=bool(data.get("motion_detected", False)),
            noise_detected=bool(data.get("noise_detected", False)),
            low_confidence_flag=bool(data.get("low_confidence_flag", False)),

            # Session Info
            scan_id=data.get("scan_id"),
            output_dir=str(data.get("output_dir")) if data.get("output_dir") else None,
            tumor_type=tumor_type,
            input_type=safe_get("input_type", "unknown", str),
            mode=safe_get("mode", "unknown", str),

            # Store raw for reference
            _raw_status=data,
        )


def _to_tuple(val: Any, size: int) -> Optional[Tuple]:
    """
    Safely convert a value to a tuple of specified size.

    Args:
        val: Value to convert (list, tuple, or None)
        size: Expected tuple size

    Returns:
        Tuple of the correct size, or None if conversion fails
    """
    if val is None:
        return None
    try:
        if isinstance(val, (list, tuple)) and len(val) >= size:
            return tuple(val[:size])
        return None
    except (TypeError, ValueError):
        return None


def case_facts_from_session(session_state: Dict[str, Any]) -> CaseFacts:
    """
    Extract CaseFacts from Streamlit session_state.

    This function safely extracts all available facts from session state,
    using defaults for any missing fields. It never crashes on missing data.

    Args:
        session_state: Streamlit session state dict (or dict-like object)

    Returns:
        CaseFacts with all available data populated
    """
    # Helper to safely get from session state
    def get(key: str, default: Any = None) -> Any:
        try:
            return session_state.get(key, default)
        except (AttributeError, TypeError):
            return default

    # Extract stage2_result if available (contains 3D metrics)
    stage2_result = get("stage2_result", {}) or {}

    # Extract 3d_status from result if available
    status_3d = stage2_result.get("3d_status", {}) or {}

    # Extract mask_postprocess from 3d_status if available
    mask_postprocess = status_3d.get("mask_postprocess", {}) or {}

    # Build the facts dict
    facts_dict = {
        # Classification - from session state or stage2_result
        "predicted_class": get("predicted_class", stage2_result.get("tumor_type", "unknown")),
        "confidence": get("confidence", stage2_result.get("confidence", 0.0)),

        # 2D Metrics - from mask_postprocess
        "area_px": mask_postprocess.get("area_px", 0),
        "area_ratio": mask_postprocess.get("area_ratio", 0.0),
        "centroid_2d": mask_postprocess.get("centroid_2d"),
        "threshold_used": mask_postprocess.get("threshold_used"),
        "components_found": mask_postprocess.get("components_found", 0),
        "kept_components": mask_postprocess.get("kept_components", 0),

        # 3D Metrics - from stage2_result or 3d_status
        "voxel_count": stage2_result.get("voxel_count", status_3d.get("voxel_count", 0)),
        "z_extent": stage2_result.get("z_extent", status_3d.get("z_extent", 0)),
        "z_bounds": stage2_result.get("z_bounds", status_3d.get("z_bounds")),
        "centroid_3d": stage2_result.get("centroid_3d", status_3d.get("centroid_3d")),
        "volume_efficiency": stage2_result.get("volume_efficiency", 0.0),

        # Spatial/Physical Metrics
        "spacing_mm": stage2_result.get("spacing_mm", status_3d.get("spacing")),
        "dimensions_mm": get("tumor_dimensions_mm", stage2_result.get("dimensions_mm")),
        "volume_mm3": get("tumor_volume_mm3", stage2_result.get("volume_mm3", 0.0)),
        "tumor_percentage": get("tumor_percentage", stage2_result.get("tumor_percentage", 0.0)),

        # Quality Flags
        "motion_detected": get("motion_detected", get("is_motion", False)),
        "noise_detected": get("noise_detected", get("is_noisy", False)),

        # Session Info
        "scan_id": get("stage2_scan_id"),
        "output_dir": str(get("stage2_output_dir")) if get("stage2_output_dir") else None,
        "tumor_type": status_3d.get("tumor_type", get("predicted_class")),
        "input_type": status_3d.get("input_type_used", "unknown"),
        "mode": status_3d.get("mode", "unknown"),
    }

    return CaseFacts.from_dict(facts_dict)


def case_facts_from_3d_status(
    status: Dict[str, Any],
    predicted_class: str = "unknown",
    confidence: float = 0.0,
    motion_detected: bool = False,
    noise_detected: bool = False,
) -> CaseFacts:
    """
    Extract CaseFacts from a 3d_status.json dictionary.

    Args:
        status: The 3d_status dict (loaded from 3d_status.json)
        predicted_class: Classification result
        confidence: Model confidence
        motion_detected: Motion artifact flag
        noise_detected: Noise flag

    Returns:
        CaseFacts with data from 3d_status
    """
    mask_postprocess = status.get("mask_postprocess", {}) or {}

    facts_dict = {
        "predicted_class": predicted_class,
        "confidence": confidence,
        "tumor_type": status.get("tumor_type", predicted_class),

        # 2D Metrics from mask_postprocess
        "area_px": mask_postprocess.get("area_px", 0),
        "threshold_used": mask_postprocess.get("threshold_used"),
        "components_found": mask_postprocess.get("components_found", 0),
        "kept_components": mask_postprocess.get("kept_components", 0),

        # Quality flags
        "motion_detected": motion_detected,
        "noise_detected": noise_detected,

        # Mode/type info
        "input_type": status.get("input_type_used", "unknown"),
        "mode": status.get("mode", "unknown"),
    }

    return CaseFacts.from_dict(facts_dict)


# Convenience function for quick dict-based creation
def make_case_facts(**kwargs) -> CaseFacts:
    """
    Create CaseFacts with keyword arguments.

    Example:
        facts = make_case_facts(
            predicted_class="glioma",
            confidence=0.92,
            volume_mm3=15000,
            motion_detected=False
        )
    """
    return CaseFacts.from_dict(kwargs)
