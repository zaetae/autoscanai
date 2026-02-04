#!/usr/bin/env python3
"""
Explanation Context Builder for Medical LLM Explainer.

Transforms CaseFacts into compact, human-readable bullet points
for inclusion in LLM prompts or reports.

Example output:
  • Pred: glioma (p=0.82), runner-up meningioma (p=0.12)
  • 2D area: 1600 px (~3.2%), centroid: (y=128, x=145)
  • 3D: voxel_count=12500, z_extent=25, efficiency=0.72
  • Quality: motion_detected=False, noise_detected=False
"""

from typing import Optional, Dict, Any, Tuple

from src.case_facts import CaseFacts


def build_explanation_context(
    facts: CaseFacts,
    runner_up: Optional[Tuple[str, float]] = None,
    include_session_info: bool = False,
) -> str:
    """
    Build compact bullet-point context string from CaseFacts.

    Args:
        facts: CaseFacts dataclass with case information
        runner_up: Optional (class_name, confidence) tuple for second-best prediction
        include_session_info: Whether to include scan_id and output_dir

    Returns:
        Multi-line string with bullet points summarizing the case

    Example:
        >>> facts = CaseFacts(predicted_class="glioma", confidence=0.85, area_px=1600)
        >>> print(build_explanation_context(facts))
        • Pred: glioma (p=0.85)
        • 2D area: 1600 px (~unknown%), centroid: unknown
        • 3D: voxel_count=0, z_extent=0, efficiency=unknown
        • Quality: motion=False, noise=False
    """
    lines = []

    # Line 1: Prediction
    lines.append(_format_prediction_line(facts, runner_up))

    # Line 2: 2D metrics
    lines.append(_format_2d_line(facts))

    # Line 3: 3D metrics
    lines.append(_format_3d_line(facts))

    # Line 4: Quality flags
    lines.append(_format_quality_line(facts))

    # Line 5: Volume/spatial (if available)
    volume_line = _format_volume_line(facts)
    if volume_line:
        lines.append(volume_line)

    # Line 6: Session info (optional)
    if include_session_info:
        session_line = _format_session_line(facts)
        if session_line:
            lines.append(session_line)

    return "\n".join(lines)


def _format_prediction_line(
    facts: CaseFacts,
    runner_up: Optional[Tuple[str, float]] = None
) -> str:
    """Format the prediction line with optional runner-up."""
    pred_class = facts.predicted_class or "unknown"
    conf = facts.confidence

    if conf > 0:
        pred_str = f"{pred_class} (p={conf:.2f})"
    else:
        pred_str = f"{pred_class} (p=unknown)"

    # Add runner-up if provided
    if runner_up and runner_up[0] and runner_up[1] is not None:
        runner_class, runner_conf = runner_up
        pred_str += f", runner-up {runner_class} (p={runner_conf:.2f})"

    # Add low confidence warning
    if facts.low_confidence_flag:
        pred_str += " [LOW CONFIDENCE]"

    return f"• Pred: {pred_str}"


def _format_2d_line(facts: CaseFacts) -> str:
    """Format the 2D metrics line."""
    # Area
    area_px = facts.area_px
    if area_px > 0:
        area_str = f"{area_px} px"
    else:
        area_str = "unknown"

    # Area ratio/percentage
    if facts.area_ratio > 0:
        pct_str = f"~{facts.area_ratio * 100:.1f}%"
    elif facts.tumor_percentage > 0:
        pct_str = f"~{facts.tumor_percentage:.1f}%"
    else:
        pct_str = "unknown%"

    # Centroid
    if facts.centroid_2d is not None and len(facts.centroid_2d) >= 2:
        x, y = facts.centroid_2d[0], facts.centroid_2d[1]
        centroid_str = f"(y={y:.0f}, x={x:.0f})"
    else:
        centroid_str = "unknown"

    return f"• 2D area: {area_str} ({pct_str}), centroid: {centroid_str}"


def _format_3d_line(facts: CaseFacts) -> str:
    """Format the 3D metrics line."""
    # Voxel count
    voxel_str = str(facts.voxel_count) if facts.voxel_count > 0 else "unknown"

    # Z extent
    z_extent_str = str(facts.z_extent) if facts.z_extent > 0 else "unknown"

    # Z bounds
    if facts.z_bounds is not None and len(facts.z_bounds) >= 2:
        z_bounds_str = f"[{facts.z_bounds[0]}:{facts.z_bounds[1]}]"
    else:
        z_bounds_str = None

    # Volume efficiency
    if facts.volume_efficiency > 0:
        eff_str = f"{facts.volume_efficiency:.2f}"
    else:
        eff_str = "unknown"

    # Build line
    parts = [f"voxel_count={voxel_str}", f"z_extent={z_extent_str}"]
    if z_bounds_str:
        parts.append(f"z_bounds={z_bounds_str}")
    parts.append(f"efficiency={eff_str}")

    return f"• 3D: {', '.join(parts)}"


def _format_quality_line(facts: CaseFacts) -> str:
    """Format the quality flags line."""
    motion = facts.motion_detected
    noise = facts.noise_detected

    return f"• Quality: motion={motion}, noise={noise}"


def _format_volume_line(facts: CaseFacts) -> Optional[str]:
    """Format volume/spatial metrics line (only if data available)."""
    parts = []

    # Volume in mm³
    if facts.volume_mm3 > 0:
        vol_cm3 = facts.volume_mm3 / 1000.0
        parts.append(f"volume={facts.volume_mm3:.0f}mm³ ({vol_cm3:.2f}cm³)")

    # Dimensions
    if facts.dimensions_mm is not None and any(d > 0 for d in facts.dimensions_mm):
        dims = facts.dimensions_mm
        parts.append(f"dims={dims[0]:.1f}x{dims[1]:.1f}x{dims[2]:.1f}mm")

    # Spacing
    if facts.spacing_mm is not None and any(s > 0 for s in facts.spacing_mm):
        sp = facts.spacing_mm
        parts.append(f"spacing={sp[0]:.2f}x{sp[1]:.2f}x{sp[2]:.2f}mm")

    if parts:
        return f"• Spatial: {', '.join(parts)}"
    return None


def _format_session_line(facts: CaseFacts) -> Optional[str]:
    """Format session info line (only if data available)."""
    parts = []

    if facts.scan_id:
        parts.append(f"scan_id={facts.scan_id}")

    if facts.mode and facts.mode != "unknown":
        parts.append(f"mode={facts.mode}")

    if facts.input_type and facts.input_type != "unknown":
        parts.append(f"input={facts.input_type}")

    if parts:
        return f"• Session: {', '.join(parts)}"
    return None


def build_compact_context(facts: CaseFacts, runner_up: Optional[Tuple[str, float]] = None) -> str:
    """
    Build a single-line compact context string.

    Useful for logging or inline references.

    Args:
        facts: CaseFacts dataclass
        runner_up: Optional runner-up prediction

    Returns:
        Single-line summary string

    Example:
        >>> facts = CaseFacts(predicted_class="glioma", confidence=0.85)
        >>> build_compact_context(facts)
        'glioma(0.85) | 2D:unknown | 3D:0vox | motion=F noise=F'
    """
    # Prediction
    pred = facts.predicted_class or "unknown"
    conf = f"{facts.confidence:.2f}" if facts.confidence > 0 else "?"

    # 2D summary
    if facts.area_px > 0:
        area_2d = f"{facts.area_px}px"
    else:
        area_2d = "unknown"

    # 3D summary
    voxels = f"{facts.voxel_count}vox" if facts.voxel_count > 0 else "0vox"

    # Quality (abbreviated)
    motion = "T" if facts.motion_detected else "F"
    noise = "T" if facts.noise_detected else "F"

    parts = [
        f"{pred}({conf})",
        f"2D:{area_2d}",
        f"3D:{voxels}",
        f"motion={motion} noise={noise}",
    ]

    # Add runner-up if provided
    if runner_up and runner_up[0]:
        ru_conf = f"{runner_up[1]:.2f}" if runner_up[1] is not None else "?"
        parts.insert(1, f"ru:{runner_up[0]}({ru_conf})")

    return " | ".join(parts)


def context_to_dict(facts: CaseFacts, runner_up: Optional[Tuple[str, float]] = None) -> Dict[str, Any]:
    """
    Convert context to a structured dictionary.

    Useful for JSON serialization or template rendering.

    Args:
        facts: CaseFacts dataclass
        runner_up: Optional runner-up prediction

    Returns:
        Dictionary with structured context data
    """
    result = {
        "prediction": {
            "class": facts.predicted_class or "unknown",
            "confidence": facts.confidence if facts.confidence > 0 else None,
            "low_confidence": facts.low_confidence_flag,
        },
        "metrics_2d": {
            "area_px": facts.area_px if facts.area_px > 0 else None,
            "area_ratio": facts.area_ratio if facts.area_ratio > 0 else None,
            "tumor_percentage": facts.tumor_percentage if facts.tumor_percentage > 0 else None,
            "centroid": facts.centroid_2d,
            "threshold_used": facts.threshold_used,
            "components_found": facts.components_found if facts.components_found > 0 else None,
            "kept_components": facts.kept_components if facts.kept_components > 0 else None,
        },
        "metrics_3d": {
            "voxel_count": facts.voxel_count if facts.voxel_count > 0 else None,
            "z_extent": facts.z_extent if facts.z_extent > 0 else None,
            "z_bounds": facts.z_bounds,
            "centroid": facts.centroid_3d,
            "volume_efficiency": facts.volume_efficiency if facts.volume_efficiency > 0 else None,
        },
        "spatial": {
            "volume_mm3": facts.volume_mm3 if facts.volume_mm3 > 0 else None,
            "dimensions_mm": facts.dimensions_mm,
            "spacing_mm": facts.spacing_mm,
        },
        "quality": {
            "motion_detected": facts.motion_detected,
            "noise_detected": facts.noise_detected,
        },
    }

    if runner_up and runner_up[0]:
        result["prediction"]["runner_up"] = {
            "class": runner_up[0],
            "confidence": runner_up[1],
        }

    return result
