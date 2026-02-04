#!/usr/bin/env python3
"""
Centralized Reliability Evaluation Module
==========================================

Provides unified reliability assessment for AutoScanAI predictions,
returning a badge (green/yellow/red) with detailed reasons.

Usage:
    from reliability import evaluate_reliability, ReliabilityResult

    result = evaluate_reliability(
        input_mode="2D",
        confidence=0.85,
        cam_status={"has_cam": True, "max_activation": 0.7},
        spacing={"known": True, "values": (1.0, 1.0, 3.0)},
        mask_stats={"component_count": 1, "tumor_ratio": 0.05},
    )

    print(f"Badge: {result.badge}")  # "green", "yellow", "red"
    print(f"Reasons: {result.reasons}")

Author: AutoScanAI Team
Date: January 2025
"""

from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List, Tuple, Union
from enum import Enum


# =============================================================================
# CONSTANTS
# =============================================================================

# Badge colors
BADGE_GREEN = "green"
BADGE_YELLOW = "yellow"
BADGE_RED = "red"

# Confidence thresholds
CONFIDENCE_LOW_THRESHOLD = 0.6
CONFIDENCE_MEDIUM_THRESHOLD = 0.75

# CAM quality thresholds
CAM_MIN_ACTIVATION = 0.3
CAM_WEAK_ACTIVATION = 0.15

# Fragmentation thresholds
FRAGMENTATION_WARNING = 5
FRAGMENTATION_CRITICAL = 10

# Tumor ratio thresholds
TUMOR_RATIO_WARNING = 0.15
TUMOR_RATIO_HIGH = 0.30
TUMOR_RATIO_CRITICAL = 0.50


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class ReliabilityReason:
    """A single reason contributing to the reliability assessment."""
    code: str  # Machine-readable code (e.g., "low_confidence", "no_cam")
    severity: str  # "pass", "warning", "fail"
    message: str  # Human-readable message
    details: Optional[str] = None  # Additional details
    weight: float = 1.0  # Importance weight for score calculation

    def to_dict(self) -> Dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "details": self.details,
            "weight": self.weight,
        }

    def format_bullet(self) -> str:
        """Format as bullet point for display."""
        icon = {"pass": "✓", "warning": "⚠️", "fail": "❌"}.get(self.severity, "•")
        return f"{icon} {self.message}"


@dataclass
class ReliabilityResult:
    """Result of reliability evaluation."""
    # Overall badge
    badge: str  # "green", "yellow", "red"
    label: str  # "High Confidence", "Review Recommended", "Low Confidence"
    score: float  # 0.0 to 1.0

    # Individual reasons
    reasons: List[ReliabilityReason] = field(default_factory=list)

    # Summary counts
    pass_count: int = 0
    warning_count: int = 0
    fail_count: int = 0

    # Formatted reasons for UI
    bullet_reasons: List[str] = field(default_factory=list)

    # CSS color for styling
    css_color: str = "#28a745"  # Default green

    def to_dict(self) -> Dict[str, Any]:
        return {
            "badge": self.badge,
            "color": self.badge,  # Alias for template compatibility
            "label": self.label,
            "score": round(self.score, 2),
            "reasons": [r.to_dict() for r in self.reasons],
            "factors": [{"name": r.code, "status": r.severity} for r in self.reasons],  # Compatibility
            "pass_count": self.pass_count,
            "warning_count": self.warning_count,
            "fail_count": self.fail_count,
            "bullet_reasons": self.bullet_reasons,
            "css_color": self.css_color,
        }

    def format_for_display(self) -> str:
        """Format badge for text display."""
        icon = {"green": "🟢", "yellow": "🟡", "red": "🔴"}.get(self.badge, "⚪")
        lines = [
            f"{icon} {self.label} (score: {self.score:.0%})",
            "",
        ]
        for bullet in self.bullet_reasons:
            lines.append(f"  {bullet}")
        return "\n".join(lines)


# =============================================================================
# INDIVIDUAL CHECKS
# =============================================================================

def _check_confidence(confidence: Optional[float]) -> ReliabilityReason:
    """
    Check prediction confidence level.

    Returns fail if confidence < 0.6, warning if < 0.75, pass otherwise.
    """
    if confidence is None:
        return ReliabilityReason(
            code="confidence_unknown",
            severity="warning",
            message="Confidence score unavailable",
            weight=1.5,
        )

    if confidence < CONFIDENCE_LOW_THRESHOLD:
        return ReliabilityReason(
            code="low_confidence",
            severity="fail",
            message=f"Low confidence ({confidence:.0%})",
            details=f"Confidence {confidence:.1%} is below {CONFIDENCE_LOW_THRESHOLD:.0%} threshold",
            weight=1.5,
        )

    if confidence < CONFIDENCE_MEDIUM_THRESHOLD:
        return ReliabilityReason(
            code="moderate_confidence",
            severity="warning",
            message=f"Moderate confidence ({confidence:.0%})",
            details=f"Consider additional review",
            weight=1.5,
        )

    return ReliabilityReason(
        code="high_confidence",
        severity="pass",
        message=f"High confidence ({confidence:.0%})",
        weight=1.5,
    )


def _check_input_mode(
    input_mode: Optional[str],
    extrusion_blocked: bool = False,
) -> ReliabilityReason:
    """
    Check input mode for 2D projection / synthetic extrusion.

    2D inputs result in synthetic 3D extrusion which reduces reliability.
    """
    if input_mode is None:
        return ReliabilityReason(
            code="input_mode_unknown",
            severity="warning",
            message="Input type unknown",
            weight=2.0,
        )

    # Normalize input mode string
    mode_lower = str(input_mode).lower()
    is_2d = mode_lower in ("2d", "2d_jpg", "two_d", "inputmode.two_d")

    if is_2d:
        if extrusion_blocked:
            return ReliabilityReason(
                code="2d_extrusion_blocked",
                severity="fail",
                message="2D projection - synthetic extrusion blocked",
                details="3D tumor mesh skipped due to 2D input (non-diagnostic)",
                weight=2.5,
            )
        return ReliabilityReason(
            code="2d_projection",
            severity="fail",
            message="2D projection (synthetic extrusion)",
            details="Volume extruded from single slice - not a true 3D scan",
            weight=2.5,
        )

    return ReliabilityReason(
        code="3d_volume",
        severity="pass",
        message="Real 3D volume",
        details="True volumetric data",
        weight=2.5,
    )


def _check_spacing(
    spacing: Optional[Dict[str, Any]],
) -> ReliabilityReason:
    """
    Check if voxel spacing metadata is known.

    Unknown spacing means volume measurements in mm³ are unavailable.
    """
    if spacing is None:
        return ReliabilityReason(
            code="spacing_unknown",
            severity="fail",
            message="Voxel spacing unknown",
            details="Volume measurements in mm³ unavailable",
            weight=1.0,
        )

    # Handle dict format
    if isinstance(spacing, dict):
        is_known = spacing.get("known", False) or spacing.get("is_known", False)
        values = spacing.get("values") or spacing.get("spacing")
    else:
        # Assume it's a tuple/list of spacing values
        is_known = spacing is not None
        values = spacing

    if not is_known:
        return ReliabilityReason(
            code="spacing_unknown",
            severity="fail",
            message="Voxel spacing unknown",
            details="Volume measurements in mm³ unavailable",
            weight=1.0,
        )

    return ReliabilityReason(
        code="spacing_known",
        severity="pass",
        message="Voxel spacing known",
        details=f"Spacing: {values}" if values else None,
        weight=1.0,
    )


def _check_cam_status(
    cam_status: Optional[Dict[str, Any]],
) -> ReliabilityReason:
    """
    Check CAM (Class Activation Map) quality.

    Returns fail if no CAM data, warning if weak activation, pass otherwise.
    """
    if cam_status is None:
        return ReliabilityReason(
            code="no_cam",
            severity="fail",
            message="No CAM data available",
            details="GradCAM visualization not computed",
            weight=1.5,
        )

    has_cam = cam_status.get("has_cam", False)
    if not has_cam:
        return ReliabilityReason(
            code="no_cam",
            severity="fail",
            message="No CAM data available",
            weight=1.5,
        )

    max_activation = cam_status.get("max_activation")
    coverage = cam_status.get("coverage")

    if max_activation is not None:
        if max_activation < CAM_WEAK_ACTIVATION:
            return ReliabilityReason(
                code="very_weak_cam",
                severity="fail",
                message="Very weak CAM activation",
                details=f"Max activation: {max_activation:.2f} (expected >{CAM_MIN_ACTIVATION:.2f})",
                weight=1.5,
            )

        if max_activation < CAM_MIN_ACTIVATION:
            return ReliabilityReason(
                code="weak_cam",
                severity="warning",
                message="Weak CAM activation",
                details=f"Max activation: {max_activation:.2f}",
                weight=1.5,
            )

    if coverage is not None and coverage < 0.01:
        return ReliabilityReason(
            code="low_cam_coverage",
            severity="warning",
            message="Low CAM coverage",
            details=f"Coverage: {coverage:.1%} of image",
            weight=1.5,
        )

    return ReliabilityReason(
        code="good_cam",
        severity="pass",
        message="Good CAM activation",
        details=f"Max: {max_activation:.2f}" if max_activation else None,
        weight=1.5,
    )


def _check_fragmentation(
    mask_stats: Optional[Dict[str, Any]],
) -> ReliabilityReason:
    """
    Check tumor mask fragmentation (connected components).

    Single cohesive tumor is ideal. Multiple fragmented regions may indicate
    noise or segmentation issues.
    """
    if mask_stats is None:
        return ReliabilityReason(
            code="mask_unknown",
            severity="warning",
            message="Mask statistics unavailable",
            weight=2.0,
        )

    num_components = mask_stats.get("component_count", 0)

    if num_components == 0:
        return ReliabilityReason(
            code="no_tumor",
            severity="fail",
            message="No tumor detected",
            details="Segmentation mask is empty",
            weight=2.0,
        )

    if num_components >= FRAGMENTATION_CRITICAL:
        return ReliabilityReason(
            code="highly_fragmented",
            severity="fail",
            message="Highly fragmented segmentation",
            details=f"{num_components} disconnected regions detected",
            weight=2.0,
        )

    if num_components >= FRAGMENTATION_WARNING:
        return ReliabilityReason(
            code="fragmented",
            severity="warning",
            message="Fragmented segmentation",
            details=f"{num_components} regions (consider reviewing threshold)",
            weight=2.0,
        )

    if num_components > 1:
        return ReliabilityReason(
            code="multiple_regions",
            severity="pass",
            message=f"Multiple tumor regions ({num_components})",
            weight=2.0,
        )

    return ReliabilityReason(
        code="single_tumor",
        severity="pass",
        message="Single cohesive tumor",
        weight=2.0,
    )


def _check_tumor_ratio(
    mask_stats: Optional[Dict[str, Any]],
) -> ReliabilityReason:
    """
    Check tumor/brain ratio for sanity.

    Very high ratios likely indicate segmentation errors.
    """
    if mask_stats is None:
        return ReliabilityReason(
            code="ratio_unknown",
            severity="warning",
            message="Tumor ratio check not performed",
            weight=1.5,
        )

    tumor_ratio = mask_stats.get("tumor_ratio")

    if tumor_ratio is None:
        return ReliabilityReason(
            code="ratio_unknown",
            severity="warning",
            message="Tumor ratio unavailable",
            weight=1.5,
        )

    if tumor_ratio >= TUMOR_RATIO_CRITICAL:
        return ReliabilityReason(
            code="ratio_critical",
            severity="fail",
            message=f"Tumor ratio critically high ({tumor_ratio:.0%})",
            details="Likely segmentation error",
            weight=1.5,
        )

    if tumor_ratio >= TUMOR_RATIO_HIGH:
        return ReliabilityReason(
            code="ratio_high",
            severity="fail",
            message=f"Tumor ratio too high ({tumor_ratio:.0%})",
            details="Review segmentation threshold",
            weight=1.5,
        )

    if tumor_ratio >= TUMOR_RATIO_WARNING:
        return ReliabilityReason(
            code="ratio_elevated",
            severity="warning",
            message=f"Elevated tumor ratio ({tumor_ratio:.0%})",
            weight=1.5,
        )

    return ReliabilityReason(
        code="ratio_normal",
        severity="pass",
        message=f"Tumor ratio reasonable ({tumor_ratio:.1%})",
        weight=1.5,
    )


# =============================================================================
# MAIN EVALUATION FUNCTION
# =============================================================================

def evaluate_reliability(
    input_mode: Optional[str] = None,
    confidence: Optional[float] = None,
    cam_status: Optional[Dict[str, Any]] = None,
    spacing: Optional[Union[Dict[str, Any], Tuple[float, float, float]]] = None,
    mask_stats: Optional[Dict[str, Any]] = None,
    extrusion_blocked: bool = False,
    include_confidence_check: bool = True,
    include_input_mode_check: bool = True,
    include_spacing_check: bool = True,
    include_cam_check: bool = True,
    include_fragmentation_check: bool = True,
    include_ratio_check: bool = True,
) -> ReliabilityResult:
    """
    Evaluate overall reliability of a prediction.

    Checks multiple factors and returns a badge (green/yellow/red) with
    detailed reasons for the assessment.

    Args:
        input_mode: Input type ("2D", "3D", "2D_jpg", "nifti_volume", etc.)
        confidence: Model prediction confidence (0.0 to 1.0)
        cam_status: CAM quality info dict with keys:
            - has_cam: bool
            - max_activation: float (0-1)
            - coverage: float (fraction of image)
        spacing: Voxel spacing info dict with keys:
            - known/is_known: bool
            - values/spacing: tuple (x, y, z) in mm
        mask_stats: Mask statistics dict with keys:
            - component_count: int
            - tumor_ratio: float (tumor/brain ratio)
        extrusion_blocked: Whether 3D extrusion was blocked due to 2D input
        include_*_check: Flags to enable/disable specific checks

    Returns:
        ReliabilityResult with badge, label, score, and detailed reasons

    Reasons checked:
        1. Low confidence (< 0.6) -> fail
        2. 2D projection / synthetic extrusion blocked -> fail
        3. Voxel spacing unknown -> fail
        4. No CAM data -> fail
        5. Mask fragmented (>=10 components) -> fail, (>=5) -> warning
        6. Single cohesive tumor -> pass
        7. Tumor ratio sanity (>=50% critical, >=30% high, >=15% warning)
    """
    reasons: List[ReliabilityReason] = []

    # Run enabled checks
    if include_confidence_check:
        reasons.append(_check_confidence(confidence))

    if include_input_mode_check:
        reasons.append(_check_input_mode(input_mode, extrusion_blocked))

    if include_spacing_check:
        reasons.append(_check_spacing(spacing))

    if include_cam_check:
        reasons.append(_check_cam_status(cam_status))

    if include_fragmentation_check:
        reasons.append(_check_fragmentation(mask_stats))

    if include_ratio_check:
        reasons.append(_check_tumor_ratio(mask_stats))

    # Count by severity
    pass_count = sum(1 for r in reasons if r.severity == "pass")
    warning_count = sum(1 for r in reasons if r.severity == "warning")
    fail_count = sum(1 for r in reasons if r.severity == "fail")

    # Compute weighted score
    total_weight = sum(r.weight for r in reasons)
    if total_weight > 0:
        score_sum = sum(
            r.weight * (1.0 if r.severity == "pass" else 0.5 if r.severity == "warning" else 0.0)
            for r in reasons
        )
        score = score_sum / total_weight
    else:
        score = 0.0

    # Determine badge and label
    if fail_count > 0 or score < 0.5:
        badge = BADGE_RED
        label = "Low Confidence"
        css_color = "#dc3545"
    elif warning_count > 1 or score < 0.75:
        badge = BADGE_YELLOW
        label = "Review Recommended"
        css_color = "#ffc107"
    else:
        badge = BADGE_GREEN
        label = "High Confidence"
        css_color = "#28a745"

    # Generate bullet reasons (prioritize issues)
    bullet_reasons = []

    # Add failures first
    for r in reasons:
        if r.severity == "fail":
            bullet_reasons.append(f"❌ {r.message}")

    # Add warnings
    for r in reasons:
        if r.severity == "warning":
            bullet_reasons.append(f"⚠️ {r.message}")

    # Add passes (abbreviated if many)
    passes = [r for r in reasons if r.severity == "pass"]
    if len(passes) <= 3:
        for r in passes:
            bullet_reasons.append(f"✓ {r.message}")
    else:
        bullet_reasons.append(f"✓ {len(passes)} checks passed")

    return ReliabilityResult(
        badge=badge,
        label=label,
        score=score,
        reasons=reasons,
        pass_count=pass_count,
        warning_count=warning_count,
        fail_count=fail_count,
        bullet_reasons=bullet_reasons,
        css_color=css_color,
    )


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def evaluate_2d_reliability(
    confidence: Optional[float] = None,
    cam_status: Optional[Dict[str, Any]] = None,
    mask_stats: Optional[Dict[str, Any]] = None,
) -> ReliabilityResult:
    """
    Evaluate reliability for 2D prediction (single slice).

    Simplified version that skips spacing and extrusion checks.
    """
    return evaluate_reliability(
        input_mode="2D",
        confidence=confidence,
        cam_status=cam_status,
        mask_stats=mask_stats,
        include_input_mode_check=False,  # Skip - always 2D
        include_spacing_check=False,  # Not applicable for 2D
    )


def evaluate_3d_reliability(
    input_mode: str = "3D",
    confidence: Optional[float] = None,
    cam_status: Optional[Dict[str, Any]] = None,
    spacing: Optional[Dict[str, Any]] = None,
    mask_stats: Optional[Dict[str, Any]] = None,
    extrusion_blocked: bool = False,
) -> ReliabilityResult:
    """
    Evaluate reliability for 3D reconstruction.

    Full evaluation including spacing and extrusion checks.
    """
    return evaluate_reliability(
        input_mode=input_mode,
        confidence=confidence,
        cam_status=cam_status,
        spacing=spacing,
        mask_stats=mask_stats,
        extrusion_blocked=extrusion_blocked,
    )


def get_badge_emoji(badge: str) -> str:
    """Get emoji for badge color."""
    return {"green": "🟢", "yellow": "🟡", "red": "🔴"}.get(badge, "⚪")


def get_badge_css_class(badge: str) -> str:
    """Get CSS class for badge color."""
    return {
        "green": "badge-success",
        "yellow": "badge-warning",
        "red": "badge-danger",
    }.get(badge, "badge-secondary")


# =============================================================================
# MODULE EXPORTS
# =============================================================================

__all__ = [
    # Constants
    "BADGE_GREEN",
    "BADGE_YELLOW",
    "BADGE_RED",
    # Data classes
    "ReliabilityReason",
    "ReliabilityResult",
    # Main functions
    "evaluate_reliability",
    "evaluate_2d_reliability",
    "evaluate_3d_reliability",
    # Helpers
    "get_badge_emoji",
    "get_badge_css_class",
]
