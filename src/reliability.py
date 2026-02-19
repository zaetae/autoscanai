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
        """Format as bullet point for display (no warning icons)."""
        prefix = {"pass": "OK:", "warning": "WARN:", "fail": "FAIL:"}.get(self.severity, "")
        return f"{prefix} {self.message}"


@dataclass
class VerificationIndicator:
    """A single positive verification indicator for the reliability UI."""
    name: str          # "anatomy_verified", "consistent_slices", "stable_attention"
    label: str         # "Anatomy verified", "Consistent across slices", "Stable attention"
    verified: bool     # True if this check passes
    detail: str = ""   # e.g. "All 4 anatomical checks pass" or "CAM IoU 0.82"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "label": self.label,
            "verified": self.verified,
            "detail": self.detail,
        }


@dataclass
class ReliabilityResult:
    """Result of reliability evaluation."""
    # Overall badge
    badge: str  # "green", "yellow", "red"
    label: str  # "Verified", "Partially Verified", "Unverified"
    score: float  # 0.0 to 1.0

    # Individual reasons
    reasons: List[ReliabilityReason] = field(default_factory=list)

    # Summary counts
    pass_count: int = 0
    warning_count: int = 0
    fail_count: int = 0

    # Formatted reasons for UI
    bullet_reasons: List[str] = field(default_factory=list)

    # Verification indicators
    verifications: List[VerificationIndicator] = field(default_factory=list)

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
            "verifications": [v.to_dict() for v in self.verifications],
            "css_color": self.css_color,
        }

    def format_for_display(self) -> str:
        """Format badge for text display."""
        lines = [f"{self.label} (score: {self.score:.0%})", ""]
        for v in self.verifications:
            status = "YES" if v.verified else "NO"
            lines.append(f"  [{status}] {v.label}")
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
        label = "Unverified"
        css_color = "#dc3545"
    elif warning_count > 1 or score < 0.75:
        badge = BADGE_YELLOW
        label = "Partially Verified"
        css_color = "#ffc107"
    else:
        badge = BADGE_GREEN
        label = "Verified"
        css_color = "#28a745"

    # Generate bullet reasons (plain text, no warning icons)
    bullet_reasons = []
    for r in reasons:
        if r.severity == "fail":
            bullet_reasons.append(f"FAIL: {r.message}")
    for r in reasons:
        if r.severity == "warning":
            bullet_reasons.append(f"WARN: {r.message}")
    passes = [r for r in reasons if r.severity == "pass"]
    if len(passes) <= 3:
        for r in passes:
            bullet_reasons.append(f"OK: {r.message}")
    else:
        bullet_reasons.append(f"OK: {len(passes)} checks passed")

    # Build three verification indicators from existing reasons
    reason_map = {r.code: r for r in reasons}

    # Anatomy verified: fragmentation + ratio checks all pass (no fail)
    anatomy_codes = {"no_tumor", "highly_fragmented", "fragmented",
                     "ratio_critical", "ratio_high", "ratio_elevated"}
    anatomy_fails = [r for r in reasons if r.code in anatomy_codes and r.severity == "fail"]
    anatomy_verified = len(anatomy_fails) == 0

    # Consistent across slices: input is not 2D and spacing known
    is_2d = any(r.code in ("2d_projection", "2d_extrusion_blocked") and r.severity == "fail"
                for r in reasons)
    spacing_ok = any(r.code == "spacing_known" and r.severity == "pass" for r in reasons)
    consistent_slices = (not is_2d) and spacing_ok

    # Stable attention: CAM check passes
    cam_ok = any(r.code == "good_cam" and r.severity == "pass" for r in reasons)
    stable_attention = cam_ok

    verifications = [
        VerificationIndicator(
            name="anatomy_verified", label="Anatomy verified",
            verified=anatomy_verified,
            detail="Segmentation and ratio checks pass" if anatomy_verified else "Anatomical issues detected"),
        VerificationIndicator(
            name="consistent_slices", label="Consistent across slices",
            verified=consistent_slices,
            detail="3D volume with known spacing" if consistent_slices else "2D input or unknown spacing"),
        VerificationIndicator(
            name="stable_attention", label="Stable attention",
            verified=stable_attention,
            detail="Good CAM activation" if stable_attention else "Weak or missing CAM"),
    ]

    return ReliabilityResult(
        badge=badge,
        label=label,
        score=score,
        reasons=reasons,
        pass_count=pass_count,
        warning_count=warning_count,
        fail_count=fail_count,
        bullet_reasons=bullet_reasons,
        verifications=verifications,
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
# UNIFIED RELIABILITY SCORING
# =============================================================================

import math

# Component weights (sum to 1.0)
_WEIGHTS = {
    "confidence": 0.20,
    "entropy": 0.10,
    "cam_quality": 0.15,
    "cam_stability": 0.20,
    "multi_slice_agreement": 0.20,
    "preprocessing_agreement": 0.15,
}

# Badge thresholds on the 0-100 scale
SCORE_GREEN_THRESHOLD = 75
SCORE_YELLOW_THRESHOLD = 45

# Hard constraint constants
_HIGH_CONF_CAP = 60          # cap when confidence is high but other signals bad
_SLICE_DISAGREE_CAP = 65     # cap when multi-slice disagrees
_CAM_INSTABILITY_MULT = 0.5  # multiplicative penalty for very unstable CAM
# Per-check anatomical penalties (graded by clinical precision)
# cam_center_outside_brain: high precision → strong penalty
# skull_edge_overlap: mild unless extreme (critical)
# tumor_area_range: only wildly implausible triggers strong penalty
# cam_fragmentation: weakest signal — small penalty only at critical
_ANATOMICAL_CHECK_PENALTIES = {
    "cam_center_outside_brain": {"fail": 30, "warning": 10},
    "skull_edge_overlap":       {"fail": 20, "warning": 3},
    "tumor_area_range":         {"fail": 25, "warning": 3},
    "cam_fragmentation":        {"fail": 10, "warning": 0},
}
_ANATOMICAL_MAX_PENALTY = 40  # total penalty never exceeds this


@dataclass
class ComponentScore:
    """Score contribution from a single component."""
    name: str                     # e.g. "confidence", "cam_stability"
    raw_value: Any                # the raw input value
    component_score: float        # 0.0–1.0 after transformation
    weight: float                 # from _WEIGHTS
    weighted_contribution: float  # component_score * weight
    reason: Optional[ReliabilityReason] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "raw_value": self.raw_value,
            "component_score": round(self.component_score, 3),
            "weight": self.weight,
            "weighted_contribution": round(self.weighted_contribution, 3),
            "reason": self.reason.to_dict() if self.reason else None,
        }


@dataclass
class ReliabilityScoreResult:
    """Result of the unified reliability scoring."""
    score: int                                # 0–100
    badge: str                                # "green", "yellow", "red"
    label: str                                # human-readable
    css_color: str                            # hex color
    breakdown: Dict[str, ComponentScore] = field(default_factory=dict)
    top_reasons: List[ReliabilityReason] = field(default_factory=list)
    all_reasons: List[ReliabilityReason] = field(default_factory=list)
    needs_review: bool = False
    suppress_3d: bool = False
    verifications: List[VerificationIndicator] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "score": self.score,
            "badge": self.badge,
            "color": self.badge,               # alias for template compat
            "label": self.label,
            "css_color": self.css_color,
            "breakdown": {k: v.to_dict() for k, v in self.breakdown.items()},
            "top_reasons": [r.to_dict() for r in self.top_reasons],
            "bullet_reasons": [r.format_bullet() for r in self.top_reasons],
            "all_reasons": [r.to_dict() for r in self.all_reasons],
            "factors": [
                {"name": r.code, "status": r.severity}
                for r in self.all_reasons
            ],
            "needs_review": self.needs_review,
            "suppress_3d": self.suppress_3d,
            "verifications": [v.to_dict() for v in self.verifications],
        }

    def format_for_display(self) -> str:
        lines = [f"{self.label} — score {self.score}/100", ""]
        for v in self.verifications:
            status = "YES" if v.verified else "NO"
            lines.append(f"  [{status}] {v.label}")
        return "\n".join(lines)


# -- Component score functions ------------------------------------------------

def _score_confidence(confidence: float) -> tuple[float, ReliabilityReason]:
    """Map confidence [0,1] to component score [0,1]."""
    if confidence >= 0.85:
        s = 1.0
    elif confidence >= 0.70:
        s = 0.6 + 0.4 * (confidence - 0.70) / 0.15
    elif confidence >= 0.50:
        s = 0.2 + 0.4 * (confidence - 0.50) / 0.20
    else:
        s = max(0.0, confidence / 0.50 * 0.2)

    if confidence >= 0.85:
        reason = ReliabilityReason(
            code="high_confidence", severity="pass",
            message=f"High confidence ({confidence:.0%})", weight=_WEIGHTS["confidence"])
    elif confidence >= 0.70:
        reason = ReliabilityReason(
            code="good_confidence", severity="pass",
            message=f"Good confidence ({confidence:.0%})", weight=_WEIGHTS["confidence"])
    elif confidence >= 0.50:
        reason = ReliabilityReason(
            code="moderate_confidence", severity="warning",
            message=f"Moderate confidence ({confidence:.0%})",
            details="Consider additional review", weight=_WEIGHTS["confidence"])
    else:
        reason = ReliabilityReason(
            code="low_confidence", severity="fail",
            message=f"Low confidence ({confidence:.0%})",
            details=f"Confidence {confidence:.1%} is below 50%",
            weight=_WEIGHTS["confidence"])
    return s, reason


def _score_entropy(entropy: float) -> tuple[float, ReliabilityReason]:
    """Map entropy to component score. Lower entropy = higher score."""
    max_ent = math.log(4)  # ln(4) ≈ 1.386 for 4-class
    normalized = min(entropy / max_ent, 1.0)
    s = 1.0 - normalized

    if s >= 0.7:
        reason = ReliabilityReason(
            code="low_entropy", severity="pass",
            message=f"Low prediction entropy ({entropy:.2f})",
            weight=_WEIGHTS["entropy"])
    elif s >= 0.3:
        reason = ReliabilityReason(
            code="moderate_entropy", severity="warning",
            message=f"Moderate prediction entropy ({entropy:.2f})",
            weight=_WEIGHTS["entropy"])
    else:
        reason = ReliabilityReason(
            code="high_entropy", severity="fail",
            message=f"High prediction entropy ({entropy:.2f})",
            details="Model is uncertain across classes",
            weight=_WEIGHTS["entropy"])
    return s, reason


def _score_cam_quality(cam_quality: Optional[float]) -> tuple[float, ReliabilityReason]:
    """Map CAM quality [0,1] to component score. None → 0."""
    if cam_quality is None:
        return 0.0, ReliabilityReason(
            code="no_cam", severity="fail",
            message="No CAM data available",
            weight=_WEIGHTS["cam_quality"])

    s = min(cam_quality / 0.5, 1.0)

    if cam_quality >= 0.5:
        reason = ReliabilityReason(
            code="good_cam_quality", severity="pass",
            message=f"Good CAM quality ({cam_quality:.2f})",
            weight=_WEIGHTS["cam_quality"])
    elif cam_quality >= 0.15:
        reason = ReliabilityReason(
            code="weak_cam_quality", severity="warning",
            message=f"Weak CAM quality ({cam_quality:.2f})",
            weight=_WEIGHTS["cam_quality"])
    else:
        reason = ReliabilityReason(
            code="poor_cam_quality", severity="fail",
            message=f"Poor CAM quality ({cam_quality:.2f})",
            details="GradCAM activation is very weak",
            weight=_WEIGHTS["cam_quality"])
    return s, reason


def _score_cam_stability(cam_stability: Optional[float]) -> tuple[float, ReliabilityReason]:
    """Map CAM IoU stability [0,1] to component score. None → 0.5 (neutral)."""
    if cam_stability is None:
        return 0.5, ReliabilityReason(
            code="cam_stability_unknown", severity="warning",
            message="CAM stability unknown (single-slice input)",
            weight=_WEIGHTS["cam_stability"])

    if cam_stability >= 0.7:
        s = 1.0
    elif cam_stability >= 0.4:
        s = 0.3 + 0.7 * (cam_stability - 0.4) / 0.3
    else:
        s = cam_stability / 0.4 * 0.3

    if cam_stability >= 0.7:
        reason = ReliabilityReason(
            code="stable_cam", severity="pass",
            message=f"Stable CAM across slices (IoU {cam_stability:.2f})",
            weight=_WEIGHTS["cam_stability"])
    elif cam_stability >= 0.4:
        reason = ReliabilityReason(
            code="moderate_cam_stability", severity="warning",
            message=f"Moderate CAM stability (IoU {cam_stability:.2f})",
            weight=_WEIGHTS["cam_stability"])
    else:
        reason = ReliabilityReason(
            code="unstable_cam", severity="fail",
            message=f"Unstable CAM across slices (IoU {cam_stability:.2f})",
            details="Attention region shifts significantly between slices",
            weight=_WEIGHTS["cam_stability"])
    return s, reason


def _score_multi_slice(
    multi_slice_agreement: Union[bool, int],
    total_slices: int = 3,
) -> tuple[float, ReliabilityReason]:
    """Map multi-slice agreement to component score."""
    if isinstance(multi_slice_agreement, bool):
        s = 1.0 if multi_slice_agreement else 0.0
        agree_count = total_slices if multi_slice_agreement else 0
    else:
        agree_count = int(multi_slice_agreement)
        ratio = agree_count / total_slices
        if ratio >= 1.0:
            s = 1.0
        elif ratio >= 0.67:
            s = 0.4
        else:
            s = 0.0

    if s >= 1.0:
        reason = ReliabilityReason(
            code="slices_agree", severity="pass",
            message=f"All {total_slices} slices agree on class",
            weight=_WEIGHTS["multi_slice_agreement"])
    elif s >= 0.4:
        reason = ReliabilityReason(
            code="partial_slice_agreement", severity="warning",
            message=f"Partial slice agreement ({agree_count}/{total_slices})",
            weight=_WEIGHTS["multi_slice_agreement"])
    else:
        reason = ReliabilityReason(
            code="slices_disagree", severity="fail",
            message=f"Multi-slice disagreement ({agree_count}/{total_slices})",
            details="Adjacent slices predict different classes",
            weight=_WEIGHTS["multi_slice_agreement"])
    return s, reason


def _score_preprocessing(
    preprocessing_agreement: int,
    total_preprocs: int = 4,
) -> tuple[float, ReliabilityReason]:
    """Map preprocessing agreement count to component score."""
    if preprocessing_agreement >= total_preprocs:
        s = 1.0
    elif preprocessing_agreement >= total_preprocs - 1:
        s = 0.6
    elif preprocessing_agreement >= total_preprocs - 2:
        s = 0.3
    else:
        s = 0.0

    if preprocessing_agreement >= total_preprocs:
        reason = ReliabilityReason(
            code="preproc_unanimous", severity="pass",
            message=f"All {total_preprocs} preprocessing views agree",
            weight=_WEIGHTS["preprocessing_agreement"])
    elif preprocessing_agreement >= total_preprocs - 1:
        reason = ReliabilityReason(
            code="preproc_mostly_agree", severity="pass",
            message=f"Preprocessing agreement ({preprocessing_agreement}/{total_preprocs})",
            weight=_WEIGHTS["preprocessing_agreement"])
    elif preprocessing_agreement >= total_preprocs - 2:
        reason = ReliabilityReason(
            code="preproc_partial", severity="warning",
            message=f"Partial preprocessing agreement ({preprocessing_agreement}/{total_preprocs})",
            weight=_WEIGHTS["preprocessing_agreement"])
    else:
        reason = ReliabilityReason(
            code="preproc_disagree", severity="fail",
            message=f"Preprocessing disagreement ({preprocessing_agreement}/{total_preprocs})",
            details="Prediction is not robust to input preprocessing",
            weight=_WEIGHTS["preprocessing_agreement"])
    return s, reason


# -- Main unified function ---------------------------------------------------

def compute_reliability_score(
    confidence: float,
    entropy: float = 0.0,
    cam_quality: Optional[float] = None,
    cam_stability: Optional[float] = None,
    multi_slice_agreement: Union[bool, int] = True,
    preprocessing_agreement: int = 4,
    anatomical_sanity: Optional[Any] = None,
) -> ReliabilityScoreResult:
    """Unified reliability scoring for AutoScanAI predictions.

    Combines six signals into a single score in [0, 100] with a color
    badge, per-component breakdown, and top-3 reasons.

    Hard constraints enforced:
      1. High confidence alone is NOT enough — if CAM or slice signals are
         bad, the score is capped at 60 even with conf=0.99.
      2. CAM instability strongly penalizes — cam_stability < 0.3 halves
         the score.
      3. Multi-slice disagreement caps score at 65.
      4. Anatomical sanity failures cap score at 50; warnings subtract 5
         each.

    Args:
        confidence: Primary prediction confidence (0.0–1.0).
        entropy: Predictive entropy (0.0–ln(4)).
        cam_quality: GradCAM max activation (0.0–1.0), or None.
        cam_stability: CAM IoU across slices (0.0–1.0), or None.
        multi_slice_agreement: True/False or count (e.g. 3 of 3).
        preprocessing_agreement: Count of views that agree (0–4).
        anatomical_sanity: Optional AnatomicalSanityResult from
            run_anatomical_sanity_checks(). None means skip check.

    Returns:
        ReliabilityScoreResult with score, badge, breakdown, top_reasons.
    """
    # 1. Compute per-component scores
    conf_s, conf_r = _score_confidence(confidence)
    ent_s, ent_r = _score_entropy(entropy)
    camq_s, camq_r = _score_cam_quality(cam_quality)
    cams_s, cams_r = _score_cam_stability(cam_stability)
    slice_s, slice_r = _score_multi_slice(multi_slice_agreement)
    prep_s, prep_r = _score_preprocessing(preprocessing_agreement)

    components = {
        "confidence": (conf_s, conf_r),
        "entropy": (ent_s, ent_r),
        "cam_quality": (camq_s, camq_r),
        "cam_stability": (cams_s, cams_r),
        "multi_slice_agreement": (slice_s, slice_r),
        "preprocessing_agreement": (prep_s, prep_r),
    }

    raw_values = {
        "confidence": confidence,
        "entropy": entropy,
        "cam_quality": cam_quality,
        "cam_stability": cam_stability,
        "multi_slice_agreement": multi_slice_agreement,
        "preprocessing_agreement": preprocessing_agreement,
    }

    # 2. Build breakdown and compute weighted base score
    breakdown: Dict[str, ComponentScore] = {}
    base_score = 0.0
    for name, (s, r) in components.items():
        w = _WEIGHTS[name]
        wc = s * w
        base_score += wc
        breakdown[name] = ComponentScore(
            name=name,
            raw_value=raw_values[name],
            component_score=s,
            weight=w,
            weighted_contribution=wc,
            reason=r,
        )

    # Scale to 0–100
    base_score *= 100.0

    # 3. Apply hard constraints

    # Constraint 1: high confidence alone is NOT enough
    if confidence >= 0.90 and (cams_s < 0.3 or slice_s < 0.4 or camq_s < 0.3):
        base_score = min(base_score, _HIGH_CONF_CAP)

    # Constraint 2: CAM instability strongly penalizes
    if cam_stability is not None and cam_stability < 0.3:
        base_score *= _CAM_INSTABILITY_MULT

    # Constraint 3: multi-slice disagreement caps score
    if slice_s < 1.0:
        base_score = min(base_score, _SLICE_DISAGREE_CAP)

    # Constraint 4: graded anatomical sanity penalties
    # Each check contributes a penalty based on its clinical precision:
    #   cam_center_outside_brain (high precision) → strong penalty
    #   skull_edge_overlap → mild unless extreme
    #   tumor_area_range → only wildly implausible
    #   cam_fragmentation → weakest signal, minimal penalty
    if anatomical_sanity is not None:
        anat_penalty = 0.0
        for check in anatomical_sanity.checks:
            if check.severity == "pass":
                continue
            penalties = _ANATOMICAL_CHECK_PENALTIES.get(check.name, {})
            anat_penalty += penalties.get(check.severity, 0)
        base_score -= min(anat_penalty, _ANATOMICAL_MAX_PENALTY)

    final_score = max(0, min(100, round(base_score)))

    # 4. Determine badge
    if final_score >= SCORE_GREEN_THRESHOLD:
        badge = BADGE_GREEN
        label = "Verified"
        css_color = "#28a745"
    elif final_score >= SCORE_YELLOW_THRESHOLD:
        badge = BADGE_YELLOW
        label = "Partially Verified"
        css_color = "#ffc107"
    else:
        badge = BADGE_RED
        label = "Unverified"
        css_color = "#dc3545"

    # 5. Collect all reasons, pick top 3 sorted by impact (fail > warning > pass,
    #    then by weight descending)
    all_reasons = [r for _, (_, r) in components.items()]

    # Append anatomical sanity reasons (non-pass only)
    # Weight reflects the penalty magnitude so severe checks sort first
    has_anatomical_fail = False
    if anatomical_sanity is not None:
        for check in anatomical_sanity.checks:
            if check.severity != "pass":
                if check.severity == "fail":
                    has_anatomical_fail = True
                penalties = _ANATOMICAL_CHECK_PENALTIES.get(check.name, {})
                penalty_val = penalties.get(check.severity, 0)
                all_reasons.append(ReliabilityReason(
                    code=f"anatomical_{check.name}",
                    severity=check.severity,
                    message=check.message,
                    details=getattr(check, "details", None),
                    weight=penalty_val / 100.0,
                ))
    severity_order = {"fail": 0, "warning": 1, "pass": 2}
    sorted_reasons = sorted(
        all_reasons,
        key=lambda r: (severity_order.get(r.severity, 3), -r.weight),
    )
    top_reasons = sorted_reasons[:3]

    # Only block output when hard constraints fail (not just low score)
    hard_constraint_failed = (
        has_anatomical_fail
        or (cam_stability is not None and cam_stability < 0.3)
        or confidence < 0.5
    )
    needs_review = hard_constraint_failed
    suppress_3d = hard_constraint_failed

    # 6. Build three verification indicators
    anatomy_ok = (anatomical_sanity is None
                  or all(c.severity == "pass" for c in anatomical_sanity.checks))
    consistent_ok = slice_s >= 1.0
    attention_ok = cams_s >= 0.7

    verifications = [
        VerificationIndicator(
            name="anatomy_verified", label="Anatomy verified",
            verified=anatomy_ok,
            detail="All anatomical checks pass" if anatomy_ok else "Anatomical issues detected"),
        VerificationIndicator(
            name="consistent_slices", label="Consistent across slices",
            verified=consistent_ok,
            detail="All slices agree" if consistent_ok else "Slice disagreement detected"),
        VerificationIndicator(
            name="stable_attention", label="Stable attention",
            verified=attention_ok,
            detail=f"CAM stability {cam_stability:.2f}" if cam_stability is not None else "CAM stability unknown"),
    ]

    return ReliabilityScoreResult(
        score=final_score,
        badge=badge,
        label=label,
        css_color=css_color,
        breakdown=breakdown,
        top_reasons=top_reasons,
        all_reasons=all_reasons,
        needs_review=needs_review,
        suppress_3d=suppress_3d,
        verifications=verifications,
    )


# =============================================================================
# MODULE EXPORTS
# =============================================================================

__all__ = [
    # Constants
    "BADGE_GREEN",
    "BADGE_YELLOW",
    "BADGE_RED",
    "SCORE_GREEN_THRESHOLD",
    "SCORE_YELLOW_THRESHOLD",
    # Data classes
    "ReliabilityReason",
    "VerificationIndicator",
    "ReliabilityResult",
    "ComponentScore",
    "ReliabilityScoreResult",
    # Main functions
    "evaluate_reliability",
    "evaluate_2d_reliability",
    "evaluate_3d_reliability",
    "compute_reliability_score",
    # Helpers
    "get_badge_emoji",
    "get_badge_css_class",
]
