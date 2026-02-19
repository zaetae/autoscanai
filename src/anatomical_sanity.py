#!/usr/bin/env python3
"""
Anatomical Sanity Checks for GradCAM Predictions
==================================================

Four pure-function checks that flag anatomically implausible CAM activations:
  1. Skull edge overlap   — CAM activation in the skull boundary zone
  2. CAM center outside   — Center of mass of CAM lies outside brain mask
  3. Tumor area range     — Tumor too small (noise) or too large (artifact)
  4. CAM fragmentation    — Too many disconnected components

Usage:
    from anatomical_sanity import run_anatomical_sanity_checks
    result = run_anatomical_sanity_checks(cam, brain_mask, predicted_class=0)
    if not result.all_passed:
        print(result.worst_severity, [c.message for c in result.checks if not c.passed])

Author: AutoScanAI Team
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Dict, Any, List

import numpy as np
from scipy import ndimage
from skimage.morphology import dilation, disk
from skimage.measure import label, regionprops


# =============================================================================
# DEFAULT CONSTANTS
# =============================================================================

# Skull edge overlap
SKULL_EDGE_DILATION_PX = 10
SKULL_OVERLAP_WARNING = 0.15
SKULL_OVERLAP_CRITICAL = 0.30

# Tumor area range (relative to brain)
TUMOR_AREA_MIN_RATIO = 0.005   # 0.5%
TUMOR_AREA_MAX_WARNING = 0.30  # 30%
TUMOR_AREA_MAX_CRITICAL = 0.50 # 50%

# CAM fragmentation
FRAG_WARNING = 5
FRAG_CRITICAL = 8

# Class index for "notumor"
NOTUMOR_CLASS_IDX = 2


# =============================================================================
# THRESHOLD LOADING
# =============================================================================

# Default path for tuned thresholds (relative to project root)
_DEFAULT_THRESHOLDS_PATH = Path(__file__).resolve().parents[1] / \
    "baselines" / "v1" / "tuned_thresholds.json"


@dataclass
class AnatomicalThresholds:
    """Collection of all tunable thresholds for anatomical sanity checks."""
    skull_edge_dilation_px: int = SKULL_EDGE_DILATION_PX
    skull_overlap_warning: float = SKULL_OVERLAP_WARNING
    skull_overlap_critical: float = SKULL_OVERLAP_CRITICAL
    tumor_area_min_ratio: float = TUMOR_AREA_MIN_RATIO
    tumor_area_max_warning: float = TUMOR_AREA_MAX_WARNING
    tumor_area_max_critical: float = TUMOR_AREA_MAX_CRITICAL
    frag_warning: int = FRAG_WARNING
    frag_critical: int = FRAG_CRITICAL
    cam_threshold: float = 0.5

    def to_dict(self) -> Dict[str, Any]:
        return {
            "skull_edge_dilation_px": self.skull_edge_dilation_px,
            "skull_overlap_warning": self.skull_overlap_warning,
            "skull_overlap_critical": self.skull_overlap_critical,
            "tumor_area_min_ratio": self.tumor_area_min_ratio,
            "tumor_area_max_warning": self.tumor_area_max_warning,
            "tumor_area_max_critical": self.tumor_area_max_critical,
            "frag_warning": self.frag_warning,
            "frag_critical": self.frag_critical,
            "cam_threshold": self.cam_threshold,
        }


def load_tuned_thresholds(
    path: Optional[Path] = None,
) -> AnatomicalThresholds:
    """Load tuned thresholds from a JSON file.

    Args:
        path: Path to tuned_thresholds.json. If None, uses the default
              location at baselines/v1/tuned_thresholds.json.

    Returns:
        AnatomicalThresholds with values from file, falling back to
        defaults for any missing keys.

    Raises:
        FileNotFoundError: If the JSON file does not exist.
    """
    if path is None:
        path = _DEFAULT_THRESHOLDS_PATH
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Tuned thresholds not found: {path}")

    with open(path, "r") as f:
        data = json.load(f)

    return AnatomicalThresholds(
        skull_edge_dilation_px=int(data.get(
            "skull_edge_dilation_px", SKULL_EDGE_DILATION_PX)),
        skull_overlap_warning=float(data.get(
            "skull_overlap_warning", SKULL_OVERLAP_WARNING)),
        skull_overlap_critical=float(data.get(
            "skull_overlap_critical", SKULL_OVERLAP_CRITICAL)),
        tumor_area_min_ratio=float(data.get(
            "tumor_area_min_ratio", TUMOR_AREA_MIN_RATIO)),
        tumor_area_max_warning=float(data.get(
            "tumor_area_max_warning", TUMOR_AREA_MAX_WARNING)),
        tumor_area_max_critical=float(data.get(
            "tumor_area_max_critical", TUMOR_AREA_MAX_CRITICAL)),
        frag_warning=int(data.get("frag_warning", FRAG_WARNING)),
        frag_critical=int(data.get("frag_critical", FRAG_CRITICAL)),
        cam_threshold=float(data.get("cam_threshold", 0.5)),
    )


# =============================================================================
# DATA STRUCTURES
# =============================================================================

@dataclass
class AnatomicalCheckResult:
    """Result of a single anatomical sanity check."""
    name: str           # e.g. "skull_edge_overlap"
    passed: bool        # True if the check found no issue
    severity: str       # "pass", "warning", "fail"
    value: float        # the measured metric value
    threshold: float    # the threshold that triggered
    message: str        # human-readable summary
    details: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "passed": self.passed,
            "severity": self.severity,
            "value": round(self.value, 4),
            "threshold": round(self.threshold, 4),
            "message": self.message,
            "details": self.details,
        }


@dataclass
class AnatomicalSanityResult:
    """Aggregated result of all anatomical sanity checks."""
    all_passed: bool
    checks: List[AnatomicalCheckResult] = field(default_factory=list)
    num_passed: int = 0
    num_warnings: int = 0
    num_failures: int = 0
    worst_severity: str = "pass"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "all_passed": self.all_passed,
            "checks": [c.to_dict() for c in self.checks],
            "num_passed": self.num_passed,
            "num_warnings": self.num_warnings,
            "num_failures": self.num_failures,
            "worst_severity": self.worst_severity,
        }

    @property
    def failed_checks(self) -> List[AnatomicalCheckResult]:
        return [c for c in self.checks if c.severity == "fail"]

    @property
    def warning_checks(self) -> List[AnatomicalCheckResult]:
        return [c for c in self.checks if c.severity == "warning"]


# =============================================================================
# HELPERS
# =============================================================================

def _resize_mask(mask: np.ndarray, target_shape: tuple) -> np.ndarray:
    """Resize a binary mask to target_shape using nearest-neighbor."""
    if mask.shape == target_shape:
        return mask.astype(bool)
    from skimage.transform import resize as sk_resize
    return sk_resize(
        mask.astype(float), target_shape, order=0, preserve_range=True
    ) > 0.5


# =============================================================================
# CHECK 1: Skull Edge Overlap
# =============================================================================

def check_skull_edge_overlap(
    cam: np.ndarray,
    brain_mask: np.ndarray,
    edge_dilation_px: int = SKULL_EDGE_DILATION_PX,
    warning_threshold: float = SKULL_OVERLAP_WARNING,
    critical_threshold: float = SKULL_OVERLAP_CRITICAL,
) -> AnatomicalCheckResult:
    """Check if CAM activation overlaps excessively with the skull edge zone.

    The skull zone is the morphological boundary of the brain mask dilated
    outward.  High CAM activation in this zone suggests the model is looking
    at skull/meninges rather than brain parenchyma.

    Args:
        cam: CAM heatmap (H, W) in [0, 1].
        brain_mask: Binary brain mask (H, W).
        edge_dilation_px: Pixels to dilate the boundary outward.
        warning_threshold: Overlap ratio for warning.
        critical_threshold: Overlap ratio for fail.

    Returns:
        AnatomicalCheckResult.
    """
    brain_mask = _resize_mask(brain_mask, cam.shape)

    # Compute brain boundary via morphological gradient
    selem = disk(2)
    dilated = dilation(brain_mask.astype(np.uint8), selem).astype(bool)
    boundary = dilated & ~brain_mask

    # Expand outward to create skull zone
    if edge_dilation_px > 1:
        skull_zone = dilation(boundary.astype(np.uint8),
                              disk(edge_dilation_px)).astype(bool)
    else:
        skull_zone = boundary

    # Exclude anything inside brain
    skull_zone = skull_zone & ~brain_mask

    # Compute overlap ratio
    total_activation = float(cam.sum())
    if total_activation < 1e-8:
        return AnatomicalCheckResult(
            name="skull_edge_overlap",
            passed=True, severity="pass",
            value=0.0, threshold=warning_threshold,
            message="No CAM activation to check",
        )

    overlap_activation = float((cam * skull_zone.astype(float)).sum())
    overlap_ratio = overlap_activation / total_activation

    if overlap_ratio >= critical_threshold:
        return AnatomicalCheckResult(
            name="skull_edge_overlap",
            passed=False, severity="fail",
            value=overlap_ratio, threshold=critical_threshold,
            message=f"Excessive skull edge overlap ({overlap_ratio:.1%})",
            details=f"CAM activation in skull zone ({overlap_ratio:.1%}) "
                    f"exceeds {critical_threshold:.0%} threshold",
        )
    elif overlap_ratio >= warning_threshold:
        return AnatomicalCheckResult(
            name="skull_edge_overlap",
            passed=False, severity="warning",
            value=overlap_ratio, threshold=warning_threshold,
            message=f"Elevated skull edge overlap ({overlap_ratio:.1%})",
            details=f"CAM activation in skull zone above {warning_threshold:.0%}",
        )
    else:
        return AnatomicalCheckResult(
            name="skull_edge_overlap",
            passed=True, severity="pass",
            value=overlap_ratio, threshold=warning_threshold,
            message=f"Skull edge overlap normal ({overlap_ratio:.1%})",
        )


# =============================================================================
# CHECK 2: CAM Center Outside Brain
# =============================================================================

def check_cam_center_in_brain(
    cam: np.ndarray,
    brain_mask: np.ndarray,
    threshold: float = 0.5,
) -> AnatomicalCheckResult:
    """Check if the center of mass of CAM activation lies within the brain.

    Uses weighted center of mass on thresholded CAM.  If the center falls
    outside the brain mask, localization is anatomically implausible.

    Args:
        cam: CAM heatmap (H, W) in [0, 1].
        brain_mask: Binary brain mask (H, W).
        threshold: Minimum CAM value included in center of mass computation.

    Returns:
        AnatomicalCheckResult.
    """
    brain_mask = _resize_mask(brain_mask, cam.shape)

    cam_thresholded = cam.copy()
    cam_thresholded[cam_thresholded < threshold] = 0

    total_mass = float(cam_thresholded.sum())
    if total_mass < 1e-8:
        return AnatomicalCheckResult(
            name="cam_center_outside_brain",
            passed=True, severity="pass",
            value=0.0, threshold=0.0,
            message="No significant CAM activation to check",
        )

    center = ndimage.center_of_mass(cam_thresholded)
    row = max(0, min(int(round(center[0])), brain_mask.shape[0] - 1))
    col = max(0, min(int(round(center[1])), brain_mask.shape[1] - 1))

    inside = bool(brain_mask[row, col])

    if inside:
        return AnatomicalCheckResult(
            name="cam_center_outside_brain",
            passed=True, severity="pass",
            value=1.0, threshold=0.0,
            message=f"CAM center at ({row},{col}) is inside brain",
        )
    else:
        return AnatomicalCheckResult(
            name="cam_center_outside_brain",
            passed=False, severity="fail",
            value=0.0, threshold=0.0,
            message=f"CAM center at ({row},{col}) is OUTSIDE brain",
            details="Center of mass of CAM activation lies outside "
                    "the brain mask boundary",
        )


# =============================================================================
# CHECK 3: Tumor Area Range
# =============================================================================

def check_tumor_area_range(
    cam: np.ndarray,
    brain_mask: np.ndarray,
    threshold: float = 0.5,
    min_ratio: float = TUMOR_AREA_MIN_RATIO,
    max_warning: float = TUMOR_AREA_MAX_WARNING,
    max_critical: float = TUMOR_AREA_MAX_CRITICAL,
) -> AnatomicalCheckResult:
    """Check if tumor area is within a plausible range relative to brain.

    Too small (<0.5%) suggests noise/artifact.
    Too large (>30–50%) suggests segmentation error.

    Args:
        cam: CAM heatmap (H, W) in [0, 1].
        brain_mask: Binary brain mask (H, W).
        threshold: CAM threshold for tumor area.
        min_ratio: Minimum plausible tumor/brain ratio.
        max_warning: Warning threshold.
        max_critical: Fail threshold.

    Returns:
        AnatomicalCheckResult.
    """
    brain_mask = _resize_mask(brain_mask, cam.shape)

    brain_area = int(brain_mask.sum())
    if brain_area < 1:
        return AnatomicalCheckResult(
            name="tumor_area_range",
            passed=False, severity="fail",
            value=0.0, threshold=min_ratio,
            message="Brain mask is empty",
        )

    tumor_mask = (cam > threshold) & brain_mask
    tumor_area = int(tumor_mask.sum())
    ratio = float(tumor_area / brain_area)

    if tumor_area == 0:
        return AnatomicalCheckResult(
            name="tumor_area_range",
            passed=True, severity="pass",
            value=0.0, threshold=min_ratio,
            message="No tumor pixels above threshold",
        )

    if ratio < min_ratio:
        return AnatomicalCheckResult(
            name="tumor_area_range",
            passed=False, severity="warning",
            value=ratio, threshold=min_ratio,
            message=f"Tumor area too small ({ratio:.2%} of brain)",
            details=f"Below minimum plausible ratio of {min_ratio:.1%}",
        )
    elif ratio >= max_critical:
        return AnatomicalCheckResult(
            name="tumor_area_range",
            passed=False, severity="fail",
            value=ratio, threshold=max_critical,
            message=f"Tumor area implausibly large ({ratio:.0%} of brain)",
            details=f"Exceeds {max_critical:.0%} — likely segmentation error",
        )
    elif ratio >= max_warning:
        return AnatomicalCheckResult(
            name="tumor_area_range",
            passed=False, severity="warning",
            value=ratio, threshold=max_warning,
            message=f"Tumor area very large ({ratio:.0%} of brain)",
            details=f"Exceeds {max_warning:.0%} — review segmentation",
        )
    else:
        return AnatomicalCheckResult(
            name="tumor_area_range",
            passed=True, severity="pass",
            value=ratio, threshold=max_warning,
            message=f"Tumor area plausible ({ratio:.1%} of brain)",
        )


# =============================================================================
# CHECK 4: CAM Fragmentation
# =============================================================================

def check_cam_fragmentation(
    cam: np.ndarray,
    brain_mask: np.ndarray,
    threshold: float = 0.5,
    min_area_px: int = 50,
    warning_threshold: int = FRAG_WARNING,
    critical_threshold: int = FRAG_CRITICAL,
) -> AnatomicalCheckResult:
    """Check if CAM-derived tumor mask is excessively fragmented.

    Many disconnected components suggest noise, not real multi-focal tumors.

    Args:
        cam: CAM heatmap (H, W) in [0, 1].
        brain_mask: Binary brain mask (H, W).
        threshold: CAM binarization threshold.
        min_area_px: Minimum component area to count.
        warning_threshold: Number of components for warning.
        critical_threshold: Number of components for fail.

    Returns:
        AnatomicalCheckResult.
    """
    brain_mask = _resize_mask(brain_mask, cam.shape)

    tumor_mask = (cam > threshold) & brain_mask
    labeled = label(tumor_mask)
    regions = regionprops(labeled)
    significant = [r for r in regions if r.area >= min_area_px]
    n = len(significant)

    if n == 0:
        return AnatomicalCheckResult(
            name="cam_fragmentation",
            passed=True, severity="pass",
            value=0, threshold=warning_threshold,
            message="No significant tumor components",
        )

    if n >= critical_threshold:
        return AnatomicalCheckResult(
            name="cam_fragmentation",
            passed=False, severity="fail",
            value=n, threshold=critical_threshold,
            message=f"CAM extremely fragmented ({n} components)",
            details=f"Exceeds {critical_threshold} components",
        )
    elif n >= warning_threshold:
        return AnatomicalCheckResult(
            name="cam_fragmentation",
            passed=False, severity="warning",
            value=n, threshold=warning_threshold,
            message=f"CAM fragmented ({n} components)",
            details=f"Exceeds {warning_threshold} components",
        )
    else:
        return AnatomicalCheckResult(
            name="cam_fragmentation",
            passed=True, severity="pass",
            value=n, threshold=warning_threshold,
            message=f"CAM cohesive ({n} component(s))",
        )


# =============================================================================
# AGGREGATOR
# =============================================================================

def run_anatomical_sanity_checks(
    cam: np.ndarray,
    brain_mask: np.ndarray,
    cam_threshold: float = 0.5,
    predicted_class: Optional[int] = None,
    thresholds: Optional[AnatomicalThresholds] = None,
) -> AnatomicalSanityResult:
    """Run all four anatomical sanity checks and return aggregated result.

    Args:
        cam: CAM heatmap (H, W) in [0, 1].
        brain_mask: Binary brain mask (H, W).
        cam_threshold: Threshold for binarizing CAM.
        predicted_class: If NOTUMOR_CLASS_IDX (2), skip tumor area check.
        thresholds: Optional AnatomicalThresholds with tuned values.
                    If None, uses module-level default constants.

    Returns:
        AnatomicalSanityResult with all check results aggregated.
    """
    t = thresholds or AnatomicalThresholds()
    checks: List[AnatomicalCheckResult] = []

    # 1. Skull edge overlap
    checks.append(check_skull_edge_overlap(
        cam, brain_mask,
        edge_dilation_px=t.skull_edge_dilation_px,
        warning_threshold=t.skull_overlap_warning,
        critical_threshold=t.skull_overlap_critical,
    ))

    # 2. CAM center outside brain
    checks.append(check_cam_center_in_brain(
        cam, brain_mask, threshold=cam_threshold))

    # 3. Tumor area range (skip for notumor predictions)
    if predicted_class != NOTUMOR_CLASS_IDX:
        checks.append(check_tumor_area_range(
            cam, brain_mask, threshold=cam_threshold,
            min_ratio=t.tumor_area_min_ratio,
            max_warning=t.tumor_area_max_warning,
            max_critical=t.tumor_area_max_critical,
        ))

    # 4. CAM fragmentation
    checks.append(check_cam_fragmentation(
        cam, brain_mask, threshold=cam_threshold,
        warning_threshold=t.frag_warning,
        critical_threshold=t.frag_critical,
    ))

    # Aggregate
    num_passed = sum(1 for c in checks if c.severity == "pass")
    num_warnings = sum(1 for c in checks if c.severity == "warning")
    num_failures = sum(1 for c in checks if c.severity == "fail")

    if num_failures > 0:
        worst = "fail"
    elif num_warnings > 0:
        worst = "warning"
    else:
        worst = "pass"

    return AnatomicalSanityResult(
        all_passed=(num_failures == 0 and num_warnings == 0),
        checks=checks,
        num_passed=num_passed,
        num_warnings=num_warnings,
        num_failures=num_failures,
        worst_severity=worst,
    )
