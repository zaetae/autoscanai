"""
CAM Quality Gate Module
========================

Implements a strict quality gate for GradCAM outputs to determine if the
localization is reliable enough for downstream tasks (tumor mask creation,
3D reconstruction, volume measurements).

If the gate fails, the tumor mask should NOT be used for measurements/3D.

Author: AutoScanAI Team
Date: February 2026
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List, Tuple
from enum import Enum


# =============================================================================
# CONFIGURABLE THRESHOLDS
# =============================================================================

# All quality gate thresholds in one place for easy tuning
QUALITY_GATE_THRESHOLDS = {
    # Classification-based rejection
    "reject_classifications": ["problematic_diffuse", "skull_background"],

    # Metric thresholds (gate FAILS if ANY condition is violated)
    "max_entropy": 12.0,           # bits - reject if entropy > this (too diffuse)
    "max_coverage_percent": 40.0,  # % - reject if coverage > this (too spread out)
    "min_peakiness": 1.8,          # ratio - reject if peakiness < this (not focused)
    "max_component_count": 5,      # count - reject if components > this (fragmented)

    # Edge/center ratio thresholds (if available)
    "max_edge_activation_ratio": 0.35,  # reject if edge_ratio > this (skull/background)
    "min_center_activation_ratio": 0.5, # reject if center_ratio < this (not centered)

    # Confidence threshold (optional, from model prediction)
    "min_confidence": 0.7,         # reject if confidence < this
}


class QualityGateStatus(Enum):
    """Result of quality gate evaluation."""
    PASSED = "passed"
    FAILED = "failed"


@dataclass
class QualityGateResult:
    """
    Result of CAM quality gate evaluation.

    Attributes:
        status: PASSED or FAILED
        classification: CAM classification (looks_ok, problematic_diffuse, etc.)
        reasons: List of reasons why the gate failed (empty if passed)
        metrics: Dict of computed metrics
        localization_reliable: True if tumor mask can be used for measurements
        recommendation: Human-readable recommendation
    """
    status: QualityGateStatus
    classification: str
    reasons: List[str] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)
    localization_reliable: bool = True
    recommendation: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status.value,
            "classification": self.classification,
            "reasons": self.reasons,
            "metrics": self.metrics,
            "localization_reliable": self.localization_reliable,
            "recommendation": self.recommendation,
        }

    @property
    def passed(self) -> bool:
        return self.status == QualityGateStatus.PASSED


# =============================================================================
# METRIC COMPUTATION
# =============================================================================

def compute_cam_quality_metrics(
    cam: np.ndarray,
    threshold: float = 0.3,
    edge_margin: float = 0.15,
) -> Dict[str, float]:
    """
    Compute all metrics needed for quality gate evaluation.

    Args:
        cam: Normalized CAM heatmap (H, W) in [0, 1]
        threshold: Threshold for binary mask
        edge_margin: Fraction of image considered "edge" (0.15 = outer 15%)

    Returns:
        Dict with metrics: coverage_percent, peakiness, entropy,
        component_count, edge_activation_ratio, center_activation_ratio
    """
    from scipy import ndimage

    # Normalize if needed
    if cam.max() > 1:
        cam = cam / cam.max()

    h, w = cam.shape

    # Coverage: % of pixels above threshold
    active_mask = cam > threshold
    coverage_percent = float(active_mask.sum() / cam.size * 100)

    # Peakiness: max / mean of active regions
    active_values = cam[active_mask]
    if len(active_values) > 0:
        peakiness = float(cam.max() / (active_values.mean() + 1e-8))
    else:
        peakiness = 0.0

    # Entropy: spatial distribution entropy
    flat = cam.flatten()
    if flat.sum() > 0:
        prob = flat / flat.sum()
        prob_nonzero = prob[prob > 1e-10]
        entropy = float(-np.sum(prob_nonzero * np.log2(prob_nonzero)))
    else:
        entropy = 0.0

    # Component count
    try:
        from skimage.measure import label, regionprops
        labeled = label(active_mask)
        regions = regionprops(labeled)
        component_count = len(regions)
        largest_component_area = max(r.area for r in regions) if regions else 0
    except ImportError:
        # Fallback using scipy
        labeled, component_count = ndimage.label(active_mask)
        largest_component_area = 0

    # Edge/center activation ratios
    margin_h = int(h * edge_margin)
    margin_w = int(w * edge_margin)

    edge_mask = np.zeros_like(cam, dtype=bool)
    edge_mask[:margin_h, :] = True   # Top
    edge_mask[-margin_h:, :] = True  # Bottom
    edge_mask[:, :margin_w] = True   # Left
    edge_mask[:, -margin_w:] = True  # Right

    total_activation = cam.sum() + 1e-8
    edge_activation = cam[edge_mask].sum()
    center_activation = cam[~edge_mask].sum()

    edge_activation_ratio = float(edge_activation / total_activation)
    center_activation_ratio = float(center_activation / total_activation)

    return {
        "coverage_percent": coverage_percent,
        "peakiness": peakiness,
        "entropy": entropy,
        "component_count": component_count,
        "largest_component_area": largest_component_area,
        "edge_activation_ratio": edge_activation_ratio,
        "center_activation_ratio": center_activation_ratio,
    }


def classify_cam_quality(metrics: Dict[str, float], confidence: float = 1.0) -> str:
    """
    Classify CAM quality based on metrics.

    Args:
        metrics: Dict from compute_cam_quality_metrics()
        confidence: Model prediction confidence (0-1)

    Returns:
        Classification string: 'looks_ok', 'problematic_diffuse',
        'skull_background', or 'unknown'
    """
    coverage = metrics["coverage_percent"]
    peakiness = metrics["peakiness"]
    edge_ratio = metrics["edge_activation_ratio"]
    center_ratio = metrics["center_activation_ratio"]
    entropy = metrics["entropy"]

    # Skull/background: high edge activation
    if edge_ratio > 0.35:
        return "skull_background"

    # Diffuse: high coverage, low peakiness
    if coverage > 40 and peakiness < 2.0:
        return "problematic_diffuse"

    # Also diffuse if very high entropy
    if entropy > 12 and coverage > 30:
        return "problematic_diffuse"

    # Looks OK: moderate coverage, reasonable focus, centered, confident
    if (5 <= coverage <= 40 and
        peakiness > 1.8 and
        center_ratio > 0.55 and
        confidence > 0.85):
        return "looks_ok"

    # Also OK if good peakiness and lower coverage (focused)
    if (peakiness > 2.0 and
        coverage < 30 and
        edge_ratio < 0.25 and
        confidence > 0.8):
        return "looks_ok"

    # Also OK if very focused
    if peakiness > 3.0 and coverage < 25:
        return "looks_ok"

    return "unknown"


# =============================================================================
# QUALITY GATE EVALUATION
# =============================================================================

def evaluate_quality_gate(
    cam: np.ndarray,
    confidence: float = 1.0,
    threshold: float = 0.3,
    thresholds: Optional[Dict[str, Any]] = None,
) -> QualityGateResult:
    """
    Evaluate CAM quality gate to determine if localization is reliable.

    Args:
        cam: Normalized CAM heatmap (H, W) in [0, 1]
        confidence: Model prediction confidence (0-1)
        threshold: Threshold for binary mask computation
        thresholds: Custom thresholds dict (uses QUALITY_GATE_THRESHOLDS if None)

    Returns:
        QualityGateResult with status, reasons, and recommendation
    """
    # Use default thresholds if not provided
    gate_thresholds = thresholds or QUALITY_GATE_THRESHOLDS

    # Compute metrics
    metrics = compute_cam_quality_metrics(cam, threshold=threshold)

    # Get classification
    classification = classify_cam_quality(metrics, confidence)

    # Check gate conditions
    reasons = []

    # 1. Classification-based rejection
    reject_classes = gate_thresholds.get("reject_classifications", [])
    if classification in reject_classes:
        reasons.append(f"CAM classification is '{classification}'")

    # 2. Entropy check
    max_entropy = gate_thresholds.get("max_entropy", 12.0)
    if metrics["entropy"] > max_entropy:
        reasons.append(f"Entropy {metrics['entropy']:.1f} > {max_entropy} (too diffuse)")

    # 3. Coverage check
    max_coverage = gate_thresholds.get("max_coverage_percent", 40.0)
    if metrics["coverage_percent"] > max_coverage:
        reasons.append(f"Coverage {metrics['coverage_percent']:.1f}% > {max_coverage}% (too spread)")

    # 4. Peakiness check
    min_peakiness = gate_thresholds.get("min_peakiness", 1.8)
    if metrics["peakiness"] < min_peakiness:
        reasons.append(f"Peakiness {metrics['peakiness']:.2f} < {min_peakiness} (not focused)")

    # 5. Component count check
    max_components = gate_thresholds.get("max_component_count", 5)
    if metrics["component_count"] > max_components:
        reasons.append(f"Components {metrics['component_count']} > {max_components} (fragmented)")

    # 6. Edge activation check (if threshold is set)
    max_edge_ratio = gate_thresholds.get("max_edge_activation_ratio")
    if max_edge_ratio and metrics["edge_activation_ratio"] > max_edge_ratio:
        reasons.append(f"Edge ratio {metrics['edge_activation_ratio']:.2f} > {max_edge_ratio} (skull/background)")

    # 7. Center activation check (if threshold is set)
    min_center_ratio = gate_thresholds.get("min_center_activation_ratio")
    if min_center_ratio and metrics["center_activation_ratio"] < min_center_ratio:
        reasons.append(f"Center ratio {metrics['center_activation_ratio']:.2f} < {min_center_ratio} (not centered)")

    # 8. Confidence check (if threshold is set)
    min_confidence = gate_thresholds.get("min_confidence")
    if min_confidence and confidence < min_confidence:
        reasons.append(f"Confidence {confidence:.2f} < {min_confidence}")

    # Determine status
    passed = len(reasons) == 0
    status = QualityGateStatus.PASSED if passed else QualityGateStatus.FAILED

    # Generate recommendation
    if passed:
        recommendation = "CAM localization is reliable. Tumor mask can be used for measurements and 3D reconstruction."
    else:
        recommendation = (
            "CAM localization is unreliable. Tumor mask should NOT be used for volume "
            "measurements or 3D reconstruction. Results marked as low reliability."
        )

    return QualityGateResult(
        status=status,
        classification=classification,
        reasons=reasons,
        metrics=metrics,
        localization_reliable=passed,
        recommendation=recommendation,
    )


def evaluate_quality_gate_from_stats(
    cam_stats: Dict[str, Any],
    confidence: float = 1.0,
    thresholds: Optional[Dict[str, Any]] = None,
) -> QualityGateResult:
    """
    Evaluate quality gate from pre-computed CAM stats dict.

    This is useful when stats are already computed elsewhere (e.g., cam_visualization.py).

    Args:
        cam_stats: Dict with keys like 'coverage_percent', 'entropy', 'component_count', etc.
        confidence: Model prediction confidence
        thresholds: Custom thresholds dict

    Returns:
        QualityGateResult
    """
    gate_thresholds = thresholds or QUALITY_GATE_THRESHOLDS

    # Extract metrics from stats dict (handle different key names)
    metrics = {
        "coverage_percent": cam_stats.get("coverage_percent", cam_stats.get("coverage", 0)),
        "peakiness": cam_stats.get("peakiness", 0),
        "entropy": cam_stats.get("entropy", 0),
        "component_count": cam_stats.get("component_count", 1),
        "largest_component_area": cam_stats.get("largest_component_area", 0),
        "edge_activation_ratio": cam_stats.get("edge_activation_ratio", 0),
        "center_activation_ratio": cam_stats.get("center_activation_ratio", 1),
    }

    # Get or compute classification
    classification = cam_stats.get("classification")
    if not classification:
        classification = classify_cam_quality(metrics, confidence)

    # Check gate conditions (same logic as evaluate_quality_gate)
    reasons = []

    reject_classes = gate_thresholds.get("reject_classifications", [])
    if classification in reject_classes:
        reasons.append(f"CAM classification is '{classification}'")

    max_entropy = gate_thresholds.get("max_entropy", 12.0)
    if metrics["entropy"] > max_entropy:
        reasons.append(f"Entropy {metrics['entropy']:.1f} > {max_entropy} (too diffuse)")

    max_coverage = gate_thresholds.get("max_coverage_percent", 40.0)
    if metrics["coverage_percent"] > max_coverage:
        reasons.append(f"Coverage {metrics['coverage_percent']:.1f}% > {max_coverage}% (too spread)")

    min_peakiness = gate_thresholds.get("min_peakiness", 1.8)
    if metrics["peakiness"] < min_peakiness:
        reasons.append(f"Peakiness {metrics['peakiness']:.2f} < {min_peakiness} (not focused)")

    max_components = gate_thresholds.get("max_component_count", 5)
    if metrics["component_count"] > max_components:
        reasons.append(f"Components {metrics['component_count']} > {max_components} (fragmented)")

    max_edge_ratio = gate_thresholds.get("max_edge_activation_ratio")
    if max_edge_ratio and metrics["edge_activation_ratio"] > max_edge_ratio:
        reasons.append(f"Edge ratio {metrics['edge_activation_ratio']:.2f} > {max_edge_ratio}")

    min_center_ratio = gate_thresholds.get("min_center_activation_ratio")
    if min_center_ratio and metrics["center_activation_ratio"] < min_center_ratio:
        reasons.append(f"Center ratio {metrics['center_activation_ratio']:.2f} < {min_center_ratio}")

    min_confidence = gate_thresholds.get("min_confidence")
    if min_confidence and confidence < min_confidence:
        reasons.append(f"Confidence {confidence:.2f} < {min_confidence}")

    passed = len(reasons) == 0
    status = QualityGateStatus.PASSED if passed else QualityGateStatus.FAILED

    if passed:
        recommendation = "CAM localization is reliable for measurements and 3D."
    else:
        recommendation = "CAM localization unreliable. Volume/3D features disabled."

    return QualityGateResult(
        status=status,
        classification=classification,
        reasons=reasons,
        metrics=metrics,
        localization_reliable=passed,
        recommendation=recommendation,
    )


# =============================================================================
# MODULE EXPORTS
# =============================================================================

__all__ = [
    "QUALITY_GATE_THRESHOLDS",
    "QualityGateStatus",
    "QualityGateResult",
    "compute_cam_quality_metrics",
    "classify_cam_quality",
    "evaluate_quality_gate",
    "evaluate_quality_gate_from_stats",
]


# =============================================================================
# DEMO / TEST
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("CAM Quality Gate - Demo")
    print("=" * 70)

    # Create synthetic test cases
    np.random.seed(42)
    size = 224

    # Case 1: Good CAM - focused activation in center
    print("\n[Case 1] Good CAM - focused tumor-like activation")
    good_cam = np.zeros((size, size), dtype=np.float32)
    cy, cx = size // 2 + 10, size // 2 - 5  # Slightly off-center
    y, x = np.ogrid[:size, :size]
    # Create focused blob
    dist = np.sqrt((x - cx)**2 + (y - cy)**2)
    good_cam = np.exp(-dist**2 / (2 * 25**2))  # Gaussian blob, sigma=25
    good_cam = good_cam / good_cam.max()  # Normalize to [0, 1]

    result_good = evaluate_quality_gate(good_cam, confidence=0.92)
    print(f"  Status: {result_good.status.value}")
    print(f"  Classification: {result_good.classification}")
    print(f"  Localization reliable: {result_good.localization_reliable}")
    print(f"  Metrics:")
    for k, v in result_good.metrics.items():
        print(f"    {k}: {v:.3f}" if isinstance(v, float) else f"    {k}: {v}")
    if result_good.reasons:
        print(f"  Failure reasons: {result_good.reasons}")
    print(f"  Recommendation: {result_good.recommendation}")

    # Case 2: Bad CAM - diffuse activation everywhere
    print("\n[Case 2] Bad CAM - diffuse activation (problematic)")
    bad_cam = np.random.rand(size, size).astype(np.float32) * 0.3 + 0.2
    # Add some noise
    bad_cam = bad_cam / bad_cam.max()

    result_bad = evaluate_quality_gate(bad_cam, confidence=0.75)
    print(f"  Status: {result_bad.status.value}")
    print(f"  Classification: {result_bad.classification}")
    print(f"  Localization reliable: {result_bad.localization_reliable}")
    print(f"  Metrics:")
    for k, v in result_bad.metrics.items():
        print(f"    {k}: {v:.3f}" if isinstance(v, float) else f"    {k}: {v}")
    if result_bad.reasons:
        print(f"  Failure reasons:")
        for reason in result_bad.reasons:
            print(f"    - {reason}")
    print(f"  Recommendation: {result_bad.recommendation}")

    # Case 3: Bad CAM - edge/skull activation
    print("\n[Case 3] Bad CAM - edge/skull activation")
    edge_cam = np.zeros((size, size), dtype=np.float32)
    # High activation at edges
    edge_cam[:20, :] = 0.8
    edge_cam[-20:, :] = 0.7
    edge_cam[:, :15] = 0.6
    edge_cam[:, -15:] = 0.6
    edge_cam = edge_cam / edge_cam.max()

    result_edge = evaluate_quality_gate(edge_cam, confidence=0.88)
    print(f"  Status: {result_edge.status.value}")
    print(f"  Classification: {result_edge.classification}")
    print(f"  Localization reliable: {result_edge.localization_reliable}")
    print(f"  Metrics:")
    for k, v in result_edge.metrics.items():
        print(f"    {k}: {v:.3f}" if isinstance(v, float) else f"    {k}: {v}")
    if result_edge.reasons:
        print(f"  Failure reasons:")
        for reason in result_edge.reasons:
            print(f"    - {reason}")
    print(f"  Recommendation: {result_edge.recommendation}")

    print("\n" + "=" * 70)
    print("Quality Gate Demo Complete")
    print("=" * 70)
