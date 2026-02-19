#!/usr/bin/env python3
"""
Test script for CAM Quality Gate

Simulates two cases:
1. Good CAM - focused activation (gate should PASS)
2. Bad CAM - diffuse activation (gate should FAIL)

Run with: python tests/test_cam_quality_gate.py
"""

import sys
from pathlib import Path

# Add src to path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np


def test_quality_gate():
    """Test quality gate with good and bad CAM examples."""

    from cam_quality_gate import (
        evaluate_quality_gate,
        QUALITY_GATE_THRESHOLDS,
        QualityGateStatus,
    )

    print("=" * 70)
    print("CAM Quality Gate Test")
    print("=" * 70)
    print()
    print("Thresholds:")
    for k, v in QUALITY_GATE_THRESHOLDS.items():
        print(f"  {k}: {v}")
    print()

    np.random.seed(42)
    size = 224

    # =========================================================================
    # TEST CASE 1: Good CAM - focused tumor-like activation
    # =========================================================================
    print("-" * 70)
    print("TEST CASE 1: Good CAM (focused activation)")
    print("-" * 70)

    good_cam = np.zeros((size, size), dtype=np.float32)
    cy, cx = size // 2 + 10, size // 2 - 5  # Slightly off-center
    y, x = np.ogrid[:size, :size]
    # Create focused blob (Gaussian)
    dist = np.sqrt((x - cx)**2 + (y - cy)**2)
    good_cam = np.exp(-dist**2 / (2 * 25**2))  # sigma=25
    good_cam = good_cam / good_cam.max()

    result_good = evaluate_quality_gate(good_cam, confidence=0.92, threshold=0.3)

    print(f"  Status: {result_good.status.value}")
    print(f"  Classification: {result_good.classification}")
    print(f"  Localization reliable: {result_good.localization_reliable}")
    print(f"  Metrics:")
    print(f"    coverage_percent: {result_good.metrics['coverage_percent']:.2f}%")
    print(f"    peakiness: {result_good.metrics['peakiness']:.2f}")
    print(f"    entropy: {result_good.metrics['entropy']:.2f}")
    print(f"    component_count: {result_good.metrics['component_count']}")
    print(f"    edge_activation_ratio: {result_good.metrics['edge_activation_ratio']:.3f}")
    print(f"    center_activation_ratio: {result_good.metrics['center_activation_ratio']:.3f}")

    if result_good.reasons:
        print(f"  Failure reasons: {result_good.reasons}")
    else:
        print(f"  Failure reasons: None (PASSED)")

    # Assertion
    assert result_good.status == QualityGateStatus.PASSED, \
        f"Expected PASSED, got {result_good.status}"
    print()
    print("  >>> PASS: Good CAM correctly classified as PASSED")
    print()

    # =========================================================================
    # TEST CASE 2: Bad CAM - diffuse activation (high coverage, low peakiness)
    # =========================================================================
    print("-" * 70)
    print("TEST CASE 2: Bad CAM (diffuse activation)")
    print("-" * 70)

    # Create noisy, diffuse activation
    bad_cam = np.random.rand(size, size).astype(np.float32) * 0.4 + 0.2
    # Normalize
    bad_cam = bad_cam / bad_cam.max()

    result_bad = evaluate_quality_gate(bad_cam, confidence=0.75, threshold=0.3)

    print(f"  Status: {result_bad.status.value}")
    print(f"  Classification: {result_bad.classification}")
    print(f"  Localization reliable: {result_bad.localization_reliable}")
    print(f"  Metrics:")
    print(f"    coverage_percent: {result_bad.metrics['coverage_percent']:.2f}%")
    print(f"    peakiness: {result_bad.metrics['peakiness']:.2f}")
    print(f"    entropy: {result_bad.metrics['entropy']:.2f}")
    print(f"    component_count: {result_bad.metrics['component_count']}")
    print(f"    edge_activation_ratio: {result_bad.metrics['edge_activation_ratio']:.3f}")
    print(f"    center_activation_ratio: {result_bad.metrics['center_activation_ratio']:.3f}")

    print(f"  Failure reasons:")
    for reason in result_bad.reasons:
        print(f"    - {reason}")

    # Assertion
    assert result_bad.status == QualityGateStatus.FAILED, \
        f"Expected FAILED, got {result_bad.status}"
    assert result_bad.localization_reliable == False, \
        f"Expected localization_reliable=False"
    print()
    print("  >>> PASS: Bad CAM correctly classified as FAILED")
    print()

    # =========================================================================
    # TEST CASE 3: Bad CAM - edge/skull activation
    # =========================================================================
    print("-" * 70)
    print("TEST CASE 3: Bad CAM (edge/skull activation)")
    print("-" * 70)

    edge_cam = np.zeros((size, size), dtype=np.float32)
    # High activation at edges
    edge_cam[:25, :] = 0.9
    edge_cam[-25:, :] = 0.8
    edge_cam[:, :20] = 0.7
    edge_cam[:, -20:] = 0.7
    # Small center activation
    edge_cam[100:124, 100:124] = 0.3
    edge_cam = edge_cam / edge_cam.max()

    result_edge = evaluate_quality_gate(edge_cam, confidence=0.88, threshold=0.3)

    print(f"  Status: {result_edge.status.value}")
    print(f"  Classification: {result_edge.classification}")
    print(f"  Localization reliable: {result_edge.localization_reliable}")
    print(f"  Metrics:")
    print(f"    coverage_percent: {result_edge.metrics['coverage_percent']:.2f}%")
    print(f"    peakiness: {result_edge.metrics['peakiness']:.2f}")
    print(f"    entropy: {result_edge.metrics['entropy']:.2f}")
    print(f"    component_count: {result_edge.metrics['component_count']}")
    print(f"    edge_activation_ratio: {result_edge.metrics['edge_activation_ratio']:.3f}")
    print(f"    center_activation_ratio: {result_edge.metrics['center_activation_ratio']:.3f}")

    print(f"  Failure reasons:")
    for reason in result_edge.reasons:
        print(f"    - {reason}")

    # Assertion
    assert result_edge.status == QualityGateStatus.FAILED, \
        f"Expected FAILED, got {result_edge.status}"
    assert "skull_background" in result_edge.classification or \
           any("edge" in r.lower() for r in result_edge.reasons), \
        f"Expected edge/skull classification or reason"
    print()
    print("  >>> PASS: Edge CAM correctly classified as FAILED")
    print()

    # =========================================================================
    # SUMMARY
    # =========================================================================
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print()
    print("Test Case 1 (Good CAM):  PASSED as expected")
    print("Test Case 2 (Diffuse):   FAILED as expected")
    print("Test Case 3 (Edge/Skull): FAILED as expected")
    print()
    print("All tests PASSED!")
    print("=" * 70)

    return True


if __name__ == "__main__":
    try:
        success = test_quality_gate()
        sys.exit(0 if success else 1)
    except AssertionError as e:
        print(f"\nTEST FAILED: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
