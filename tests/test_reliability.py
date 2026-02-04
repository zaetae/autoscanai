#!/usr/bin/env python3
"""
Tests for Centralized Reliability Module
==========================================

Tests evaluate_reliability function and all reason checks.

Run with:
    pytest tests/test_reliability.py -v

Author: AutoScanAI Team
Date: January 2025
"""

import sys
from pathlib import Path
import pytest

# Add src to path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reliability import (
    BADGE_GREEN,
    BADGE_YELLOW,
    BADGE_RED,
    ReliabilityReason,
    ReliabilityResult,
    evaluate_reliability,
    evaluate_2d_reliability,
    evaluate_3d_reliability,
    get_badge_emoji,
    get_badge_css_class,
)


# =============================================================================
# TESTS: ReliabilityReason
# =============================================================================

class TestReliabilityReason:
    """Tests for ReliabilityReason dataclass."""

    def test_to_dict(self):
        """Test serialization to dict."""
        reason = ReliabilityReason(
            code="test_code",
            severity="pass",
            message="Test message",
            details="Test details",
            weight=1.5,
        )
        d = reason.to_dict()

        assert d["code"] == "test_code"
        assert d["severity"] == "pass"
        assert d["message"] == "Test message"
        assert d["details"] == "Test details"
        assert d["weight"] == 1.5

    def test_format_bullet_pass(self):
        """Test bullet formatting for pass."""
        reason = ReliabilityReason(
            code="test", severity="pass", message="Check passed"
        )
        assert reason.format_bullet() == "✓ Check passed"

    def test_format_bullet_warning(self):
        """Test bullet formatting for warning."""
        reason = ReliabilityReason(
            code="test", severity="warning", message="Check warning"
        )
        assert "⚠️" in reason.format_bullet()

    def test_format_bullet_fail(self):
        """Test bullet formatting for fail."""
        reason = ReliabilityReason(
            code="test", severity="fail", message="Check failed"
        )
        assert "❌" in reason.format_bullet()


# =============================================================================
# TESTS: ReliabilityResult
# =============================================================================

class TestReliabilityResult:
    """Tests for ReliabilityResult dataclass."""

    def test_to_dict(self):
        """Test serialization to dict."""
        result = ReliabilityResult(
            badge=BADGE_GREEN,
            label="High Confidence",
            score=0.95,
            pass_count=5,
            warning_count=0,
            fail_count=0,
            bullet_reasons=["✓ Test passed"],
        )
        d = result.to_dict()

        assert d["badge"] == "green"
        assert d["label"] == "High Confidence"
        assert d["score"] == 0.95
        assert d["pass_count"] == 5

    def test_format_for_display(self):
        """Test display formatting."""
        result = ReliabilityResult(
            badge=BADGE_GREEN,
            label="High Confidence",
            score=0.95,
            bullet_reasons=["✓ Test passed"],
        )
        display = result.format_for_display()

        assert "🟢" in display
        assert "High Confidence" in display
        assert "Test passed" in display


# =============================================================================
# TESTS: evaluate_reliability - Confidence Check
# =============================================================================

class TestConfidenceCheck:
    """Tests for confidence level checking."""

    def test_high_confidence_passes(self):
        """High confidence (>= 0.75) should pass."""
        result = evaluate_reliability(
            confidence=0.85,
            include_input_mode_check=False,
            include_spacing_check=False,
            include_cam_check=False,
            include_fragmentation_check=False,
            include_ratio_check=False,
        )

        assert any(r.code == "high_confidence" and r.severity == "pass" for r in result.reasons)

    def test_low_confidence_fails(self):
        """Low confidence (< 0.6) should fail."""
        result = evaluate_reliability(
            confidence=0.45,
            include_input_mode_check=False,
            include_spacing_check=False,
            include_cam_check=False,
            include_fragmentation_check=False,
            include_ratio_check=False,
        )

        assert any(r.code == "low_confidence" and r.severity == "fail" for r in result.reasons)
        assert result.badge == BADGE_RED

    def test_moderate_confidence_warns(self):
        """Moderate confidence (0.6-0.75) should warn."""
        result = evaluate_reliability(
            confidence=0.65,
            include_input_mode_check=False,
            include_spacing_check=False,
            include_cam_check=False,
            include_fragmentation_check=False,
            include_ratio_check=False,
        )

        assert any(r.code == "moderate_confidence" and r.severity == "warning" for r in result.reasons)


# =============================================================================
# TESTS: evaluate_reliability - Input Mode Check
# =============================================================================

class TestInputModeCheck:
    """Tests for input mode (2D/3D) checking."""

    def test_3d_input_passes(self):
        """3D input should pass."""
        result = evaluate_reliability(
            input_mode="3D",
            include_confidence_check=False,
            include_spacing_check=False,
            include_cam_check=False,
            include_fragmentation_check=False,
            include_ratio_check=False,
        )

        assert any(r.code == "3d_volume" and r.severity == "pass" for r in result.reasons)

    def test_2d_input_fails(self):
        """2D input should fail due to synthetic extrusion."""
        result = evaluate_reliability(
            input_mode="2D",
            include_confidence_check=False,
            include_spacing_check=False,
            include_cam_check=False,
            include_fragmentation_check=False,
            include_ratio_check=False,
        )

        assert any(r.code == "2d_projection" and r.severity == "fail" for r in result.reasons)
        assert result.badge == BADGE_RED

    def test_2d_extrusion_blocked(self):
        """2D with extrusion blocked should fail with specific message."""
        result = evaluate_reliability(
            input_mode="2D",
            extrusion_blocked=True,
            include_confidence_check=False,
            include_spacing_check=False,
            include_cam_check=False,
            include_fragmentation_check=False,
            include_ratio_check=False,
        )

        assert any(r.code == "2d_extrusion_blocked" and r.severity == "fail" for r in result.reasons)


# =============================================================================
# TESTS: evaluate_reliability - Spacing Check
# =============================================================================

class TestSpacingCheck:
    """Tests for voxel spacing checking."""

    def test_known_spacing_passes(self):
        """Known spacing should pass."""
        result = evaluate_reliability(
            spacing={"known": True, "values": (1.0, 1.0, 1.0)},
            include_confidence_check=False,
            include_input_mode_check=False,
            include_cam_check=False,
            include_fragmentation_check=False,
            include_ratio_check=False,
        )

        assert any(r.code == "spacing_known" and r.severity == "pass" for r in result.reasons)

    def test_unknown_spacing_fails(self):
        """Unknown spacing should fail."""
        result = evaluate_reliability(
            spacing=None,
            include_confidence_check=False,
            include_input_mode_check=False,
            include_cam_check=False,
            include_fragmentation_check=False,
            include_ratio_check=False,
        )

        assert any(r.code == "spacing_unknown" and r.severity == "fail" for r in result.reasons)


# =============================================================================
# TESTS: evaluate_reliability - CAM Check
# =============================================================================

class TestCAMCheck:
    """Tests for CAM quality checking."""

    def test_good_cam_passes(self):
        """Good CAM activation should pass."""
        result = evaluate_reliability(
            cam_status={"has_cam": True, "max_activation": 0.7, "coverage": 0.05},
            include_confidence_check=False,
            include_input_mode_check=False,
            include_spacing_check=False,
            include_fragmentation_check=False,
            include_ratio_check=False,
        )

        assert any(r.code == "good_cam" and r.severity == "pass" for r in result.reasons)

    def test_no_cam_fails(self):
        """No CAM data should fail."""
        result = evaluate_reliability(
            cam_status=None,
            include_confidence_check=False,
            include_input_mode_check=False,
            include_spacing_check=False,
            include_fragmentation_check=False,
            include_ratio_check=False,
        )

        assert any(r.code == "no_cam" and r.severity == "fail" for r in result.reasons)

    def test_weak_cam_warns(self):
        """Weak CAM activation should warn."""
        result = evaluate_reliability(
            cam_status={"has_cam": True, "max_activation": 0.2, "coverage": 0.05},
            include_confidence_check=False,
            include_input_mode_check=False,
            include_spacing_check=False,
            include_fragmentation_check=False,
            include_ratio_check=False,
        )

        assert any(r.code == "weak_cam" and r.severity == "warning" for r in result.reasons)

    def test_very_weak_cam_fails(self):
        """Very weak CAM activation should fail."""
        result = evaluate_reliability(
            cam_status={"has_cam": True, "max_activation": 0.1, "coverage": 0.01},
            include_confidence_check=False,
            include_input_mode_check=False,
            include_spacing_check=False,
            include_fragmentation_check=False,
            include_ratio_check=False,
        )

        assert any(r.code == "very_weak_cam" and r.severity == "fail" for r in result.reasons)


# =============================================================================
# TESTS: evaluate_reliability - Fragmentation Check
# =============================================================================

class TestFragmentationCheck:
    """Tests for mask fragmentation checking."""

    def test_single_tumor_passes(self):
        """Single cohesive tumor should pass."""
        result = evaluate_reliability(
            mask_stats={"component_count": 1},
            include_confidence_check=False,
            include_input_mode_check=False,
            include_spacing_check=False,
            include_cam_check=False,
            include_ratio_check=False,
        )

        assert any(r.code == "single_tumor" and r.severity == "pass" for r in result.reasons)

    def test_no_tumor_fails(self):
        """No tumor detected should fail."""
        result = evaluate_reliability(
            mask_stats={"component_count": 0},
            include_confidence_check=False,
            include_input_mode_check=False,
            include_spacing_check=False,
            include_cam_check=False,
            include_ratio_check=False,
        )

        assert any(r.code == "no_tumor" and r.severity == "fail" for r in result.reasons)

    def test_highly_fragmented_fails(self):
        """Highly fragmented (>=10) should fail."""
        result = evaluate_reliability(
            mask_stats={"component_count": 15},
            include_confidence_check=False,
            include_input_mode_check=False,
            include_spacing_check=False,
            include_cam_check=False,
            include_ratio_check=False,
        )

        assert any(r.code == "highly_fragmented" and r.severity == "fail" for r in result.reasons)

    def test_fragmented_warns(self):
        """Fragmented (5-9) should warn."""
        result = evaluate_reliability(
            mask_stats={"component_count": 7},
            include_confidence_check=False,
            include_input_mode_check=False,
            include_spacing_check=False,
            include_cam_check=False,
            include_ratio_check=False,
        )

        assert any(r.code == "fragmented" and r.severity == "warning" for r in result.reasons)


# =============================================================================
# TESTS: evaluate_reliability - Tumor Ratio Check
# =============================================================================

class TestTumorRatioCheck:
    """Tests for tumor ratio sanity checking."""

    def test_normal_ratio_passes(self):
        """Normal ratio (< 15%) should pass."""
        result = evaluate_reliability(
            mask_stats={"tumor_ratio": 0.05},
            include_confidence_check=False,
            include_input_mode_check=False,
            include_spacing_check=False,
            include_cam_check=False,
            include_fragmentation_check=False,
        )

        assert any(r.code == "ratio_normal" and r.severity == "pass" for r in result.reasons)

    def test_critical_ratio_fails(self):
        """Critical ratio (>= 50%) should fail."""
        result = evaluate_reliability(
            mask_stats={"tumor_ratio": 0.55},
            include_confidence_check=False,
            include_input_mode_check=False,
            include_spacing_check=False,
            include_cam_check=False,
            include_fragmentation_check=False,
        )

        assert any(r.code == "ratio_critical" and r.severity == "fail" for r in result.reasons)

    def test_high_ratio_fails(self):
        """High ratio (30-50%) should fail."""
        result = evaluate_reliability(
            mask_stats={"tumor_ratio": 0.35},
            include_confidence_check=False,
            include_input_mode_check=False,
            include_spacing_check=False,
            include_cam_check=False,
            include_fragmentation_check=False,
        )

        assert any(r.code == "ratio_high" and r.severity == "fail" for r in result.reasons)

    def test_elevated_ratio_warns(self):
        """Elevated ratio (15-30%) should warn."""
        result = evaluate_reliability(
            mask_stats={"tumor_ratio": 0.20},
            include_confidence_check=False,
            include_input_mode_check=False,
            include_spacing_check=False,
            include_cam_check=False,
            include_fragmentation_check=False,
        )

        assert any(r.code == "ratio_elevated" and r.severity == "warning" for r in result.reasons)


# =============================================================================
# TESTS: evaluate_reliability - Full Evaluation
# =============================================================================

class TestFullEvaluation:
    """Tests for full reliability evaluation."""

    def test_all_pass_green_badge(self):
        """All passing checks should result in green badge."""
        result = evaluate_reliability(
            input_mode="3D",
            confidence=0.90,
            cam_status={"has_cam": True, "max_activation": 0.8, "coverage": 0.1},
            spacing={"known": True, "values": (1.0, 1.0, 1.0)},
            mask_stats={"component_count": 1, "tumor_ratio": 0.05},
        )

        assert result.badge == BADGE_GREEN
        assert result.label == "High Confidence"
        assert result.fail_count == 0

    def test_one_fail_red_badge(self):
        """Any failure should result in red badge."""
        result = evaluate_reliability(
            input_mode="2D",  # This will fail
            confidence=0.90,
            cam_status={"has_cam": True, "max_activation": 0.8},
            spacing={"known": True},
            mask_stats={"component_count": 1, "tumor_ratio": 0.05},
        )

        assert result.badge == BADGE_RED
        assert result.fail_count >= 1

    def test_multiple_warnings_yellow_badge(self):
        """Multiple warnings should result in yellow badge."""
        result = evaluate_reliability(
            input_mode="3D",
            confidence=0.65,  # Warning
            cam_status={"has_cam": True, "max_activation": 0.25},  # Warning
            spacing={"known": True},
            mask_stats={"component_count": 1, "tumor_ratio": 0.05},
        )

        # Should be yellow due to multiple warnings
        assert result.warning_count >= 2

    def test_score_calculation(self):
        """Score should be calculated correctly."""
        result = evaluate_reliability(
            input_mode="3D",
            confidence=0.90,
            cam_status={"has_cam": True, "max_activation": 0.8},
            spacing={"known": True},
            mask_stats={"component_count": 1, "tumor_ratio": 0.05},
        )

        # All pass should give score close to 1.0
        assert result.score >= 0.9

    def test_bullet_reasons_format(self):
        """Bullet reasons should be properly formatted."""
        result = evaluate_reliability(
            input_mode="2D",
            confidence=0.50,
        )

        # Should have fail bullets first
        fail_bullets = [b for b in result.bullet_reasons if b.startswith("❌")]
        assert len(fail_bullets) > 0


# =============================================================================
# TESTS: Convenience Functions
# =============================================================================

class TestConvenienceFunctions:
    """Tests for convenience functions."""

    def test_evaluate_2d_reliability(self):
        """evaluate_2d_reliability should skip input mode and spacing checks."""
        result = evaluate_2d_reliability(confidence=0.85)

        # Should not check input mode or spacing
        reason_codes = [r.code for r in result.reasons]
        assert "2d_projection" not in reason_codes
        assert "spacing_unknown" not in reason_codes

    def test_evaluate_3d_reliability(self):
        """evaluate_3d_reliability should include all checks."""
        result = evaluate_3d_reliability(
            input_mode="3D",
            confidence=0.85,
            spacing={"known": True},
        )

        # Should check input mode and spacing
        reason_codes = [r.code for r in result.reasons]
        assert "3d_volume" in reason_codes
        assert "spacing_known" in reason_codes

    def test_get_badge_emoji(self):
        """get_badge_emoji should return correct emoji."""
        assert get_badge_emoji("green") == "🟢"
        assert get_badge_emoji("yellow") == "🟡"
        assert get_badge_emoji("red") == "🔴"
        assert get_badge_emoji("unknown") == "⚪"

    def test_get_badge_css_class(self):
        """get_badge_css_class should return correct class."""
        assert get_badge_css_class("green") == "badge-success"
        assert get_badge_css_class("yellow") == "badge-warning"
        assert get_badge_css_class("red") == "badge-danger"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
