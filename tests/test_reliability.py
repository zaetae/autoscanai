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
    VerificationIndicator,
    ReliabilityResult,
    evaluate_reliability,
    evaluate_2d_reliability,
    evaluate_3d_reliability,
    get_badge_emoji,
    get_badge_css_class,
    compute_reliability_score,
    ReliabilityScoreResult,
    ComponentScore,
    SCORE_GREEN_THRESHOLD,
    SCORE_YELLOW_THRESHOLD,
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
        """Test bullet formatting for pass (no icons)."""
        reason = ReliabilityReason(
            code="test", severity="pass", message="Check passed"
        )
        assert reason.format_bullet() == "OK: Check passed"

    def test_format_bullet_warning(self):
        """Test bullet formatting for warning (no icons)."""
        reason = ReliabilityReason(
            code="test", severity="warning", message="Check warning"
        )
        assert "WARN:" in reason.format_bullet()
        assert "⚠️" not in reason.format_bullet()

    def test_format_bullet_fail(self):
        """Test bullet formatting for fail (no icons)."""
        reason = ReliabilityReason(
            code="test", severity="fail", message="Check failed"
        )
        assert "FAIL:" in reason.format_bullet()
        assert "❌" not in reason.format_bullet()


# =============================================================================
# TESTS: ReliabilityResult
# =============================================================================

class TestReliabilityResult:
    """Tests for ReliabilityResult dataclass."""

    def test_to_dict(self):
        """Test serialization to dict."""
        result = ReliabilityResult(
            badge=BADGE_GREEN,
            label="Verified",
            score=0.95,
            pass_count=5,
            warning_count=0,
            fail_count=0,
            bullet_reasons=["OK: Test passed"],
        )
        d = result.to_dict()

        assert d["badge"] == "green"
        assert d["label"] == "Verified"
        assert d["score"] == 0.95
        assert d["pass_count"] == 5
        assert "verifications" in d

    def test_format_for_display(self):
        """Test display formatting (no emoji icons)."""
        result = ReliabilityResult(
            badge=BADGE_GREEN,
            label="Verified",
            score=0.95,
            bullet_reasons=["OK: Test passed"],
            verifications=[
                VerificationIndicator("anatomy_verified", "Anatomy verified", True),
                VerificationIndicator("consistent_slices", "Consistent across slices", True),
                VerificationIndicator("stable_attention", "Stable attention", True),
            ],
        )
        display = result.format_for_display()

        assert "Verified" in display
        assert "Anatomy verified" in display
        assert "🟢" not in display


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
        assert result.label == "Verified"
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

        # Should have fail bullets first (plain text, no icons)
        fail_bullets = [b for b in result.bullet_reasons if b.startswith("FAIL:")]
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


# =============================================================================
# TESTS: compute_reliability_score — Constraint 1: Confidence alone NOT enough
# =============================================================================

class TestConstraint1_ConfidenceNotSufficient:
    """High confidence alone must NOT yield a high score when other signals
    indicate problems."""

    def test_high_conf_unstable_cam_capped(self):
        """conf=0.99, cam_stability=0.1 -> score <= 60."""
        result = compute_reliability_score(
            confidence=0.99, entropy=0.05,
            cam_quality=0.8, cam_stability=0.1,
            multi_slice_agreement=True, preprocessing_agreement=4,
        )
        assert result.score <= 60
        assert result.badge != BADGE_GREEN

    def test_high_conf_no_slice_agreement_capped(self):
        """conf=0.99, multi_slice=False -> capped by slice disagreement."""
        result = compute_reliability_score(
            confidence=0.99, entropy=0.05,
            cam_quality=0.8, cam_stability=0.8,
            multi_slice_agreement=False, preprocessing_agreement=4,
        )
        assert result.score <= 65
        assert result.badge != BADGE_GREEN

    def test_high_conf_low_cam_quality_capped(self):
        """conf=0.99, cam_quality=0.05 -> score capped at 60."""
        result = compute_reliability_score(
            confidence=0.99, entropy=0.05,
            cam_quality=0.05, cam_stability=0.8,
            multi_slice_agreement=True, preprocessing_agreement=4,
        )
        assert result.score <= 60

    def test_high_conf_all_good_gets_green(self):
        """conf=0.99 with everything else good -> green, score >= 80."""
        result = compute_reliability_score(
            confidence=0.99, entropy=0.05,
            cam_quality=0.8, cam_stability=0.8,
            multi_slice_agreement=True, preprocessing_agreement=4,
        )
        assert result.score >= 80
        assert result.badge == BADGE_GREEN


# =============================================================================
# TESTS: compute_reliability_score — Constraint 2: CAM instability penalizes
# =============================================================================

class TestConstraint2_CAMInstabilityPenalty:
    """Very low cam_stability must strongly penalize the score."""

    def test_very_low_cam_stability_halves_score(self):
        """cam_stability=0.1 with otherwise perfect -> score < 50."""
        result = compute_reliability_score(
            confidence=0.95, entropy=0.1,
            cam_quality=0.8, cam_stability=0.1,
            multi_slice_agreement=True, preprocessing_agreement=4,
        )
        assert result.score < 50

    def test_cam_stability_zero_is_red(self):
        """cam_stability=0.0 -> red badge."""
        result = compute_reliability_score(
            confidence=0.95, entropy=0.1,
            cam_quality=0.8, cam_stability=0.0,
            multi_slice_agreement=True, preprocessing_agreement=4,
        )
        assert result.badge == BADGE_RED

    def test_low_cam_stability_penalized(self):
        """cam_stability=0.25 (below 0.3 hard penalty) -> not green."""
        result = compute_reliability_score(
            confidence=0.85, entropy=0.2,
            cam_quality=0.7, cam_stability=0.25,
            multi_slice_agreement=True, preprocessing_agreement=4,
        )
        assert result.score < SCORE_GREEN_THRESHOLD

    def test_good_cam_stability_no_penalty(self):
        """cam_stability=0.8 with decent inputs -> green."""
        result = compute_reliability_score(
            confidence=0.85, entropy=0.2,
            cam_quality=0.7, cam_stability=0.8,
            multi_slice_agreement=True, preprocessing_agreement=4,
        )
        assert result.score >= SCORE_GREEN_THRESHOLD


# =============================================================================
# TESTS: compute_reliability_score — Constraint 3: Multi-slice cap
# =============================================================================

class TestConstraint3_MultiSliceCap:
    """Multi-slice disagreement must cap the score even if everything else
    is perfect."""

    def test_disagree_bool_caps_at_65(self):
        """multi_slice_agreement=False -> score <= 65."""
        result = compute_reliability_score(
            confidence=0.99, entropy=0.01,
            cam_quality=0.9, cam_stability=0.9,
            multi_slice_agreement=False, preprocessing_agreement=4,
        )
        assert result.score <= 65
        assert result.badge != BADGE_GREEN

    def test_partial_agreement_int_caps(self):
        """multi_slice_agreement=2 (of 3) -> capped at 65."""
        result = compute_reliability_score(
            confidence=0.95, entropy=0.1,
            cam_quality=0.8, cam_stability=0.8,
            multi_slice_agreement=2, preprocessing_agreement=4,
        )
        assert result.score <= 65

    def test_full_agreement_no_cap(self):
        """multi_slice_agreement=3 (of 3) -> no cap, can get green."""
        result = compute_reliability_score(
            confidence=0.95, entropy=0.1,
            cam_quality=0.8, cam_stability=0.8,
            multi_slice_agreement=3, preprocessing_agreement=4,
        )
        assert result.score > 65

    def test_full_agreement_bool_true_no_cap(self):
        """multi_slice_agreement=True -> no cap."""
        result = compute_reliability_score(
            confidence=0.95, entropy=0.1,
            cam_quality=0.8, cam_stability=0.8,
            multi_slice_agreement=True, preprocessing_agreement=4,
        )
        assert result.score > 65


# =============================================================================
# TESTS: compute_reliability_score — Breakdown and top reasons
# =============================================================================

class TestBreakdownAndReasons:
    """Verify that breakdown has all 6 components and top_reasons is <= 3."""

    def test_breakdown_has_all_components(self):
        result = compute_reliability_score(
            confidence=0.80, entropy=0.3,
            cam_quality=0.5, cam_stability=0.6,
            multi_slice_agreement=True, preprocessing_agreement=3,
        )
        expected_keys = {
            "confidence", "entropy", "cam_quality",
            "cam_stability", "multi_slice_agreement",
            "preprocessing_agreement",
        }
        assert set(result.breakdown.keys()) == expected_keys

    def test_each_component_has_fields(self):
        result = compute_reliability_score(confidence=0.80, entropy=0.3)
        for name, comp in result.breakdown.items():
            assert isinstance(comp, ComponentScore)
            assert comp.name == name
            assert 0.0 <= comp.component_score <= 1.0
            assert comp.weight > 0
            assert comp.reason is not None

    def test_top_reasons_max_three(self):
        result = compute_reliability_score(
            confidence=0.40, entropy=1.2,
            cam_quality=0.1, cam_stability=0.1,
            multi_slice_agreement=False, preprocessing_agreement=1,
        )
        assert len(result.top_reasons) <= 3

    def test_top_reasons_sorted_by_severity(self):
        """Fails should come before warnings before passes."""
        result = compute_reliability_score(
            confidence=0.40, entropy=1.2,
            cam_quality=0.1, cam_stability=0.1,
            multi_slice_agreement=False, preprocessing_agreement=1,
        )
        severities = [r.severity for r in result.top_reasons]
        order = {"fail": 0, "warning": 1, "pass": 2}
        numeric = [order[s] for s in severities]
        assert numeric == sorted(numeric)

    def test_all_reasons_has_six(self):
        result = compute_reliability_score(confidence=0.80, entropy=0.3)
        assert len(result.all_reasons) == 6


# =============================================================================
# TESTS: compute_reliability_score — Backward compatibility
# =============================================================================

class TestScoreBackwardCompat:
    """to_dict() must emit the keys consumed by existing templates."""

    def test_to_dict_has_legacy_keys(self):
        result = compute_reliability_score(
            confidence=0.90, entropy=0.1,
            cam_quality=0.7, cam_stability=0.7,
            multi_slice_agreement=True, preprocessing_agreement=4,
        )
        d = result.to_dict()
        assert "badge" in d
        assert "color" in d
        assert "label" in d
        assert "score" in d
        assert "bullet_reasons" in d
        assert "factors" in d
        assert "breakdown" in d
        assert "top_reasons" in d

    def test_score_is_integer_0_to_100(self):
        result = compute_reliability_score(confidence=0.80, entropy=0.3)
        assert isinstance(result.score, int)
        assert 0 <= result.score <= 100

    def test_badge_is_valid_color(self):
        for conf in [0.10, 0.60, 0.95]:
            result = compute_reliability_score(confidence=conf)
            assert result.badge in (BADGE_GREEN, BADGE_YELLOW, BADGE_RED)

    def test_format_for_display(self):
        result = compute_reliability_score(confidence=0.90)
        display = result.format_for_display()
        assert "/100" in display
        # No emoji icons in display
        assert "🟢" not in display
        assert "🟡" not in display
        assert "🔴" not in display


# =============================================================================
# TESTS: compute_reliability_score — Edge cases
# =============================================================================

class TestScoreEdgeCases:
    """Edge cases and boundary conditions."""

    def test_all_defaults(self):
        """Only confidence provided, rest default."""
        result = compute_reliability_score(confidence=0.80)
        assert 0 <= result.score <= 100
        assert result.badge in (BADGE_GREEN, BADGE_YELLOW, BADGE_RED)

    def test_all_worst_case(self):
        result = compute_reliability_score(
            confidence=0.10, entropy=1.4,
            cam_quality=0.0, cam_stability=0.0,
            multi_slice_agreement=False, preprocessing_agreement=0,
        )
        assert result.score < 10
        assert result.badge == BADGE_RED
        assert result.needs_review is True

    def test_all_perfect(self):
        result = compute_reliability_score(
            confidence=0.99, entropy=0.01,
            cam_quality=0.9, cam_stability=0.95,
            multi_slice_agreement=True, preprocessing_agreement=4,
        )
        assert result.score >= 90
        assert result.badge == BADGE_GREEN
        assert result.needs_review is False

    def test_cam_stability_none_neutral(self):
        """None cam_stability should not crash or heavily penalize."""
        result = compute_reliability_score(
            confidence=0.90, entropy=0.1,
            cam_quality=0.7, cam_stability=None,
            multi_slice_agreement=True, preprocessing_agreement=4,
        )
        assert result.score >= 50

    def test_cam_quality_none_penalizes(self):
        """None cam_quality = no CAM data -> penalized."""
        result = compute_reliability_score(
            confidence=0.90, entropy=0.1,
            cam_quality=None, cam_stability=0.8,
            multi_slice_agreement=True, preprocessing_agreement=4,
        )
        # Should lose the cam_quality component entirely
        assert result.score < 90

    def test_score_monotonic_with_confidence(self):
        """Higher confidence should not decrease score (all else equal)."""
        scores = []
        for conf in [0.3, 0.5, 0.7, 0.9]:
            r = compute_reliability_score(
                confidence=conf, entropy=0.2,
                cam_quality=0.7, cam_stability=0.7,
                multi_slice_agreement=True, preprocessing_agreement=4,
            )
            scores.append(r.score)
        # Should be non-decreasing
        for i in range(len(scores) - 1):
            assert scores[i] <= scores[i + 1]

    def test_score_monotonic_with_cam_stability(self):
        """Higher cam_stability should not decrease score."""
        scores = []
        for cams in [0.0, 0.3, 0.5, 0.8]:
            r = compute_reliability_score(
                confidence=0.85, entropy=0.2,
                cam_quality=0.7, cam_stability=cams,
                multi_slice_agreement=True, preprocessing_agreement=4,
            )
            scores.append(r.score)
        for i in range(len(scores) - 1):
            assert scores[i] <= scores[i + 1]


# =============================================================================
# TESTS: compute_reliability_score — Component score functions
# =============================================================================

class TestComponentScoreFunctions:
    """Test individual component scoring via the full function."""

    def test_confidence_0_gives_low_component(self):
        r = compute_reliability_score(confidence=0.0)
        assert r.breakdown["confidence"].component_score == 0.0

    def test_confidence_1_gives_max_component(self):
        r = compute_reliability_score(confidence=1.0)
        assert r.breakdown["confidence"].component_score == 1.0

    def test_entropy_0_gives_max_component(self):
        r = compute_reliability_score(confidence=0.80, entropy=0.0)
        assert r.breakdown["entropy"].component_score == 1.0

    def test_high_entropy_gives_low_component(self):
        r = compute_reliability_score(confidence=0.80, entropy=1.386)
        assert r.breakdown["entropy"].component_score < 0.05

    def test_preprocessing_4_of_4_max(self):
        r = compute_reliability_score(
            confidence=0.80, preprocessing_agreement=4)
        assert r.breakdown["preprocessing_agreement"].component_score == 1.0

    def test_preprocessing_1_of_4_low(self):
        r = compute_reliability_score(
            confidence=0.80, preprocessing_agreement=1)
        assert r.breakdown["preprocessing_agreement"].component_score == 0.0


# =============================================================================
# TESTS: ReliabilityScoreResult dataclass
# =============================================================================

class TestReliabilityScoreResult:
    """Tests for ReliabilityScoreResult itself."""

    def test_to_dict_breakdown_serializes(self):
        result = compute_reliability_score(confidence=0.80, entropy=0.3)
        d = result.to_dict()
        assert isinstance(d["breakdown"], dict)
        for comp_dict in d["breakdown"].values():
            assert "name" in comp_dict
            assert "component_score" in comp_dict
            assert "weight" in comp_dict

    def test_suppress_3d_constraint_based(self):
        """suppress_3d should be True when hard constraints fail."""
        # Good inputs: no constraint failures
        green = compute_reliability_score(
            confidence=0.95, entropy=0.1, cam_quality=0.8,
            cam_stability=0.8, multi_slice_agreement=True,
            preprocessing_agreement=4)
        assert green.suppress_3d is False

        # Low confidence + unstable CAM → hard constraints fail
        red = compute_reliability_score(
            confidence=0.10, entropy=1.3, cam_quality=0.0,
            cam_stability=0.0, multi_slice_agreement=False,
            preprocessing_agreement=0)
        assert red.suppress_3d is True

    def test_suppress_3d_not_triggered_by_score_alone(self):
        """suppress_3d should NOT trigger just from low score if no hard constraint fails."""
        # Moderate confidence (>= 0.5), stable CAM (>= 0.3), no anatomical failures
        result = compute_reliability_score(
            confidence=0.55, entropy=0.8,
            cam_quality=0.2, cam_stability=0.4,
            multi_slice_agreement=False, preprocessing_agreement=1,
        )
        # May be yellow or red badge, but suppress_3d should be False
        assert result.suppress_3d is False

    def test_verifications_present(self):
        """compute_reliability_score should return 3 verification indicators."""
        result = compute_reliability_score(
            confidence=0.90, entropy=0.1, cam_quality=0.7,
            cam_stability=0.8, multi_slice_agreement=True,
            preprocessing_agreement=4)
        assert len(result.verifications) == 3
        names = {v.name for v in result.verifications}
        assert names == {"anatomy_verified", "consistent_slices", "stable_attention"}

    def test_verifications_all_good(self):
        """All verifications should be True when inputs are good."""
        result = compute_reliability_score(
            confidence=0.95, entropy=0.1, cam_quality=0.8,
            cam_stability=0.8, multi_slice_agreement=True,
            preprocessing_agreement=4)
        for v in result.verifications:
            assert v.verified is True, f"{v.name} should be verified"

    def test_verifications_in_to_dict(self):
        """to_dict should include verifications."""
        result = compute_reliability_score(confidence=0.90)
        d = result.to_dict()
        assert "verifications" in d
        assert len(d["verifications"]) == 3


# =============================================================================
# TESTS: compute_reliability_score — Constraint 4: Anatomical Sanity
# =============================================================================

class TestConstraint4_AnatomicalSanity:
    """Graded anatomical sanity penalties per check type."""

    # Standard high-quality baseline inputs (score ~85-90 without anatomical)
    _BASE = dict(
        confidence=0.90, entropy=0.1,
        cam_quality=0.7, cam_stability=0.8,
        multi_slice_agreement=True, preprocessing_agreement=4,
    )

    @staticmethod
    def _make_sanity(checks_spec):
        """Create mock AnatomicalSanityResult from list of (name, severity) tuples.

        Args:
            checks_spec: list of (check_name, severity) e.g.
                [("cam_center_outside_brain", "fail"), ("skull_edge_overlap", "warning")]
        """
        from types import SimpleNamespace
        checks = []
        for name, severity in checks_spec:
            checks.append(SimpleNamespace(
                name=name, severity=severity,
                message=f"{name}: {severity}", details=None))
        num_f = sum(1 for _, s in checks_spec if s == "fail")
        num_w = sum(1 for _, s in checks_spec if s == "warning")
        num_p = sum(1 for _, s in checks_spec if s == "pass")
        return SimpleNamespace(
            all_passed=(num_f == 0 and num_w == 0),
            checks=checks,
            num_passed=num_p, num_warnings=num_w,
            num_failures=num_f,
            worst_severity="fail" if num_f else ("warning" if num_w else "pass"),
        )

    # ── backward compat ──

    def test_anatomical_none_no_change(self):
        """Default None should behave identically to omitting the param."""
        result_without = compute_reliability_score(**self._BASE)
        result_with = compute_reliability_score(**self._BASE, anatomical_sanity=None)
        assert result_without.score == result_with.score
        assert result_without.badge == result_with.badge

    def test_all_checks_pass_no_penalty(self):
        """Passing all checks should apply zero penalty."""
        sanity = self._make_sanity([
            ("cam_center_outside_brain", "pass"),
            ("skull_edge_overlap", "pass"),
            ("tumor_area_range", "pass"),
            ("cam_fragmentation", "pass"),
        ])
        result_clean = compute_reliability_score(**self._BASE, anatomical_sanity=sanity)
        result_none = compute_reliability_score(**self._BASE)
        assert result_clean.score == result_none.score

    # ── per-check penalties ──

    def test_center_outside_fail_strong_penalty(self):
        """cam_center_outside_brain fail applies a 30-point penalty."""
        sanity = self._make_sanity([("cam_center_outside_brain", "fail")])
        baseline = compute_reliability_score(**self._BASE)
        result = compute_reliability_score(**self._BASE, anatomical_sanity=sanity)
        assert baseline.score - result.score == 30

    def test_skull_overlap_fail_moderate_penalty(self):
        """skull_edge_overlap fail applies a 20-point penalty."""
        sanity = self._make_sanity([("skull_edge_overlap", "fail")])
        baseline = compute_reliability_score(**self._BASE)
        result = compute_reliability_score(**self._BASE, anatomical_sanity=sanity)
        assert baseline.score - result.score == 20

    def test_tumor_area_fail_penalty(self):
        """tumor_area_range fail applies a 25-point penalty."""
        sanity = self._make_sanity([("tumor_area_range", "fail")])
        baseline = compute_reliability_score(**self._BASE)
        result = compute_reliability_score(**self._BASE, anatomical_sanity=sanity)
        assert baseline.score - result.score == 25

    def test_fragmentation_fail_mild_penalty(self):
        """cam_fragmentation fail applies only a 10-point penalty."""
        sanity = self._make_sanity([("cam_fragmentation", "fail")])
        baseline = compute_reliability_score(**self._BASE)
        result = compute_reliability_score(**self._BASE, anatomical_sanity=sanity)
        assert baseline.score - result.score == 10

    def test_skull_warning_small_penalty(self):
        """skull_edge_overlap warning applies only 3-point penalty."""
        sanity = self._make_sanity([("skull_edge_overlap", "warning")])
        baseline = compute_reliability_score(**self._BASE)
        result = compute_reliability_score(**self._BASE, anatomical_sanity=sanity)
        assert baseline.score - result.score == 3

    def test_fragmentation_warning_zero_penalty(self):
        """cam_fragmentation warning has no penalty (weakest signal)."""
        sanity = self._make_sanity([("cam_fragmentation", "warning")])
        baseline = compute_reliability_score(**self._BASE)
        result = compute_reliability_score(**self._BASE, anatomical_sanity=sanity)
        assert result.score == baseline.score

    # ── monotonicity tests ──

    def test_monotonicity_center_beats_skull_beats_frag(self):
        """Worse violation → lower score: center > skull > fragmentation."""
        s_center = self._make_sanity([("cam_center_outside_brain", "fail")])
        s_skull = self._make_sanity([("skull_edge_overlap", "fail")])
        s_frag = self._make_sanity([("cam_fragmentation", "fail")])

        r_center = compute_reliability_score(**self._BASE, anatomical_sanity=s_center)
        r_skull = compute_reliability_score(**self._BASE, anatomical_sanity=s_skull)
        r_frag = compute_reliability_score(**self._BASE, anatomical_sanity=s_frag)

        assert r_center.score < r_skull.score < r_frag.score

    def test_monotonicity_fail_worse_than_warning(self):
        """For the same check, fail always yields a lower score than warning."""
        for check_name in ["cam_center_outside_brain", "skull_edge_overlap",
                           "tumor_area_range", "cam_fragmentation"]:
            s_fail = self._make_sanity([(check_name, "fail")])
            s_warn = self._make_sanity([(check_name, "warning")])
            r_fail = compute_reliability_score(**self._BASE, anatomical_sanity=s_fail)
            r_warn = compute_reliability_score(**self._BASE, anatomical_sanity=s_warn)
            assert r_fail.score <= r_warn.score, \
                f"{check_name}: fail ({r_fail.score}) should be <= warning ({r_warn.score})"

    def test_monotonicity_more_violations_lower_score(self):
        """Adding more violations always reduces or maintains the score."""
        s_1 = self._make_sanity([("skull_edge_overlap", "fail")])
        s_2 = self._make_sanity([
            ("skull_edge_overlap", "fail"),
            ("cam_fragmentation", "fail"),
        ])
        r_1 = compute_reliability_score(**self._BASE, anatomical_sanity=s_1)
        r_2 = compute_reliability_score(**self._BASE, anatomical_sanity=s_2)
        assert r_2.score <= r_1.score

    # ── combined penalty cap ──

    def test_combined_penalty_capped_at_40(self):
        """Total anatomical penalty is capped at 40 even with all fails."""
        sanity_all = self._make_sanity([
            ("cam_center_outside_brain", "fail"),  # 30
            ("skull_edge_overlap", "fail"),         # 20
            ("tumor_area_range", "fail"),           # 25
            ("cam_fragmentation", "fail"),          # 10 → raw total = 85
        ])
        baseline = compute_reliability_score(**self._BASE)
        result = compute_reliability_score(**self._BASE, anatomical_sanity=sanity_all)
        assert baseline.score - result.score == 40  # capped

    # ── reasons ──

    def test_anatomical_reasons_in_all_reasons(self):
        """Non-pass anatomical checks should appear in all_reasons."""
        sanity = self._make_sanity([
            ("cam_center_outside_brain", "fail"),
            ("skull_edge_overlap", "warning"),
            ("cam_fragmentation", "pass"),
        ])
        result = compute_reliability_score(**self._BASE, anatomical_sanity=sanity)
        anat_codes = [r.code for r in result.all_reasons
                      if r.code.startswith("anatomical_")]
        assert len(anat_codes) == 2  # fail + warning, not the pass

    def test_reasons_sorted_by_penalty_weight(self):
        """Higher-penalty checks should sort before lower in top_reasons."""
        sanity = self._make_sanity([
            ("cam_fragmentation", "fail"),          # penalty 10
            ("cam_center_outside_brain", "fail"),   # penalty 30
        ])
        result = compute_reliability_score(**self._BASE, anatomical_sanity=sanity)
        # top_reasons is sorted by (severity_order, -weight)
        # Both are "fail" severity, so cam_center (weight=0.30) before frag (0.10)
        top_codes = [r.code for r in result.top_reasons]
        center_idx = top_codes.index("anatomical_cam_center_outside_brain")
        frag_idx = top_codes.index("anatomical_cam_fragmentation")
        assert center_idx < frag_idx


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
