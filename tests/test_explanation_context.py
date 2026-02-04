#!/usr/bin/env python3
"""
Tests for explanation_context.py.

Validates formatting and "unknown" behavior for missing values.
"""

import pytest

from src.case_facts import CaseFacts
from src.explanation_context import (
    build_explanation_context,
    build_compact_context,
    context_to_dict,
)


class TestBuildExplanationContext:
    """Tests for build_explanation_context() function."""

    def test_full_data_formatting(self):
        """Test formatting with all fields populated."""
        facts = CaseFacts(
            predicted_class="glioma",
            confidence=0.85,
            area_px=1600,
            area_ratio=0.032,
            centroid_2d=(145.0, 128.0),
            voxel_count=12500,
            z_extent=25,
            z_bounds=(10, 35),
            volume_efficiency=0.72,
            volume_mm3=15000.0,
            dimensions_mm=(35.0, 28.0, 30.0),
            motion_detected=False,
            noise_detected=False,
        )

        context = build_explanation_context(facts)

        # Check prediction line
        assert "• Pred: glioma (p=0.85)" in context

        # Check 2D line
        assert "• 2D area: 1600 px" in context
        assert "~3.2%" in context
        assert "centroid:" in context

        # Check 3D line
        assert "• 3D:" in context
        assert "voxel_count=12500" in context
        assert "z_extent=25" in context
        assert "efficiency=0.72" in context

        # Check quality line
        assert "• Quality: motion=False, noise=False" in context

        # Check spatial line (volume)
        assert "• Spatial:" in context
        assert "volume=15000mm³" in context
        assert "dims=35.0x28.0x30.0mm" in context

    def test_missing_values_show_unknown(self):
        """Test that missing values display as 'unknown'."""
        facts = CaseFacts()  # All defaults

        context = build_explanation_context(facts)

        # Prediction should show unknown class with unknown confidence
        assert "unknown (p=unknown)" in context or "unknown" in context

        # 2D should show unknown
        assert "2D area: unknown" in context
        assert "unknown%" in context
        assert "centroid: unknown" in context

        # 3D should show unknown for missing values
        assert "voxel_count=unknown" in context
        assert "z_extent=unknown" in context
        assert "efficiency=unknown" in context

    def test_runner_up_included(self):
        """Test that runner-up prediction is included when provided."""
        facts = CaseFacts(
            predicted_class="glioma",
            confidence=0.82,
        )

        context = build_explanation_context(
            facts,
            runner_up=("meningioma", 0.12)
        )

        assert "glioma (p=0.82)" in context
        assert "runner-up meningioma (p=0.12)" in context

    def test_low_confidence_flag_shown(self):
        """Test that low confidence flag is displayed."""
        facts = CaseFacts(
            predicted_class="pituitary",
            confidence=0.45,  # Below 0.6 threshold
        )

        context = build_explanation_context(facts)

        assert "[LOW CONFIDENCE]" in context

    def test_session_info_optional(self):
        """Test that session info is only included when requested."""
        facts = CaseFacts(
            predicted_class="glioma",
            confidence=0.9,
            scan_id="test_scan_001",
            mode="atlas-only",
            input_type="2D_jpg",
        )

        # Without session info
        context_no_session = build_explanation_context(facts, include_session_info=False)
        assert "scan_id" not in context_no_session

        # With session info
        context_with_session = build_explanation_context(facts, include_session_info=True)
        assert "• Session:" in context_with_session
        assert "scan_id=test_scan_001" in context_with_session
        assert "mode=atlas-only" in context_with_session

    def test_partial_2d_data(self):
        """Test formatting with only some 2D fields available."""
        facts = CaseFacts(
            predicted_class="meningioma",
            confidence=0.88,
            area_px=2500,  # Has area but no centroid
            tumor_percentage=2.5,  # Has percentage
        )

        context = build_explanation_context(facts)

        assert "2D area: 2500 px" in context
        assert "~2.5%" in context
        assert "centroid: unknown" in context

    def test_z_bounds_formatting(self):
        """Test that z_bounds are formatted correctly when present."""
        facts = CaseFacts(
            predicted_class="glioma",
            confidence=0.9,
            voxel_count=5000,
            z_extent=20,
            z_bounds=(15, 35),
        )

        context = build_explanation_context(facts)

        assert "z_bounds=[15:35]" in context


class TestBuildCompactContext:
    """Tests for build_compact_context() function."""

    def test_compact_format(self):
        """Test that compact context produces single-line output."""
        facts = CaseFacts(
            predicted_class="glioma",
            confidence=0.85,
            area_px=1600,
            voxel_count=12500,
            motion_detected=True,
            noise_detected=False,
        )

        compact = build_compact_context(facts)

        # Should be single line
        assert "\n" not in compact

        # Should contain key info
        assert "glioma(0.85)" in compact
        assert "2D:1600px" in compact
        assert "3D:12500vox" in compact
        assert "motion=T" in compact
        assert "noise=F" in compact

    def test_compact_with_runner_up(self):
        """Test compact context with runner-up."""
        facts = CaseFacts(
            predicted_class="glioma",
            confidence=0.82,
        )

        compact = build_compact_context(facts, runner_up=("meningioma", 0.12))

        assert "glioma(0.82)" in compact
        assert "ru:meningioma(0.12)" in compact

    def test_compact_unknown_values(self):
        """Test compact format with missing values."""
        facts = CaseFacts()  # All defaults

        compact = build_compact_context(facts)

        assert "unknown(?)" in compact
        assert "2D:unknown" in compact
        assert "3D:0vox" in compact


class TestContextToDict:
    """Tests for context_to_dict() function."""

    def test_dict_structure(self):
        """Test that dict has expected structure."""
        facts = CaseFacts(
            predicted_class="glioma",
            confidence=0.85,
            area_px=1600,
            voxel_count=12500,
            motion_detected=True,
        )

        d = context_to_dict(facts)

        assert "prediction" in d
        assert "metrics_2d" in d
        assert "metrics_3d" in d
        assert "spatial" in d
        assert "quality" in d

        assert d["prediction"]["class"] == "glioma"
        assert d["prediction"]["confidence"] == 0.85
        assert d["metrics_2d"]["area_px"] == 1600
        assert d["metrics_3d"]["voxel_count"] == 12500
        assert d["quality"]["motion_detected"] is True

    def test_dict_with_runner_up(self):
        """Test that runner-up is included in dict."""
        facts = CaseFacts(
            predicted_class="glioma",
            confidence=0.82,
        )

        d = context_to_dict(facts, runner_up=("meningioma", 0.12))

        assert "runner_up" in d["prediction"]
        assert d["prediction"]["runner_up"]["class"] == "meningioma"
        assert d["prediction"]["runner_up"]["confidence"] == 0.12

    def test_dict_none_for_missing(self):
        """Test that missing values are None in dict."""
        facts = CaseFacts()  # All defaults

        d = context_to_dict(facts)

        assert d["prediction"]["confidence"] is None
        assert d["metrics_2d"]["area_px"] is None
        assert d["metrics_3d"]["voxel_count"] is None
        assert d["spatial"]["volume_mm3"] is None


class TestEdgeCases:
    """Edge case tests."""

    def test_zero_confidence(self):
        """Test handling of zero confidence."""
        facts = CaseFacts(
            predicted_class="notumor",
            confidence=0.0,
        )

        context = build_explanation_context(facts)

        assert "p=unknown" in context or "p=0.00" in context

    def test_very_small_values(self):
        """Test handling of very small metric values."""
        facts = CaseFacts(
            predicted_class="pituitary",
            confidence=0.95,
            area_px=10,
            volume_mm3=50.5,
            volume_efficiency=0.01,
        )

        context = build_explanation_context(facts)

        # Should format small values correctly
        assert "10 px" in context
        assert "50mm³" in context
        assert "efficiency=0.01" in context

    def test_none_runner_up_ignored(self):
        """Test that None runner-up doesn't affect output."""
        facts = CaseFacts(
            predicted_class="glioma",
            confidence=0.9,
        )

        context1 = build_explanation_context(facts, runner_up=None)
        context2 = build_explanation_context(facts, runner_up=(None, None))
        context3 = build_explanation_context(facts)

        # All should produce same prediction line (no runner-up)
        assert "runner-up" not in context1
        assert "runner-up" not in context2
        assert "runner-up" not in context3

    def test_centroid_with_float_values(self):
        """Test centroid formatting with float coordinates."""
        facts = CaseFacts(
            predicted_class="glioma",
            confidence=0.9,
            centroid_2d=(145.7, 128.3),
        )

        context = build_explanation_context(facts)

        # Should round to integers for display
        assert "y=128" in context
        assert "x=146" in context
