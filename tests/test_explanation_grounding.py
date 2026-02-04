#!/usr/bin/env python3
"""
Tests for explanation grounding - ensures JSON output includes actual measured values.

These tests prevent the LLM from drifting back into generic answers by verifying
that specific numeric values from CaseFacts appear in the generated JSON output.

Key assertions:
- predicted_class + confidence appear in model_prediction
- area_ratio or area_px appear in 2d_metrics
- voxel_count and z_extent appear in 3d_metrics
- volume_efficiency appears in 3d_metrics or shape_analysis
"""

import json
import pytest
from unittest.mock import MagicMock, patch

from src.medical_llm_explainer import MedicalLLMExplainer, JSON_OUTPUT_REQUIRED_KEYS
from src.case_facts import CaseFacts


class TestExplanationGroundingWithFullCaseFacts:
    """Tests that JSON output is grounded in actual CaseFacts values."""

    @pytest.fixture
    def fully_populated_case_facts(self):
        """Create a CaseFacts with all fields populated."""
        return CaseFacts(
            # Classification
            predicted_class="glioma",
            confidence=0.87,
            # 2D Metrics
            area_px=1850,
            area_ratio=0.035,
            centroid_2d=(145.5, 128.3),
            threshold_used=0.5,
            components_found=3,
            kept_components=1,
            # 3D Metrics
            voxel_count=14500,
            z_extent=28,
            z_bounds=(12, 40),
            centroid_3d=(72.5, 64.2, 26.0),
            volume_efficiency=0.68,
            # Spatial/Physical Metrics
            spacing_mm=(1.0, 1.0, 3.0),
            dimensions_mm=(38.5, 32.0, 35.0),
            volume_mm3=18500.0,
            tumor_percentage=3.8,
            # Quality Flags
            motion_detected=False,
            noise_detected=False,
            # Session Info
            scan_id="test_scan_001",
            output_dir="/tmp/test_output",
            tumor_type="glioma",
            input_type="nifti_volume",
            mode="atlas-only",
        )

    @pytest.fixture
    def tumor_metrics_from_case_facts(self, fully_populated_case_facts):
        """Convert CaseFacts to tumor_metrics dict."""
        facts = fully_populated_case_facts
        return {
            'tumor_percentage': facts.tumor_percentage,
            'volume_mm3': facts.volume_mm3,
            'dimensions_mm': facts.dimensions_mm,
            'area_px': facts.area_px,
            'area_ratio': facts.area_ratio,
            'centroid_2d': facts.centroid_2d,
            'voxel_count': facts.voxel_count,
            'z_extent': facts.z_extent,
            'z_bounds': facts.z_bounds,
            'volume_efficiency': facts.volume_efficiency,
        }

    @pytest.fixture
    def explainer(self):
        """Create an explainer instance without loading the model."""
        return MedicalLLMExplainer(verbose=False)

    def test_json_prompt_includes_predicted_class_and_confidence(
        self, explainer, fully_populated_case_facts, tumor_metrics_from_case_facts
    ):
        """Test that JSON prompt includes predicted_class and confidence values."""
        facts = fully_populated_case_facts

        prompt = explainer._build_json_prompt(
            predicted_class=facts.predicted_class,
            confidence=facts.confidence,
            tumor_metrics=tumor_metrics_from_case_facts,
            motion_detected=facts.motion_detected,
            noise_detected=facts.noise_detected,
        )

        # Verify predicted_class appears
        assert f'"{facts.predicted_class}"' in prompt or facts.predicted_class in prompt, \
            f"predicted_class '{facts.predicted_class}' should appear in prompt"

        # Verify confidence value appears (as decimal or percentage)
        assert "0.87" in prompt or "87" in prompt, \
            f"confidence value 0.87 should appear in prompt"

        # Verify it's in model_prediction section
        assert '"predicted_class": "glioma"' in prompt, \
            "predicted_class should be in model_prediction section"
        assert '"confidence": 0.87' in prompt, \
            "confidence should be in model_prediction section"

    def test_json_prompt_includes_area_metrics(
        self, explainer, fully_populated_case_facts, tumor_metrics_from_case_facts
    ):
        """Test that JSON prompt includes area_px or area_ratio."""
        facts = fully_populated_case_facts

        prompt = explainer._build_json_prompt(
            predicted_class=facts.predicted_class,
            confidence=facts.confidence,
            tumor_metrics=tumor_metrics_from_case_facts,
            motion_detected=facts.motion_detected,
            noise_detected=facts.noise_detected,
        )

        # Verify area_px appears
        assert "1850" in prompt, \
            f"area_px value {facts.area_px} should appear in prompt"

        # Verify it's in the 2d_metrics section
        assert '"area_px": 1850' in prompt, \
            "area_px should be in 2d_metrics section with correct value"

        # Verify tumor_percentage appears
        assert "3.8" in prompt or "3.80" in prompt, \
            f"tumor_percentage {facts.tumor_percentage} should appear in prompt"

    def test_json_prompt_includes_voxel_count_and_z_extent(
        self, explainer, fully_populated_case_facts, tumor_metrics_from_case_facts
    ):
        """Test that JSON prompt includes voxel_count and z_extent."""
        facts = fully_populated_case_facts

        prompt = explainer._build_json_prompt(
            predicted_class=facts.predicted_class,
            confidence=facts.confidence,
            tumor_metrics=tumor_metrics_from_case_facts,
            motion_detected=facts.motion_detected,
            noise_detected=facts.noise_detected,
        )

        # Verify voxel_count appears
        assert "14500" in prompt, \
            f"voxel_count value {facts.voxel_count} should appear in prompt"

        # Verify z_extent appears
        assert "28" in prompt, \
            f"z_extent value {facts.z_extent} should appear in prompt"

        # Verify they're in the 3d_metrics section
        assert '"voxel_count": 14500' in prompt, \
            "voxel_count should be in 3d_metrics section"
        assert '"z_extent_slices": 28' in prompt, \
            "z_extent should be in 3d_metrics section as z_extent_slices"

    def test_json_prompt_includes_volume_efficiency(
        self, explainer, fully_populated_case_facts, tumor_metrics_from_case_facts
    ):
        """Test that JSON prompt includes volume_efficiency."""
        facts = fully_populated_case_facts

        prompt = explainer._build_json_prompt(
            predicted_class=facts.predicted_class,
            confidence=facts.confidence,
            tumor_metrics=tumor_metrics_from_case_facts,
            motion_detected=facts.motion_detected,
            noise_detected=facts.noise_detected,
        )

        # Verify volume_efficiency appears (value is 0.68)
        assert "0.68" in prompt, \
            f"volume_efficiency value {facts.volume_efficiency} should appear in prompt"

        # Verify it's in 3d_metrics or shape_analysis section
        has_in_3d = '"volume_efficiency": 0.68' in prompt
        has_in_shape = "volume_efficiency" in prompt and "0.68" in prompt

        assert has_in_3d or has_in_shape, \
            "volume_efficiency should appear in 3d_metrics or shape_analysis section"

    def test_json_prompt_includes_volume_mm3(
        self, explainer, fully_populated_case_facts, tumor_metrics_from_case_facts
    ):
        """Test that JSON prompt includes volume_mm3."""
        facts = fully_populated_case_facts

        prompt = explainer._build_json_prompt(
            predicted_class=facts.predicted_class,
            confidence=facts.confidence,
            tumor_metrics=tumor_metrics_from_case_facts,
            motion_detected=facts.motion_detected,
            noise_detected=facts.noise_detected,
        )

        # Verify volume_mm3 appears (value is 18500.0)
        assert "18500" in prompt, \
            f"volume_mm3 value {facts.volume_mm3} should appear in prompt"

    def test_json_prompt_includes_dimensions_mm(
        self, explainer, fully_populated_case_facts, tumor_metrics_from_case_facts
    ):
        """Test that JSON prompt includes dimensions_mm."""
        facts = fully_populated_case_facts

        prompt = explainer._build_json_prompt(
            predicted_class=facts.predicted_class,
            confidence=facts.confidence,
            tumor_metrics=tumor_metrics_from_case_facts,
            motion_detected=facts.motion_detected,
            noise_detected=facts.noise_detected,
        )

        # Verify dimensions appear (38.5, 32.0, 35.0)
        assert "38.5" in prompt, "dimension A should appear in prompt"
        assert "32.0" in prompt, "dimension B should appear in prompt"
        assert "35.0" in prompt, "dimension C should appear in prompt"


class TestGroundingPreventsDrift:
    """Tests that ensure grounding prevents generic/drifted answers."""

    @pytest.fixture
    def explainer(self):
        """Create an explainer instance."""
        return MedicalLLMExplainer(verbose=False)

    def test_low_confidence_triggers_caution_language(self, explainer):
        """Test that low confidence (<0.6) triggers caution in prompt."""
        prompt = explainer._build_json_prompt(
            predicted_class="meningioma",
            confidence=0.45,  # Low confidence
            tumor_metrics={
                'volume_mm3': 5000,
                'voxel_count': 3000,
                'z_extent': 15,
                'volume_efficiency': 0.55,
            },
            motion_detected=False,
            noise_detected=False,
        )

        # Should contain caution language
        assert "LOW CONFIDENCE" in prompt.upper() or "CAUTION" in prompt.upper(), \
            "Low confidence should trigger caution language in prompt"

        # Confidence level should be "low"
        assert '"confidence_level": "low"' in prompt, \
            "Low confidence should set confidence_level to 'low'"

    def test_notumor_triggers_caveat_language(self, explainer):
        """Test that notumor prediction triggers appropriate caveat."""
        prompt = explainer._build_json_prompt(
            predicted_class="notumor",
            confidence=0.92,
            tumor_metrics={},
            motion_detected=False,
            noise_detected=False,
        )

        # Should mention that no tumor doesn't exclude pathology
        prompt_lower = prompt.lower()
        has_caveat = (
            "does not exclude" in prompt_lower or
            "not exclude" in prompt_lower or
            "no tumor" in prompt_lower
        )
        assert has_caveat, \
            "notumor prediction should include caveat about not excluding pathology"

    def test_missing_metrics_show_null_not_generic_values(self, explainer):
        """Test that missing metrics show null, not generic/invented values."""
        prompt = explainer._build_json_prompt(
            predicted_class="pituitary",
            confidence=0.75,
            tumor_metrics={},  # Empty - no metrics provided
            motion_detected=False,
            noise_detected=False,
        )

        # Missing values should be null, not generic numbers
        assert '"area_px": null' in prompt, \
            "Missing area_px should be null, not a generic value"
        assert '"voxel_count": null' in prompt, \
            "Missing voxel_count should be null, not a generic value"
        assert '"volume_mm3": null' in prompt, \
            "Missing volume_mm3 should be null, not a generic value"
        assert '"volume_efficiency": null' in prompt, \
            "Missing volume_efficiency should be null, not a generic value"

    def test_shape_analysis_interpretation_included(self, explainer):
        """Test that shape analysis interpretation is included for provided metrics."""
        prompt = explainer._build_json_prompt(
            predicted_class="glioma",
            confidence=0.85,
            tumor_metrics={
                'volume_efficiency': 0.72,
                'z_extent': 25,
                'z_bounds': (10, 35),
            },
            motion_detected=False,
            noise_detected=False,
        )

        # Should have shape_analysis section
        assert "shape_analysis" in prompt, \
            "Prompt should include shape_analysis section"

        # Should have interpretations
        assert "volume_efficiency_interpretation" in prompt, \
            "Prompt should include volume_efficiency_interpretation"
        assert "z_extent_interpretation" in prompt, \
            "Prompt should include z_extent_interpretation"

        # The interpretation should reference the actual values
        assert "0.72" in prompt, "Volume efficiency value should be in interpretation"
        assert "25" in prompt, "Z-extent value should be in interpretation"


class TestJSONOutputStructureForGrounding:
    """Tests for JSON output structure that supports grounding."""

    @pytest.fixture
    def explainer(self):
        """Create an explainer instance."""
        return MedicalLLMExplainer(verbose=False)

    def test_all_required_keys_present_in_prompt_template(self, explainer):
        """Test that prompt template includes all required JSON keys."""
        prompt = explainer._build_json_prompt(
            predicted_class="glioma",
            confidence=0.85,
            tumor_metrics={
                'area_px': 1000,
                'voxel_count': 5000,
                'volume_efficiency': 0.6,
            },
            motion_detected=False,
            noise_detected=False,
        )

        for key in JSON_OUTPUT_REQUIRED_KEYS:
            assert f'"{key}"' in prompt, \
                f"Required key '{key}' should appear in JSON prompt template"

    def test_centroid_formatted_correctly(self, explainer):
        """Test that centroid coordinates are formatted correctly."""
        prompt = explainer._build_json_prompt(
            predicted_class="meningioma",
            confidence=0.90,
            tumor_metrics={
                'centroid_2d': (145.7, 128.3),
            },
            motion_detected=False,
            noise_detected=False,
        )

        # Centroid should be formatted as array
        assert "[145.7, 128.3]" in prompt or "[145.7,128.3]" in prompt, \
            "Centroid should be formatted as [x, y] array"

    def test_runner_up_included_when_provided(self, explainer):
        """Test that runner-up prediction is included in JSON when provided."""
        prompt = explainer._build_json_prompt(
            predicted_class="glioma",
            confidence=0.75,
            tumor_metrics={},
            motion_detected=False,
            noise_detected=False,
            runner_up=("meningioma", 0.18),
        )

        assert "meningioma" in prompt, \
            "Runner-up class should appear in prompt"
        assert "0.18" in prompt, \
            "Runner-up confidence should appear in prompt"


class TestInterpretationMethods:
    """Tests for the interpretation helper methods used in grounding."""

    @pytest.fixture
    def explainer(self):
        """Create an explainer instance."""
        return MedicalLLMExplainer(verbose=False)

    def test_volume_efficiency_interpretation_high(self, explainer):
        """Test volume efficiency interpretation for high values (>0.7)."""
        result = explainer._interpret_volume_efficiency(0.75)

        assert "0.75" in result, "Should include the actual value"
        assert "uniform" in result.lower() or "spherical" in result.lower(), \
            "High efficiency should suggest uniform/spherical shape"

    def test_volume_efficiency_interpretation_medium(self, explainer):
        """Test volume efficiency interpretation for medium values (0.4-0.7)."""
        result = explainer._interpret_volume_efficiency(0.55)

        assert "0.55" in result, "Should include the actual value"
        assert "irregular" in result.lower() or "moderate" in result.lower(), \
            "Medium efficiency should suggest moderate irregularity"

    def test_volume_efficiency_interpretation_low(self, explainer):
        """Test volume efficiency interpretation for low values (<0.4)."""
        result = explainer._interpret_volume_efficiency(0.25)

        assert "0.25" in result, "Should include the actual value"
        assert "irregular" in result.lower() or "tapered" in result.lower() or "infiltrative" in result.lower(), \
            "Low efficiency should suggest irregular/infiltrative shape"

    def test_volume_efficiency_interpretation_zero(self, explainer):
        """Test volume efficiency interpretation for zero/missing values."""
        result = explainer._interpret_volume_efficiency(0.0)

        assert "not available" in result.lower(), \
            "Zero value should indicate not available"

    def test_z_extent_interpretation_small(self, explainer):
        """Test z-extent interpretation for small values (<10)."""
        result = explainer._interpret_z_extent(8, (5, 13))

        assert "8" in result, "Should include the actual value"
        assert "superficial" in result.lower() or "localized" in result.lower(), \
            "Small z-extent should suggest superficial/localized"

    def test_z_extent_interpretation_medium(self, explainer):
        """Test z-extent interpretation for medium values (10-30)."""
        result = explainer._interpret_z_extent(20, (10, 30))

        assert "20" in result, "Should include the actual value"
        assert "moderate" in result.lower(), \
            "Medium z-extent should suggest moderate involvement"

    def test_z_extent_interpretation_large(self, explainer):
        """Test z-extent interpretation for large values (>30)."""
        result = explainer._interpret_z_extent(45, (5, 50))

        assert "45" in result, "Should include the actual value"
        assert "extensive" in result.lower() or "deep" in result.lower(), \
            "Large z-extent should suggest extensive spread"

    def test_z_extent_interpretation_includes_bounds(self, explainer):
        """Test z-extent interpretation includes slice bounds when provided."""
        result = explainer._interpret_z_extent(25, (12, 37))

        assert "12" in result and "37" in result, \
            "Should include z_bounds slice numbers"

    def test_z_extent_interpretation_zero(self, explainer):
        """Test z-extent interpretation for zero/missing values."""
        result = explainer._interpret_z_extent(0, None)

        assert "not available" in result.lower(), \
            "Zero value should indicate not available"
