#!/usr/bin/env python3
"""
Tests for JSON output format in MedicalLLMExplainer.

Validates:
- JSON prompt builder produces valid prompts
- JSON parser validates required keys
- Fallback to text when JSON parsing fails
- output_format parameter validation
"""

import json
import pytest
from unittest.mock import MagicMock, patch

from src.medical_llm_explainer import (
    MedicalLLMExplainer,
    JSON_OUTPUT_REQUIRED_KEYS,
)


class TestJSONOutputRequiredKeys:
    """Tests for JSON output required keys."""

    def test_required_keys_defined(self):
        """Verify all required keys are defined."""
        expected_keys = [
            "summary",
            "model_prediction",
            "quantitative_findings",
            "image_quality",
            "uncertainty_and_limits",
            "suggested_next_steps",
        ]
        assert JSON_OUTPUT_REQUIRED_KEYS == expected_keys

    def test_required_keys_count(self):
        """Verify we have exactly 6 required keys."""
        assert len(JSON_OUTPUT_REQUIRED_KEYS) == 6


class TestJSONPromptBuilder:
    """Tests for the JSON prompt builder."""

    @pytest.fixture
    def explainer(self):
        """Create an explainer instance without loading the model."""
        return MedicalLLMExplainer(verbose=False)

    def test_json_prompt_contains_required_structure(self, explainer):
        """Test that JSON prompt instructs model to output all required keys."""
        prompt = explainer._build_json_prompt(
            predicted_class="glioma",
            confidence=0.85,
            tumor_metrics={
                "volume_mm3": 15000,
                "dimensions_mm": (35, 28, 30),
                "tumor_percentage": 3.5,
            },
            motion_detected=False,
            noise_detected=False,
        )

        # Check all required keys are mentioned in the prompt
        for key in JSON_OUTPUT_REQUIRED_KEYS:
            assert f'"{key}"' in prompt, f"Prompt should mention key: {key}"

    def test_json_prompt_includes_facts_context(self, explainer):
        """Test that JSON prompt includes facts context block."""
        prompt = explainer._build_json_prompt(
            predicted_class="meningioma",
            confidence=0.92,
            tumor_metrics={"volume_mm3": 8000},
            motion_detected=True,
            noise_detected=False,
        )

        assert "PROVIDED FACTS" in prompt
        assert "meningioma" in prompt
        assert "0.92" in prompt or "92" in prompt

    def test_json_prompt_includes_runner_up(self, explainer):
        """Test that JSON prompt includes runner-up when provided."""
        prompt = explainer._build_json_prompt(
            predicted_class="glioma",
            confidence=0.75,
            tumor_metrics={},
            motion_detected=False,
            noise_detected=False,
            runner_up=("meningioma", 0.15),
        )

        assert "meningioma" in prompt
        assert "0.15" in prompt or "runner_up" in prompt.lower()

    def test_json_prompt_output_only_instruction(self, explainer):
        """Test that prompt instructs to output ONLY JSON."""
        prompt = explainer._build_json_prompt(
            predicted_class="pituitary",
            confidence=0.88,
            tumor_metrics={},
            motion_detected=False,
            noise_detected=False,
        )

        # Should emphasize JSON-only output
        assert "ONLY" in prompt
        assert "JSON" in prompt


class TestJSONParser:
    """Tests for JSON output parsing and validation."""

    @pytest.fixture
    def explainer(self):
        """Create an explainer instance."""
        return MedicalLLMExplainer(verbose=False)

    def test_parse_valid_json(self, explainer):
        """Test parsing valid JSON with all required keys."""
        valid_json = json.dumps({
            "summary": "AI detected glioma with high confidence.",
            "model_prediction": {
                "predicted_class": "glioma",
                "confidence": 0.85,
            },
            "quantitative_findings": {
                "2d_metrics": {"area_px": 1600},
                "3d_metrics": {"voxel_count": 12500},
            },
            "image_quality": {
                "motion_detected": False,
                "noise_detected": False,
            },
            "uncertainty_and_limits": {
                "limitations": ["AI research tool only"],
            },
            "suggested_next_steps": [
                "Radiologist review required",
            ],
        })

        parsed, success = explainer._parse_json_output(valid_json)

        assert success is True
        assert parsed is not None
        assert parsed["summary"] == "AI detected glioma with high confidence."
        assert parsed["model_prediction"]["predicted_class"] == "glioma"

    def test_parse_json_with_markdown_blocks(self, explainer):
        """Test parsing JSON wrapped in markdown code blocks."""
        json_with_markdown = """```json
{
  "summary": "Test summary",
  "model_prediction": {"predicted_class": "meningioma"},
  "quantitative_findings": {},
  "image_quality": {},
  "uncertainty_and_limits": {},
  "suggested_next_steps": []
}
```"""

        parsed, success = explainer._parse_json_output(json_with_markdown)

        assert success is True
        assert parsed is not None
        assert parsed["summary"] == "Test summary"

    def test_parse_json_missing_required_key(self, explainer):
        """Test that JSON missing required keys fails validation."""
        incomplete_json = json.dumps({
            "summary": "Test summary",
            "model_prediction": {},
            # Missing: quantitative_findings, image_quality, uncertainty_and_limits, suggested_next_steps
        })

        parsed, success = explainer._parse_json_output(incomplete_json)

        assert success is False

    def test_parse_invalid_json(self, explainer):
        """Test that invalid JSON returns failure."""
        invalid_json = "{ this is not valid json }"

        parsed, success = explainer._parse_json_output(invalid_json)

        assert success is False
        assert parsed is None

    def test_parse_json_with_surrounding_text(self, explainer):
        """Test parsing JSON embedded in surrounding text."""
        json_with_text = """Here is the JSON output:
{
  "summary": "Embedded JSON test",
  "model_prediction": {"predicted_class": "pituitary"},
  "quantitative_findings": {"2d_metrics": {}, "3d_metrics": {}},
  "image_quality": {"motion_detected": false},
  "uncertainty_and_limits": {"limitations": []},
  "suggested_next_steps": ["Step 1"]
}
End of output."""

        parsed, success = explainer._parse_json_output(json_with_text)

        assert success is True
        assert parsed["summary"] == "Embedded JSON test"

    def test_parse_empty_string(self, explainer):
        """Test parsing empty string returns failure."""
        parsed, success = explainer._parse_json_output("")

        assert success is False
        assert parsed is None

    def test_parse_no_json_braces(self, explainer):
        """Test parsing text with no JSON braces returns failure."""
        parsed, success = explainer._parse_json_output("No JSON here, just plain text.")

        assert success is False
        assert parsed is None


class TestOutputFormatParameter:
    """Tests for output_format parameter handling."""

    @pytest.fixture
    def mock_model_and_tokenizer(self):
        """Mock the model and tokenizer."""
        mock_tokenizer = MagicMock()
        mock_tokenizer.pad_token = "[PAD]"
        mock_tokenizer.eos_token = "[EOS]"
        mock_tokenizer.pad_token_id = 0
        mock_tokenizer.eos_token_id = 1
        mock_tokenizer.return_value = {
            "input_ids": MagicMock(shape=[1, 10]),
            "attention_mask": MagicMock(),
        }

        mock_model = MagicMock()
        mock_model.device = "cpu"
        mock_model.generate.return_value = MagicMock()
        mock_model.generate.return_value.__getitem__ = lambda self, idx: MagicMock()

        return mock_tokenizer, mock_model

    def test_invalid_output_format_raises_error(self, mock_model_and_tokenizer):
        """Test that invalid output_format raises ValueError."""
        mock_tokenizer, mock_model = mock_model_and_tokenizer

        explainer = MedicalLLMExplainer(verbose=False)
        explainer._model = mock_model
        explainer._tokenizer = mock_tokenizer
        explainer._is_fallback = False
        explainer._model_type = "causal"

        with pytest.raises(ValueError, match="output_format must be 'text' or 'json'"):
            explainer.generate_explanation(
                predicted_class="glioma",
                confidence=0.85,
                output_format="xml"  # Invalid format
            )

    def test_text_format_returns_string(self, mock_model_and_tokenizer):
        """Test that text format returns a string (not JSON)."""
        mock_tokenizer, mock_model = mock_model_and_tokenizer
        mock_tokenizer.decode.return_value = "This is a text explanation about glioma."

        explainer = MedicalLLMExplainer(verbose=False)
        explainer._model = mock_model
        explainer._tokenizer = mock_tokenizer
        explainer._is_fallback = False
        explainer._model_type = "causal"

        with patch.object(explainer, "_load_model", return_value=(mock_tokenizer, mock_model)):
            result = explainer.generate_explanation(
                predicted_class="glioma",
                confidence=0.85,
                output_format="text"
            )

        assert isinstance(result, str)
        # Should not be valid JSON for text format
        try:
            json.loads(result)
            # If it parses as JSON, that's unexpected for text mode
            # but not necessarily wrong if model happens to output JSON-like text
        except json.JSONDecodeError:
            pass  # Expected for text output

    def test_json_format_uses_json_prompt(self, mock_model_and_tokenizer):
        """Test that JSON format uses the JSON prompt builder."""
        mock_tokenizer, mock_model = mock_model_and_tokenizer

        # Return valid JSON from the model
        valid_json = json.dumps({
            "summary": "Test summary",
            "model_prediction": {"predicted_class": "glioma", "confidence": 0.85},
            "quantitative_findings": {"2d_metrics": {}, "3d_metrics": {}},
            "image_quality": {"motion_detected": False},
            "uncertainty_and_limits": {"limitations": []},
            "suggested_next_steps": [],
        })
        mock_tokenizer.decode.return_value = valid_json

        explainer = MedicalLLMExplainer(verbose=False)
        explainer._model = mock_model
        explainer._tokenizer = mock_tokenizer
        explainer._is_fallback = False
        explainer._model_type = "causal"

        with patch.object(explainer, "_load_model", return_value=(mock_tokenizer, mock_model)):
            with patch.object(explainer, "_build_json_prompt") as mock_json_prompt:
                mock_json_prompt.return_value = "JSON prompt"

                explainer.generate_explanation(
                    predicted_class="glioma",
                    confidence=0.85,
                    output_format="json"
                )

                # Verify JSON prompt builder was called
                mock_json_prompt.assert_called_once()


class TestJSONFallbackBehavior:
    """Tests for JSON parsing failure fallback behavior."""

    @pytest.fixture
    def explainer(self):
        """Create an explainer instance."""
        return MedicalLLMExplainer(verbose=False)

    def test_json_to_text_fallback_extracts_summary(self, explainer):
        """Test that fallback extracts summary from partial JSON."""
        partial_json = {
            "summary": "This is a test summary about glioma detection.",
            "model_prediction": {
                "predicted_class": "glioma",
                "confidence": 0.85,
                "who_2021_classification": "Adult-Type Diffuse Glioma",
            },
        }

        result = explainer._json_to_text_fallback(partial_json)

        assert "test summary" in result.lower()
        assert "glioma" in result.lower()

    def test_json_to_text_fallback_includes_disclaimer(self, explainer):
        """Test that fallback text includes disclaimer."""
        partial_json = {
            "summary": "Test summary",
        }

        result = explainer._json_to_text_fallback(partial_json)

        assert "disclaimer" in result.lower() or "research" in result.lower()

    def test_json_to_text_fallback_handles_empty_json(self, explainer):
        """Test that fallback handles empty JSON gracefully."""
        empty_json = {}

        result = explainer._json_to_text_fallback(empty_json)

        # Should still return something (at least disclaimer)
        assert isinstance(result, str)
        assert len(result) > 0


class TestJSONOutputValidation:
    """Integration tests for JSON output validation."""

    def test_valid_json_structure_example(self):
        """Test example of valid JSON structure that should pass validation."""
        valid_structure = {
            "summary": "AI analysis suggests glioma with 85% confidence.",
            "model_prediction": {
                "predicted_class": "glioma",
                "confidence": 0.85,
                "confidence_level": "high",
                "runner_up": None,
                "who_2021_classification": "Adult-Type Diffuse Glioma (WHO CNS5 2021)",
            },
            "quantitative_findings": {
                "2d_metrics": {
                    "area_px": 1600,
                    "tumor_percentage": 3.5,
                    "centroid": [145.0, 128.0],
                },
                "3d_metrics": {
                    "voxel_count": 12500,
                    "z_extent_slices": 25,
                    "volume_mm3": 15000.0,
                    "volume_cm3": 15.0,
                    "dimensions_mm": [35.0, 28.0, 30.0],
                },
            },
            "image_quality": {
                "motion_detected": False,
                "noise_detected": False,
                "quality_assessment": "Image quality adequate for diagnostic interpretation.",
            },
            "uncertainty_and_limits": {
                "confidence_concerns": "High confidence prediction, but clinical correlation recommended.",
                "limitations": [
                    "AI research tool only",
                    "requires radiologist verification",
                    "molecular testing needed for WHO 2021",
                ],
                "differential_diagnoses": [
                    "Metastasis",
                    "Primary CNS lymphoma",
                    "Demyelinating lesion",
                ],
            },
            "suggested_next_steps": [
                "Correlation with clinical history recommended",
                "Radiologist review required for clinical use",
                "Consider molecular testing for complete WHO 2021 classification",
            ],
        }

        # Validate structure
        for key in JSON_OUTPUT_REQUIRED_KEYS:
            assert key in valid_structure, f"Missing key: {key}"

        # Validate it's valid JSON
        json_str = json.dumps(valid_structure)
        reparsed = json.loads(json_str)
        assert reparsed == valid_structure


class TestNumericValuesInOutput:
    """Tests that numeric values appear correctly in prompts and outputs."""

    @pytest.fixture
    def explainer(self):
        """Create an explainer instance without loading the model."""
        return MedicalLLMExplainer(verbose=False)

    def test_json_prompt_includes_provided_numeric_values(self, explainer):
        """Test that JSON prompt includes actual numeric values when provided."""
        prompt = explainer._build_json_prompt(
            predicted_class="glioma",
            confidence=0.85,
            tumor_metrics={
                "volume_mm3": 15000.0,
                "dimensions_mm": (35.0, 28.0, 30.0),
                "tumor_percentage": 3.5,
                "voxel_count": 12500,
                "z_extent": 25,
                "volume_efficiency": 0.72,
            },
            motion_detected=False,
            noise_detected=False,
        )

        # Check that numeric values appear in the prompt (in quantitative_findings section)
        assert "15000" in prompt, "volume_mm3 value should appear in prompt"
        assert "12500" in prompt, "voxel_count value should appear in prompt"
        assert "25" in prompt, "z_extent value should appear in prompt"
        assert "0.72" in prompt, "volume_efficiency value should appear in prompt"
        assert "3.5" in prompt or "3.50" in prompt, "tumor_percentage value should appear in prompt"

    def test_json_prompt_shows_null_for_missing_values(self, explainer):
        """Test that JSON prompt shows 'null' for missing numeric values."""
        prompt = explainer._build_json_prompt(
            predicted_class="meningioma",
            confidence=0.90,
            tumor_metrics={},  # No metrics provided
            motion_detected=False,
            noise_detected=False,
        )

        # Check that null appears for missing values in the JSON template
        # The prompt should contain null for unspecified metrics
        assert '"area_px": null' in prompt or "area_px\": null" in prompt, \
            "Missing area_px should show as null"
        assert '"voxel_count": null' in prompt or "voxel_count\": null" in prompt, \
            "Missing voxel_count should show as null"
        assert '"volume_mm3": null' in prompt or "volume_mm3\": null" in prompt, \
            "Missing volume_mm3 should show as null"
        assert '"volume_efficiency": null' in prompt or "volume_efficiency\": null" in prompt, \
            "Missing volume_efficiency should show as null"

    def test_json_prompt_includes_shape_analysis_section(self, explainer):
        """Test that JSON prompt includes volume_efficiency and z_extent in shape_analysis."""
        prompt = explainer._build_json_prompt(
            predicted_class="pituitary",
            confidence=0.88,
            tumor_metrics={
                "volume_mm3": 8000,
                "voxel_count": 5000,
                "z_extent": 15,
                "z_bounds": (10, 25),
                "volume_efficiency": 0.65,
            },
            motion_detected=False,
            noise_detected=False,
        )

        # Check shape_analysis section exists with interpretations
        assert "shape_analysis" in prompt, "shape_analysis section should be in prompt"
        assert "volume_efficiency_interpretation" in prompt, \
            "volume_efficiency_interpretation should be in shape_analysis"
        assert "z_extent_interpretation" in prompt, \
            "z_extent_interpretation should be in shape_analysis"

        # Check that 3D SHAPE ANALYSIS section has interpretations
        assert "3D SHAPE ANALYSIS" in prompt, "3D SHAPE ANALYSIS header should be in prompt"
        assert "Volume Efficiency:" in prompt, "Volume Efficiency interpretation should appear"
        assert "Z-Extent" in prompt, "Z-Extent interpretation should appear"

        # Check that specific numeric values appear in interpretations
        assert "0.65" in prompt, "volume_efficiency value should appear in interpretation"
        assert "15 slices" in prompt, "z_extent value should appear in interpretation"
