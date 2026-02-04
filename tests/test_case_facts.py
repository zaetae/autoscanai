#!/usr/bin/env python3
"""
Tests for CaseFacts dataclass and extraction functions.

Validates that extraction never crashes on missing fields and that
defaults are applied correctly.
"""

import json
import pytest
from pathlib import Path


class TestCaseFactsDefaults:
    """Tests that CaseFacts handles missing fields without crashing."""

    def test_empty_dict_returns_valid_case_facts(self):
        """Creating CaseFacts from empty dict should not crash."""
        from src.case_facts import CaseFacts

        facts = CaseFacts.from_dict({})

        assert facts.predicted_class == "unknown"
        assert facts.confidence == 0.0
        assert facts.area_px == 0
        assert facts.voxel_count == 0
        assert facts.volume_mm3 == 0.0
        assert facts.motion_detected is False
        assert facts.noise_detected is False

    def test_none_values_handled_gracefully(self):
        """None values should be handled without crashing."""
        from src.case_facts import CaseFacts

        data = {
            "predicted_class": None,
            "confidence": None,
            "centroid_2d": None,
            "centroid_3d": None,
            "dimensions_mm": None,
        }

        # Should not raise
        facts = CaseFacts.from_dict(data)

        # Should have defaults
        assert facts.centroid_2d is None
        assert facts.centroid_3d is None
        assert facts.dimensions_mm is None

    def test_partial_data_fills_defaults(self):
        """Partial data should fill missing fields with defaults."""
        from src.case_facts import CaseFacts

        data = {
            "predicted_class": "glioma",
            "confidence": 0.85,
            # All other fields missing
        }

        facts = CaseFacts.from_dict(data)

        assert facts.predicted_class == "glioma"
        assert facts.confidence == 0.85
        assert facts.area_px == 0  # Default
        assert facts.voxel_count == 0  # Default
        assert facts.motion_detected is False  # Default

    def test_low_confidence_flag_auto_set(self):
        """Low confidence (<0.6) should auto-set low_confidence_flag."""
        from src.case_facts import CaseFacts

        # Low confidence
        facts_low = CaseFacts.from_dict({"confidence": 0.45})
        assert facts_low.low_confidence_flag is True

        # High confidence
        facts_high = CaseFacts.from_dict({"confidence": 0.85})
        assert facts_high.low_confidence_flag is False

        # Boundary (exactly 0.6)
        facts_boundary = CaseFacts.from_dict({"confidence": 0.6})
        assert facts_boundary.low_confidence_flag is False

    def test_tumor_type_alias(self):
        """tumor_type should be an alias for predicted_class."""
        from src.case_facts import CaseFacts

        # When only predicted_class is set
        facts1 = CaseFacts.from_dict({"predicted_class": "meningioma"})
        assert facts1.tumor_type == "meningioma"

        # When only tumor_type is set
        facts2 = CaseFacts.from_dict({"tumor_type": "pituitary"})
        assert facts2.predicted_class == "pituitary"

        # When both are set, tumor_type takes precedence for tumor_type field
        facts3 = CaseFacts.from_dict({
            "predicted_class": "glioma",
            "tumor_type": "glioblastoma"
        })
        assert facts3.predicted_class == "glioma"
        assert facts3.tumor_type == "glioblastoma"


class TestCaseFactsFromSession:
    """Tests for case_facts_from_session() function."""

    def test_empty_session_state(self):
        """Empty session state should return valid CaseFacts."""
        from src.case_facts import case_facts_from_session

        facts = case_facts_from_session({})

        assert facts.predicted_class == "unknown"
        assert facts.confidence == 0.0
        assert facts.scan_id is None
        assert facts.output_dir is None

    def test_none_session_state(self):
        """None-like session state should not crash."""
        from src.case_facts import case_facts_from_session

        # Pass empty dict (simulating empty session)
        facts = case_facts_from_session({})
        assert facts is not None

    def test_session_with_basic_fields(self):
        """Session with basic fields should extract correctly."""
        from src.case_facts import case_facts_from_session

        session = {
            "predicted_class": "glioma",
            "confidence": 0.92,
            "motion_detected": True,
            "tumor_volume_mm3": 15000.0,
            "tumor_dimensions_mm": (35, 28, 30),
            "stage2_scan_id": "test_scan_001",
        }

        facts = case_facts_from_session(session)

        assert facts.predicted_class == "glioma"
        assert facts.confidence == 0.92
        assert facts.motion_detected is True
        assert facts.volume_mm3 == 15000.0
        assert facts.dimensions_mm == (35, 28, 30)
        assert facts.scan_id == "test_scan_001"

    def test_session_with_stage2_result(self):
        """Session with stage2_result should extract nested data."""
        from src.case_facts import case_facts_from_session

        session = {
            "stage2_result": {
                "tumor_type": "meningioma",
                "confidence": 0.88,
                "voxel_count": 5000,
                "z_extent": 25,
                "z_bounds": (10, 35),
                "volume_mm3": 12000.0,
                "3d_status": {
                    "mode": "atlas-only",
                    "input_type_used": "2D_jpg",
                    "mask_postprocess": {
                        "area_px": 8500,
                        "threshold_used": 0.35,
                        "components_found": 3,
                        "kept_components": 1,
                    }
                }
            }
        }

        facts = case_facts_from_session(session)

        assert facts.predicted_class == "meningioma"
        assert facts.voxel_count == 5000
        assert facts.z_extent == 25
        assert facts.z_bounds == (10, 35)
        assert facts.area_px == 8500
        assert facts.threshold_used == 0.35
        assert facts.components_found == 3
        assert facts.kept_components == 1
        assert facts.mode == "atlas-only"
        assert facts.input_type == "2D_jpg"

    def test_session_with_alternative_field_names(self):
        """Session with alternative field names (is_motion, is_noisy)."""
        from src.case_facts import case_facts_from_session

        session = {
            "is_motion": True,
            "is_noisy": True,
        }

        facts = case_facts_from_session(session)

        assert facts.motion_detected is True
        assert facts.noise_detected is True


class TestCaseFactsFrom3dStatus:
    """Tests for case_facts_from_3d_status() function."""

    def test_empty_status(self):
        """Empty 3d_status should return valid CaseFacts."""
        from src.case_facts import case_facts_from_3d_status

        facts = case_facts_from_3d_status({})

        assert facts.predicted_class == "unknown"
        assert facts.mode == "unknown"

    def test_status_with_mask_postprocess(self):
        """Status with mask_postprocess should extract correctly."""
        from src.case_facts import case_facts_from_3d_status

        status = {
            "tumor_type": "pituitary",
            "mode": "hybrid",
            "input_type_used": "nifti_volume",
            "mask_postprocess": {
                "area_px": 2500,
                "threshold_used": 0.42,
                "components_found": 2,
                "kept_components": 1,
            }
        }

        facts = case_facts_from_3d_status(
            status,
            predicted_class="pituitary",
            confidence=0.78,
            motion_detected=False,
        )

        assert facts.predicted_class == "pituitary"
        assert facts.confidence == 0.78
        assert facts.tumor_type == "pituitary"
        assert facts.area_px == 2500
        assert facts.threshold_used == 0.42
        assert facts.mode == "hybrid"
        assert facts.input_type == "nifti_volume"


class TestCaseFactsSerialization:
    """Tests for serialization methods."""

    def test_to_dict(self):
        """to_dict() should return a clean dictionary."""
        from src.case_facts import CaseFacts

        facts = CaseFacts(
            predicted_class="glioma",
            confidence=0.9,
            area_px=5000,
            volume_mm3=10000.0,
        )

        d = facts.to_dict()

        assert isinstance(d, dict)
        assert d["predicted_class"] == "glioma"
        assert d["confidence"] == 0.9
        assert d["area_px"] == 5000
        assert "_raw_status" not in d  # Private field should be excluded

    def test_to_json(self):
        """to_json() should return valid JSON string."""
        from src.case_facts import CaseFacts

        facts = CaseFacts(
            predicted_class="meningioma",
            confidence=0.85,
            dimensions_mm=(30, 25, 28),
        )

        json_str = facts.to_json()

        # Should be valid JSON
        parsed = json.loads(json_str)
        assert parsed["predicted_class"] == "meningioma"
        assert parsed["confidence"] == 0.85
        # Tuple becomes list in JSON
        assert parsed["dimensions_mm"] == [30, 25, 28]

    def test_round_trip_dict(self):
        """Converting to dict and back should preserve data."""
        from src.case_facts import CaseFacts

        original = CaseFacts(
            predicted_class="glioma",
            confidence=0.92,
            area_px=8000,
            voxel_count=12000,
            volume_mm3=25000.0,
            motion_detected=True,
        )

        d = original.to_dict()
        restored = CaseFacts.from_dict(d)

        assert restored.predicted_class == original.predicted_class
        assert restored.confidence == original.confidence
        assert restored.area_px == original.area_px
        assert restored.voxel_count == original.voxel_count
        assert restored.volume_mm3 == original.volume_mm3
        assert restored.motion_detected == original.motion_detected


class TestMakeCaseFacts:
    """Tests for make_case_facts() convenience function."""

    def test_make_case_facts_basic(self):
        """make_case_facts() should create CaseFacts with kwargs."""
        from src.case_facts import make_case_facts

        facts = make_case_facts(
            predicted_class="glioma",
            confidence=0.92,
            volume_mm3=15000,
            motion_detected=False,
        )

        assert facts.predicted_class == "glioma"
        assert facts.confidence == 0.92
        assert facts.volume_mm3 == 15000
        assert facts.motion_detected is False

    def test_make_case_facts_empty(self):
        """make_case_facts() with no args should use defaults."""
        from src.case_facts import make_case_facts

        facts = make_case_facts()

        assert facts.predicted_class == "unknown"
        assert facts.confidence == 0.0


class TestTupleConversion:
    """Tests for tuple conversion helper."""

    def test_list_to_tuple(self):
        """Lists should be converted to tuples."""
        from src.case_facts import CaseFacts

        facts = CaseFacts.from_dict({
            "centroid_2d": [100.5, 200.3],
            "centroid_3d": [50, 60, 70],
            "dimensions_mm": [35.0, 28.0, 30.0],
        })

        assert facts.centroid_2d == (100.5, 200.3)
        assert facts.centroid_3d == (50, 60, 70)
        assert facts.dimensions_mm == (35.0, 28.0, 30.0)

    def test_invalid_tuple_values(self):
        """Invalid tuple values should become None."""
        from src.case_facts import CaseFacts

        facts = CaseFacts.from_dict({
            "centroid_2d": "invalid",
            "centroid_3d": 123,  # Not a sequence
            "dimensions_mm": [],  # Empty
        })

        assert facts.centroid_2d is None
        assert facts.centroid_3d is None
        assert facts.dimensions_mm is None

    def test_partial_tuple(self):
        """Tuples with fewer elements than expected should become None."""
        from src.case_facts import CaseFacts

        facts = CaseFacts.from_dict({
            "centroid_3d": [50, 60],  # Only 2 elements, needs 3
        })

        assert facts.centroid_3d is None


class TestEdgeCases:
    """Tests for edge cases and robustness."""

    def test_string_numbers_converted(self):
        """String numbers should be converted correctly."""
        from src.case_facts import CaseFacts

        facts = CaseFacts.from_dict({
            "confidence": "0.85",  # String
            "area_px": "5000",  # String
            "volume_mm3": "10000.5",  # String
        })

        assert facts.confidence == 0.85
        assert facts.area_px == 5000
        assert facts.volume_mm3 == 10000.5

    def test_boolean_conversion(self):
        """Various truthy/falsy values should convert to bool."""
        from src.case_facts import CaseFacts

        # Truthy
        facts_true = CaseFacts.from_dict({
            "motion_detected": 1,
            "noise_detected": "yes",  # Truthy string
        })
        assert facts_true.motion_detected is True

        # Falsy
        facts_false = CaseFacts.from_dict({
            "motion_detected": 0,
            "noise_detected": "",
        })
        assert facts_false.motion_detected is False
        assert facts_false.noise_detected is False

    def test_pathlib_path_output_dir(self):
        """Path objects for output_dir should be converted to string."""
        from src.case_facts import case_facts_from_session

        session = {
            "stage2_output_dir": Path("/some/output/path"),
        }

        facts = case_facts_from_session(session)

        assert facts.output_dir == "/some/output/path"
        assert isinstance(facts.output_dir, str)

    def test_deeply_nested_none(self):
        """Deeply nested None values should not crash."""
        from src.case_facts import case_facts_from_session

        session = {
            "stage2_result": None,
        }

        # Should not crash
        facts = case_facts_from_session(session)
        assert facts is not None

    def test_malformed_stage2_result(self):
        """Malformed stage2_result should not crash."""
        from src.case_facts import case_facts_from_session

        session = {
            "stage2_result": {
                "3d_status": None,  # None instead of dict
            }
        }

        # Should not crash
        facts = case_facts_from_session(session)
        assert facts is not None
        assert facts.mode == "unknown"
