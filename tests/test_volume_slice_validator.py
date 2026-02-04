#!/usr/bin/env python3
"""
Tests for Volume Slice Validator Module
========================================

Tests z-slice extraction, similarity detection, and artifact flagging.

Run with:
    pytest tests/test_volume_slice_validator.py -v

Author: AutoScanAI Team
Date: January 2025
"""

import sys
from pathlib import Path
import pytest
import numpy as np
import json

# Add src to path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from volume_slice_validator import (
    ArtifactSeverity,
    SliceInfo,
    SliceSimilarity,
    ValidationResult,
    TumorDisplayConfig,
    VolumeSliceValidator,
    MeshGenerationGate,
    HardGate,
    validate_volume_slices,
    check_extrusion_artifact,
    get_tumor_display_config,
    apply_display_config_to_metadata,
    DEFAULT_NUM_SLICES,
    SIMILARITY_THRESHOLD_HIGH,
    DEFAULT_DIAGNOSTIC_OPACITY,
    REDUCED_OPACITY_2D_PROJECTION,
)


# =============================================================================
# FIXTURES
# =============================================================================

@pytest.fixture
def real_3d_volume():
    """Create a real 3D volume with a spherical tumor."""
    volume = np.zeros((64, 64, 32), dtype=np.float32)
    z, y, x = np.ogrid[:64, :64, :32]
    sphere = ((x - 16) ** 2 + (y - 32) ** 2 + (z - 32) ** 2) < 200
    volume[sphere] = 1.0
    return volume


@pytest.fixture
def extruded_2d_volume():
    """Create an extruded 2D volume (same slice repeated)."""
    slice_2d = np.zeros((64, 64), dtype=np.float32)
    y, x = np.ogrid[:64, :64]
    circle = ((x - 32) ** 2 + (y - 32) ** 2) < 200
    slice_2d[circle] = 1.0
    # Repeat same slice 32 times
    return np.stack([slice_2d] * 32, axis=-1)


@pytest.fixture
def partial_extrusion_volume():
    """Create a partially extruded volume with gradual change."""
    volume = np.zeros((64, 64, 32), dtype=np.float32)
    for z in range(32):
        scale = 1.0 - abs(z - 16) / 32
        y, x = np.ogrid[:64, :64]
        radius = max(50, 200 * scale)
        circle = ((x - 32) ** 2 + (y - 32) ** 2) < radius
        volume[:, :, z][circle] = 1.0
    return volume


@pytest.fixture
def empty_volume():
    """Create an empty volume."""
    return np.zeros((32, 32, 16), dtype=np.float32)


@pytest.fixture
def validator():
    """Create default validator."""
    return VolumeSliceValidator(print_output=False)


# =============================================================================
# ARTIFACT SEVERITY TESTS
# =============================================================================

class TestArtifactSeverity:
    """Test ArtifactSeverity enum."""

    def test_should_disable_mesh_high(self):
        """HIGH severity should disable mesh."""
        assert ArtifactSeverity.HIGH.should_disable_mesh is True

    def test_should_disable_mesh_critical(self):
        """CRITICAL severity should disable mesh."""
        assert ArtifactSeverity.CRITICAL.should_disable_mesh is True

    def test_should_not_disable_mesh_none(self):
        """NONE severity should not disable mesh."""
        assert ArtifactSeverity.NONE.should_disable_mesh is False

    def test_should_not_disable_mesh_low(self):
        """LOW severity should not disable mesh."""
        assert ArtifactSeverity.LOW.should_disable_mesh is False

    def test_should_not_disable_mesh_medium(self):
        """MEDIUM severity should not disable mesh."""
        assert ArtifactSeverity.MEDIUM.should_disable_mesh is False

    def test_all_severities_have_description(self):
        """All severities should have descriptions."""
        for severity in ArtifactSeverity:
            assert len(severity.description) > 0


# =============================================================================
# SLICE EXTRACTION TESTS
# =============================================================================

class TestSliceExtraction:
    """Test slice extraction functionality."""

    def test_extract_correct_number_of_slices(self, real_3d_volume, validator):
        """Should extract requested number of slices."""
        slices, indices = validator.extract_slices(real_3d_volume, num_slices=10)
        assert len(slices) == 10
        assert len(indices) == 10

    def test_extract_fewer_slices_than_depth(self, real_3d_volume, validator):
        """Should extract slices when requested less than depth."""
        slices, indices = validator.extract_slices(real_3d_volume, num_slices=5)
        assert len(slices) == 5

    def test_extract_more_slices_than_depth(self, validator):
        """Should extract all slices when requested more than depth."""
        volume = np.random.rand(32, 32, 8).astype(np.float32)
        slices, indices = validator.extract_slices(volume, num_slices=20)
        assert len(slices) == 8  # Limited by z-depth

    def test_slices_are_2d(self, real_3d_volume, validator):
        """Extracted slices should be 2D."""
        slices, _ = validator.extract_slices(real_3d_volume)
        for s in slices:
            assert s.ndim == 2

    def test_indices_evenly_spaced(self, real_3d_volume, validator):
        """Indices should be evenly spaced."""
        slices, indices = validator.extract_slices(real_3d_volume, num_slices=5)
        diffs = np.diff(indices)
        # Allow some variation due to integer rounding
        assert np.std(diffs) <= 2

    def test_indices_cover_range(self, real_3d_volume, validator):
        """Indices should cover start to end of volume."""
        slices, indices = validator.extract_slices(real_3d_volume, num_slices=10)
        z_depth = min(real_3d_volume.shape)  # z-axis is smallest
        assert indices[0] == 0
        assert indices[-1] == z_depth - 1

    def test_rejects_non_3d_volume(self, validator):
        """Should raise error for non-3D input."""
        volume_2d = np.random.rand(64, 64).astype(np.float32)
        with pytest.raises(ValueError, match="must be 3D"):
            validator.extract_slices(volume_2d)


# =============================================================================
# SLICE INFO TESTS
# =============================================================================

class TestSliceInfo:
    """Test SliceInfo computation."""

    def test_compute_slice_info(self, validator):
        """Should compute correct slice statistics."""
        slice_2d = np.zeros((32, 32), dtype=np.float32)
        slice_2d[10:20, 10:20] = 0.8

        info = validator.compute_slice_info(slice_2d, index=0, z_position=5)

        assert info.index == 0
        assert info.z_position == 5
        assert info.min_value == 0.0
        assert info.max_value == pytest.approx(0.8, rel=1e-5)
        assert info.nonzero_count == 100  # 10x10 region
        assert info.nonzero_fraction == pytest.approx(100 / 1024, rel=1e-3)

    def test_slice_info_to_dict(self, validator):
        """SliceInfo should serialize to dict."""
        slice_2d = np.random.rand(32, 32).astype(np.float32)
        info = validator.compute_slice_info(slice_2d, index=1, z_position=10)

        d = info.to_dict()
        assert isinstance(d, dict)
        assert d['index'] == 1
        assert d['z_position'] == 10
        assert 'mean_value' in d


# =============================================================================
# SIMILARITY TESTS
# =============================================================================

class TestSimilarity:
    """Test slice similarity computation."""

    def test_identical_slices_correlation_one(self, validator):
        """Identical slices should have correlation of 1.0."""
        slice_a = np.random.rand(32, 32).astype(np.float32)
        slice_b = slice_a.copy()

        sim = validator.compute_similarity(slice_a, slice_b, 0, 1)

        assert sim.correlation == pytest.approx(1.0)
        assert sim.is_identical is True
        assert sim.is_near_identical is True

    def test_different_slices_lower_correlation(self, validator):
        """Different slices should have lower correlation."""
        np.random.seed(42)
        slice_a = np.random.rand(32, 32).astype(np.float32)
        np.random.seed(123)
        slice_b = np.random.rand(32, 32).astype(np.float32)

        sim = validator.compute_similarity(slice_a, slice_b, 0, 1)

        assert sim.correlation < 0.5
        assert sim.is_identical is False

    def test_similar_slices_detected(self, validator):
        """Very similar slices should be detected as near-identical."""
        slice_a = np.random.rand(32, 32).astype(np.float32)
        # Add small noise
        slice_b = slice_a + np.random.rand(32, 32) * 0.01

        sim = validator.compute_similarity(slice_a, slice_b, 0, 1)

        assert sim.correlation > 0.95
        assert sim.is_near_identical is True

    def test_similarity_to_dict(self, validator):
        """SliceSimilarity should serialize to dict."""
        slice_a = np.random.rand(32, 32).astype(np.float32)
        slice_b = np.random.rand(32, 32).astype(np.float32)

        sim = validator.compute_similarity(slice_a, slice_b, 0, 1)
        d = sim.to_dict()

        assert isinstance(d, dict)
        assert 'correlation' in d
        assert 'is_near_identical' in d


# =============================================================================
# VALIDATION TESTS - REAL 3D VOLUME
# =============================================================================

class TestValidationReal3D:
    """Test validation with real 3D volumes."""

    def test_real_3d_not_flagged(self, real_3d_volume, validator):
        """Real 3D volume should not be flagged as artifact."""
        result = validator.validate(real_3d_volume)

        assert result.artifact_severity in [
            ArtifactSeverity.NONE,
            ArtifactSeverity.LOW,
            ArtifactSeverity.MEDIUM
        ]
        assert result.should_disable_mesh is False

    def test_real_3d_low_identical_pairs(self, real_3d_volume, validator):
        """Real 3D volume should have few identical pairs."""
        result = validator.validate(real_3d_volume)

        # Real 3D should have no identical pairs
        assert result.num_identical_pairs == 0

    def test_real_3d_mean_similarity_reasonable(self, real_3d_volume, validator):
        """Real 3D volume should have reasonable mean similarity."""
        result = validator.validate(real_3d_volume)

        # Sphere slices change gradually, so some similarity expected
        # but not extremely high
        assert result.mean_similarity < 0.95


# =============================================================================
# VALIDATION TESTS - EXTRUDED VOLUME
# =============================================================================

class TestValidationExtruded:
    """Test validation with extruded 2D volumes."""

    def test_extruded_flagged_critical(self, extruded_2d_volume, validator):
        """Extruded volume should be flagged as critical."""
        result = validator.validate(extruded_2d_volume)

        assert result.artifact_severity == ArtifactSeverity.CRITICAL
        assert result.should_disable_mesh is True

    def test_extruded_all_identical(self, extruded_2d_volume, validator):
        """Extruded volume should have all identical pairs."""
        result = validator.validate(extruded_2d_volume)

        assert result.num_identical_pairs == len(result.similarities)

    def test_extruded_correlation_one(self, extruded_2d_volume, validator):
        """Extruded volume should have correlation of 1.0."""
        result = validator.validate(extruded_2d_volume)

        assert result.mean_similarity == pytest.approx(1.0)
        assert result.max_similarity == pytest.approx(1.0)


# =============================================================================
# VALIDATION TESTS - PARTIAL EXTRUSION
# =============================================================================

class TestValidationPartial:
    """Test validation with partially extruded volumes."""

    def test_partial_has_some_similarity(self, partial_extrusion_volume, validator):
        """Partial extrusion should have moderate similarity."""
        result = validator.validate(partial_extrusion_volume)

        # Should have some near-identical pairs but not all
        assert result.num_near_identical_pairs > 0
        assert result.num_near_identical_pairs < len(result.similarities)

    def test_partial_not_critical(self, partial_extrusion_volume, validator):
        """Partial extrusion should not be critical."""
        result = validator.validate(partial_extrusion_volume)

        assert result.artifact_severity != ArtifactSeverity.CRITICAL


# =============================================================================
# VALIDATION RESULT TESTS
# =============================================================================

class TestValidationResult:
    """Test ValidationResult structure."""

    def test_result_has_all_fields(self, real_3d_volume, validator):
        """Result should have all required fields."""
        result = validator.validate(real_3d_volume)

        assert result.volume_shape == real_3d_volume.shape
        assert result.num_slices_extracted > 0
        assert len(result.slice_indices) > 0
        assert len(result.slice_infos) > 0
        assert result.artifact_severity is not None

    def test_result_to_dict(self, real_3d_volume, validator):
        """Result should serialize to dict."""
        result = validator.validate(real_3d_volume)
        d = result.to_dict()

        assert isinstance(d, dict)
        assert 'volume_shape' in d
        assert 'artifact_severity' in d
        assert 'should_disable_mesh' in d

    def test_result_json_serializable(self, real_3d_volume, validator):
        """Result dict should be JSON serializable."""
        result = validator.validate(real_3d_volume)
        d = result.to_dict()

        # Should not raise
        json_str = json.dumps(d)
        assert len(json_str) > 0


# =============================================================================
# OUTPUT FILE TESTS
# =============================================================================

class TestOutputFiles:
    """Test output file generation."""

    def test_saves_visualization(self, real_3d_volume, validator, tmp_path):
        """Should save visualization image."""
        result = validator.validate(
            real_3d_volume,
            output_dir=tmp_path,
            prefix="test"
        )

        assert result.visualization_path is not None
        assert result.visualization_path.exists()
        assert result.visualization_path.suffix == ".png"

    def test_saves_metadata_json(self, real_3d_volume, validator, tmp_path):
        """Should save metadata JSON."""
        result = validator.validate(
            real_3d_volume,
            output_dir=tmp_path,
            prefix="test"
        )

        assert result.metadata_path is not None
        assert result.metadata_path.exists()

        with open(result.metadata_path) as f:
            data = json.load(f)
        assert 'artifact_severity' in data

    def test_visualization_disabled(self, real_3d_volume, validator, tmp_path):
        """Should skip visualization when disabled."""
        result = validator.validate(
            real_3d_volume,
            output_dir=tmp_path,
            save_visualization=False
        )

        # Metadata should still be saved
        assert result.metadata_path is not None
        # Visualization should be None
        assert result.visualization_path is None


# =============================================================================
# CONVENIENCE FUNCTION TESTS
# =============================================================================

class TestConvenienceFunctions:
    """Test convenience functions."""

    def test_validate_volume_slices(self, real_3d_volume):
        """validate_volume_slices should work."""
        result = validate_volume_slices(real_3d_volume, print_output=False)

        assert isinstance(result, ValidationResult)
        assert result.should_disable_mesh is False

    def test_check_extrusion_artifact_real(self, real_3d_volume):
        """check_extrusion_artifact should return False for real 3D."""
        should_disable, severity = check_extrusion_artifact(real_3d_volume)

        assert should_disable is False

    def test_check_extrusion_artifact_extruded(self, extruded_2d_volume):
        """check_extrusion_artifact should return True for extruded."""
        should_disable, severity = check_extrusion_artifact(extruded_2d_volume)

        assert should_disable is True
        assert severity == ArtifactSeverity.CRITICAL


# =============================================================================
# MESH GENERATION GATE TESTS
# =============================================================================

class TestMeshGenerationGate:
    """Test MeshGenerationGate class."""

    def test_gate_allows_real_3d(self, real_3d_volume):
        """Gate should allow mesh for real 3D."""
        gate = MeshGenerationGate(print_warnings=False)
        should_generate, result = gate.should_generate_mesh(real_3d_volume)

        assert should_generate is True

    def test_gate_blocks_extruded(self, extruded_2d_volume):
        """Gate should block mesh for extruded."""
        gate = MeshGenerationGate(print_warnings=False)
        should_generate, result = gate.should_generate_mesh(extruded_2d_volume)

        assert should_generate is False

    def test_gate_force_override(self, extruded_2d_volume):
        """Gate should allow when force=True."""
        gate = MeshGenerationGate(print_warnings=False)
        should_generate, result = gate.should_generate_mesh(
            extruded_2d_volume, force=True
        )

        assert should_generate is True

    def test_gate_allow_override_setting(self, extruded_2d_volume):
        """Gate should allow when allow_override=True."""
        gate = MeshGenerationGate(allow_override=True, print_warnings=False)
        should_generate, result = gate.should_generate_mesh(extruded_2d_volume)

        assert should_generate is True

    def test_validate_and_gate_runs_function(self, real_3d_volume):
        """validate_and_gate should run function for valid volume."""
        gate = MeshGenerationGate(print_warnings=False)

        def mock_mesh_fn(volume):
            return "mesh_generated"

        result = gate.validate_and_gate(real_3d_volume, mock_mesh_fn)
        assert result == "mesh_generated"

    def test_validate_and_gate_returns_none(self, extruded_2d_volume):
        """validate_and_gate should return None for invalid volume."""
        gate = MeshGenerationGate(print_warnings=False)

        def mock_mesh_fn(volume):
            return "mesh_generated"

        result = gate.validate_and_gate(extruded_2d_volume, mock_mesh_fn)
        assert result is None

    def test_gate_stores_last_validation(self, real_3d_volume):
        """Gate should store last validation result."""
        gate = MeshGenerationGate(print_warnings=False)
        gate.should_generate_mesh(real_3d_volume)

        assert gate.last_validation is not None
        assert isinstance(gate.last_validation, ValidationResult)


# =============================================================================
# EDGE CASES
# =============================================================================

class TestEdgeCases:
    """Test edge cases."""

    def test_empty_volume(self, empty_volume, validator):
        """Should handle empty volume."""
        result = validator.validate(empty_volume)

        # Empty volume has identical slices (all zeros)
        assert result.artifact_severity in [
            ArtifactSeverity.HIGH,
            ArtifactSeverity.CRITICAL
        ]

    def test_single_slice_volume(self, validator):
        """Should handle volume with single slice."""
        volume = np.random.rand(32, 32, 1).astype(np.float32)
        result = validator.validate(volume)

        # Single slice = no pairs to compare
        assert result.num_slices_extracted == 1
        assert len(result.similarities) == 0

    def test_volume_with_constant_values(self, validator):
        """Should handle volume with constant values."""
        volume = np.ones((32, 32, 16), dtype=np.float32) * 0.5
        result = validator.validate(volume)

        # All slices identical
        assert result.num_identical_pairs == len(result.similarities)

    def test_very_small_volume(self, validator):
        """Should handle very small volume."""
        volume = np.random.rand(4, 4, 4).astype(np.float32)
        result = validator.validate(volume)

        assert result.num_slices_extracted <= 4

    def test_asymmetric_volume(self, validator):
        """Should handle asymmetric volume."""
        volume = np.random.rand(128, 64, 16).astype(np.float32)
        result = validator.validate(volume)

        # Z-axis should be detected as smallest
        assert result.volume_shape == (128, 64, 16)


# =============================================================================
# THRESHOLD CONFIGURATION
# =============================================================================

class TestThresholdConfiguration:
    """Test threshold configuration."""

    def test_lower_threshold_more_strict(self, partial_extrusion_volume):
        """Lower threshold should detect more artifacts."""
        validator_low = VolumeSliceValidator(
            similarity_threshold=0.7, print_output=False
        )
        validator_high = VolumeSliceValidator(
            similarity_threshold=0.99, print_output=False
        )

        result_low = validator_low.validate(partial_extrusion_volume)
        result_high = validator_high.validate(partial_extrusion_volume)

        # Lower threshold = more near-identical pairs detected
        assert result_low.num_near_identical_pairs >= result_high.num_near_identical_pairs

    def test_custom_num_slices(self, real_3d_volume):
        """Should respect custom num_slices."""
        validator = VolumeSliceValidator(num_slices=5, print_output=False)
        result = validator.validate(real_3d_volume)

        assert result.num_slices_extracted == 5


# =============================================================================
# TUMOR DISPLAY CONFIG TESTS
# =============================================================================

class TestTumorDisplayConfig:
    """Test TumorDisplayConfig class."""

    def test_default_config_is_diagnostic(self):
        """Default config should be diagnostic."""
        config = TumorDisplayConfig()
        assert config.is_diagnostic is True
        assert config.is_2d_projection is False
        assert config.show_z_extent is True
        assert config.show_volume_mm3 is True
        assert config.show_mesh is True

    def test_2d_projection_config(self):
        """2D projection config should have correct settings."""
        config = TumorDisplayConfig.for_2d_projection()

        assert config.is_2d_projection is True
        assert config.is_diagnostic is False
        assert config.label == "2D Projected Overlay"
        assert config.sublabel == "(non-diagnostic)"
        assert config.show_z_extent is False
        assert config.show_volume_mm3 is False
        assert config.show_mesh is False
        assert config.reliability_warning is not None
        assert config.warning_level == "critical"

    def test_diagnostic_3d_config(self):
        """Diagnostic 3D config should have correct settings."""
        config = TumorDisplayConfig.for_diagnostic_3d()

        assert config.is_2d_projection is False
        assert config.is_diagnostic is True
        assert config.show_z_extent is True
        assert config.show_volume_mm3 is True
        assert config.show_mesh is True
        assert config.reliability_warning is None

    def test_opacity_reduced_for_2d_projection(self):
        """2D projection should have reduced opacity."""
        config_2d = TumorDisplayConfig.for_2d_projection()
        config_3d = TumorDisplayConfig.for_diagnostic_3d()

        assert config_2d.opacity == REDUCED_OPACITY_2D_PROJECTION
        assert config_3d.opacity == DEFAULT_DIAGNOSTIC_OPACITY
        assert config_2d.opacity < config_3d.opacity

    def test_get_display_label_with_sublabel(self):
        """get_display_label should include sublabel."""
        config = TumorDisplayConfig.for_2d_projection()
        label = config.get_display_label()

        assert "2D Projected Overlay" in label
        assert "(non-diagnostic)" in label

    def test_get_display_label_without_sublabel(self):
        """get_display_label should work without sublabel."""
        config = TumorDisplayConfig.for_diagnostic_3d()
        label = config.get_display_label()

        assert label == "3D Tumor Volume"

    def test_format_volume_info_diagnostic(self):
        """format_volume_info should show values for diagnostic."""
        config = TumorDisplayConfig.for_diagnostic_3d()
        info = config.format_volume_info(volume_mm3=1234.5, z_extent_mm=50.0)

        assert "1234.5" in info["volume_mm3"]
        assert info["volume_mm3_value"] == 1234.5
        assert "50.0" in info["z_extent_mm"]
        assert info["z_extent_mm_value"] == 50.0

    def test_format_volume_info_non_diagnostic(self):
        """format_volume_info should hide values for non-diagnostic."""
        config = TumorDisplayConfig.for_2d_projection()
        info = config.format_volume_info(volume_mm3=1234.5, z_extent_mm=50.0)

        assert "[hidden" in info["volume_mm3"]
        assert info["volume_mm3_value"] is None
        assert "[hidden" in info["z_extent_mm"]
        assert info["z_extent_mm_value"] is None

    def test_to_dict(self):
        """to_dict should serialize correctly."""
        config = TumorDisplayConfig.for_2d_projection()
        d = config.to_dict()

        assert isinstance(d, dict)
        assert d["is_2d_projection"] is True
        assert d["is_diagnostic"] is False
        assert d["opacity"] == REDUCED_OPACITY_2D_PROJECTION

    def test_to_dict_json_serializable(self):
        """to_dict should be JSON serializable."""
        config = TumorDisplayConfig.for_2d_projection()
        d = config.to_dict()

        # Should not raise
        json_str = json.dumps(d)
        assert len(json_str) > 0


# =============================================================================
# HARD GATE TESTS
# =============================================================================

class TestHardGate:
    """Test HardGate class."""

    def test_hard_gate_real_3d_is_diagnostic(self, real_3d_volume):
        """HardGate should return diagnostic config for real 3D."""
        gate = HardGate(print_warnings=False)
        config = gate.check(real_3d_volume)

        assert config.is_diagnostic is True
        assert config.is_2d_projection is False

    def test_hard_gate_extruded_is_2d_projection(self, extruded_2d_volume):
        """HardGate should return 2D projection config for extruded."""
        gate = HardGate(print_warnings=False)
        config = gate.check(extruded_2d_volume)

        assert config.is_2d_projection is True
        assert config.is_diagnostic is False

    def test_hard_gate_extruded_label(self, extruded_2d_volume):
        """Extruded volume should have non-diagnostic label."""
        gate = HardGate(print_warnings=False)
        config = gate.check(extruded_2d_volume)

        label = config.get_display_label()
        assert "2D Projected Overlay" in label
        assert "(non-diagnostic)" in label

    def test_hard_gate_extruded_hides_metrics(self, extruded_2d_volume):
        """Extruded volume should hide z-extent and volume_mm3."""
        gate = HardGate(print_warnings=False)
        config = gate.check(extruded_2d_volume)

        assert config.show_z_extent is False
        assert config.show_volume_mm3 is False

    def test_hard_gate_extruded_reduces_opacity(self, extruded_2d_volume):
        """Extruded volume should have reduced opacity."""
        gate = HardGate(print_warnings=False)
        config = gate.check(extruded_2d_volume)

        assert config.opacity == REDUCED_OPACITY_2D_PROJECTION
        assert config.opacity == 0.25

    def test_hard_gate_extruded_has_warning(self, extruded_2d_volume):
        """Extruded volume should have reliability warning."""
        gate = HardGate(print_warnings=False)
        config = gate.check(extruded_2d_volume)

        assert config.reliability_warning is not None
        assert len(config.reliability_warning) > 0
        assert "2D" in config.reliability_warning or "clinical" in config.reliability_warning

    def test_hard_gate_stores_last_result(self, real_3d_volume):
        """HardGate should store last validation result."""
        gate = HardGate(print_warnings=False)
        gate.check(real_3d_volume)

        assert gate.last_result is not None
        assert isinstance(gate.last_result, ValidationResult)

    def test_is_2d_projection_convenience(self, extruded_2d_volume, real_3d_volume):
        """is_2d_projection should return correct boolean."""
        gate = HardGate(print_warnings=False)

        assert gate.is_2d_projection(extruded_2d_volume) is True
        assert gate.is_2d_projection(real_3d_volume) is False

    def test_get_opacity_convenience(self, extruded_2d_volume, real_3d_volume):
        """get_opacity should return correct values."""
        gate = HardGate(print_warnings=False)

        assert gate.get_opacity(extruded_2d_volume) == REDUCED_OPACITY_2D_PROJECTION
        assert gate.get_opacity(real_3d_volume) == DEFAULT_DIAGNOSTIC_OPACITY

    def test_format_for_display(self, extruded_2d_volume):
        """format_for_display should return complete info."""
        gate = HardGate(print_warnings=False)
        info = gate.format_for_display(
            extruded_2d_volume,
            volume_mm3=5000.0,
            z_extent_mm=30.0,
        )

        assert "2D Projected Overlay" in info["label"]
        assert info["is_diagnostic"] is False
        assert info["opacity"] == REDUCED_OPACITY_2D_PROJECTION
        assert info["show_mesh"] is False
        assert "[hidden" in info["volume_mm3"]
        assert info["reliability_warning"] is not None


# =============================================================================
# GET_TUMOR_DISPLAY_CONFIG TESTS
# =============================================================================

class TestGetTumorDisplayConfig:
    """Test get_tumor_display_config convenience function."""

    def test_returns_config_for_real_3d(self, real_3d_volume):
        """Should return diagnostic config for real 3D."""
        config = get_tumor_display_config(real_3d_volume, print_output=False)

        assert isinstance(config, TumorDisplayConfig)
        assert config.is_diagnostic is True

    def test_returns_config_for_extruded(self, extruded_2d_volume):
        """Should return 2D projection config for extruded."""
        config = get_tumor_display_config(extruded_2d_volume, print_output=False)

        assert isinstance(config, TumorDisplayConfig)
        assert config.is_2d_projection is True


# =============================================================================
# APPLY_DISPLAY_CONFIG_TO_METADATA TESTS
# =============================================================================

class TestApplyDisplayConfigToMetadata:
    """Test apply_display_config_to_metadata function."""

    def test_adds_display_config_to_metadata(self):
        """Should add display config to metadata."""
        config = TumorDisplayConfig.for_2d_projection()
        metadata = {"volume_mm3": 5000.0, "z_extent_mm": 30.0}

        result = apply_display_config_to_metadata(metadata, config)

        assert "display_config" in result
        assert "display_label" in result
        assert "is_diagnostic" in result

    def test_hides_volume_mm3_for_2d_projection(self):
        """Should hide volume_mm3 for 2D projection."""
        config = TumorDisplayConfig.for_2d_projection()
        metadata = {"volume_mm3": 5000.0}

        result = apply_display_config_to_metadata(metadata, config)

        assert result["volume_mm3"] is None
        assert result["volume_mm3_hidden"] == 5000.0
        assert "[hidden" in result["volume_mm3_display"]

    def test_preserves_volume_mm3_for_diagnostic(self):
        """Should preserve volume_mm3 for diagnostic."""
        config = TumorDisplayConfig.for_diagnostic_3d()
        metadata = {"volume_mm3": 5000.0}

        result = apply_display_config_to_metadata(metadata, config)

        # Should not be modified when diagnostic
        assert "volume_mm3_hidden" not in result

    def test_adds_reliability_warning(self):
        """Should add reliability warning for 2D projection."""
        config = TumorDisplayConfig.for_2d_projection()
        metadata = {}

        result = apply_display_config_to_metadata(metadata, config)

        assert "reliability_warning" in result
        assert result["warning_level"] == "critical"

    def test_sets_recommended_opacity(self):
        """Should set recommended opacity."""
        config = TumorDisplayConfig.for_2d_projection()
        metadata = {}

        result = apply_display_config_to_metadata(metadata, config)

        assert result["recommended_opacity"] == REDUCED_OPACITY_2D_PROJECTION


# =============================================================================
# VALIDATION RESULT DISPLAY CONFIG INTEGRATION
# =============================================================================

class TestValidationResultDisplayConfig:
    """Test ValidationResult display_config integration."""

    def test_result_has_display_config_for_extruded(self, extruded_2d_volume, validator):
        """Validation result should have display config for extruded."""
        result = validator.validate(extruded_2d_volume)

        assert result.display_config is not None
        assert result.display_config.is_2d_projection is True

    def test_result_has_display_config_for_real_3d(self, real_3d_volume, validator):
        """Validation result should have display config for real 3D."""
        result = validator.validate(real_3d_volume)

        assert result.display_config is not None
        assert result.display_config.is_diagnostic is True

    def test_result_to_dict_includes_display_config(self, extruded_2d_volume, validator):
        """to_dict should include display config."""
        result = validator.validate(extruded_2d_volume)
        d = result.to_dict()

        assert "display_config" in d
        assert d["display_config"]["is_2d_projection"] is True


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
