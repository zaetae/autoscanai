#!/usr/bin/env python3
"""
Unit tests for pipeline_modes.py

Tests cover:
1. InputMode enum behavior
2. ReliabilityFlags dataclass
3. decide_input_mode() function for various input types
4. Edge cases and metadata handling
"""

import pytest
from pathlib import Path
import tempfile
import os
import sys

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from pipeline_modes import (
    InputMode,
    ReliabilityFlags,
    decide_input_mode,
    get_supported_extensions,
    is_supported_format,
    create_flags_from_status,
    TWO_D_EXTENSIONS,
    THREE_D_EXTENSIONS,
)


# =============================================================================
# InputMode Enum Tests
# =============================================================================

class TestInputMode:
    """Tests for InputMode enum."""

    def test_enum_values(self):
        """Test that enum has expected values."""
        assert InputMode.TWO_D is not None
        assert InputMode.THREE_D is not None
        assert InputMode.TWO_D != InputMode.THREE_D

    def test_str_representation(self):
        """Test string representation."""
        assert str(InputMode.TWO_D) == "2D"
        assert str(InputMode.THREE_D) == "3D"

    def test_is_volumetric_property(self):
        """Test is_volumetric property."""
        assert InputMode.TWO_D.is_volumetric is False
        assert InputMode.THREE_D.is_volumetric is True

    def test_requires_extrusion_property(self):
        """Test requires_extrusion property."""
        assert InputMode.TWO_D.requires_extrusion is True
        assert InputMode.THREE_D.requires_extrusion is False


# =============================================================================
# ReliabilityFlags Tests
# =============================================================================

class TestReliabilityFlags:
    """Tests for ReliabilityFlags dataclass."""

    def test_default_values(self):
        """Test default initialization."""
        flags = ReliabilityFlags()

        assert flags.spacing_known is False
        assert flags.spacing_values is None
        assert flags.cam_quality_score is None
        assert flags.num_components == 0
        assert flags.tumor_brain_ratio is None
        assert flags.is_2d_projection is False
        assert flags.extrusion_severity == "none"
        assert flags.input_mode is None
        assert flags.warnings == []
        assert flags.errors == []

    def test_add_warning(self):
        """Test adding warnings."""
        flags = ReliabilityFlags()
        flags.add_warning("Test warning")

        assert len(flags.warnings) == 1
        assert "Test warning" in flags.warnings
        assert flags.has_warnings is True

        # Duplicate should not be added
        flags.add_warning("Test warning")
        assert len(flags.warnings) == 1

    def test_add_error(self):
        """Test adding errors."""
        flags = ReliabilityFlags()
        flags.add_error("Test error")

        assert len(flags.errors) == 1
        assert "Test error" in flags.errors
        assert flags.has_errors is True

    def test_compute_overall_score_all_good(self):
        """Test score computation with all good factors."""
        flags = ReliabilityFlags(
            spacing_known=True,
            cam_max_activation=0.5,
            num_components=1,
            tumor_brain_ratio=0.05,
            is_2d_projection=False,
            extrusion_severity="none",
        )

        score = flags.compute_overall_score()
        assert score == 1.0

    def test_compute_overall_score_all_bad(self):
        """Test score computation with all bad factors."""
        flags = ReliabilityFlags(
            spacing_known=False,
            cam_max_activation=0.1,
            num_components=15,
            tumor_brain_ratio=0.60,
            is_2d_projection=True,
            extrusion_severity="severe",
        )

        score = flags.compute_overall_score()
        assert score == 0.0

    def test_compute_overall_score_mixed(self):
        """Test score computation with mixed factors."""
        flags = ReliabilityFlags(
            spacing_known=True,  # good
            cam_max_activation=0.5,  # good
            num_components=7,  # warning
            tumor_brain_ratio=0.20,  # warning
            is_2d_projection=False,
            extrusion_severity="mild",  # warning
        )

        score = flags.compute_overall_score()
        # Should be between 0 and 1
        assert 0.0 < score < 1.0

    def test_badge_color_green(self):
        """Test green badge for high reliability."""
        flags = ReliabilityFlags(
            spacing_known=True,
            cam_max_activation=0.5,
            num_components=1,
            tumor_brain_ratio=0.05,
            is_2d_projection=False,
        )

        assert flags.get_badge_color() == "green"
        assert flags.get_badge_label() == "High Confidence"

    def test_badge_color_yellow(self):
        """Test yellow badge for medium reliability."""
        flags = ReliabilityFlags(
            spacing_known=False,  # fail - contributes 0
            cam_max_activation=0.5,  # pass
            num_components=6,  # warning - contributes 0.5
            tumor_brain_ratio=0.18,  # warning - contributes 0.5
            is_2d_projection=False,
            extrusion_severity="mild",  # warning - contributes 0.5
        )

        # Score should be ~0.55 which is between 0.5 and 0.75 = yellow
        assert flags.get_badge_color() == "yellow"
        assert flags.get_badge_label() == "Review Recommended"

    def test_badge_color_red_2d_projection(self):
        """Test red badge for 2D projection."""
        flags = ReliabilityFlags(
            spacing_known=True,
            cam_max_activation=0.5,
            num_components=1,
            tumor_brain_ratio=0.05,
            is_2d_projection=True,  # This alone triggers red
        )

        assert flags.get_badge_color() == "red"
        assert flags.get_badge_label() == "Low Confidence"

    def test_badge_color_red_no_components(self):
        """Test red badge when no tumor detected."""
        flags = ReliabilityFlags(
            num_components=0,
        )

        assert flags.get_badge_color() == "red"

    def test_badge_color_red_high_ratio(self):
        """Test red badge for high tumor ratio."""
        flags = ReliabilityFlags(
            num_components=1,
            tumor_brain_ratio=0.35,  # > 0.30
        )

        assert flags.get_badge_color() == "red"

    def test_badge_color_red_errors(self):
        """Test red badge when errors present."""
        flags = ReliabilityFlags(
            spacing_known=True,
            cam_max_activation=0.5,
            num_components=1,
        )
        flags.add_error("Critical error")

        assert flags.get_badge_color() == "red"

    def test_to_dict(self):
        """Test dictionary conversion."""
        flags = ReliabilityFlags(
            spacing_known=True,
            spacing_values=(1.0, 1.0, 2.0),
            num_components=2,
            input_mode=InputMode.THREE_D,
        )

        d = flags.to_dict()

        assert d["spacing_known"] is True
        assert d["spacing_values"] == (1.0, 1.0, 2.0)
        assert d["num_components"] == 2
        assert d["input_mode"] == "3D"
        assert "overall_score" in d
        assert "badge_color" in d
        assert "badge_label" in d


# =============================================================================
# decide_input_mode() Tests - 2D Inputs
# =============================================================================

class TestDecideInputMode2D:
    """Tests for decide_input_mode with 2D inputs."""

    @pytest.mark.parametrize("extension", [".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"])
    def test_2d_image_extensions(self, extension):
        """Test that common 2D image extensions are detected as TWO_D."""
        with tempfile.NamedTemporaryFile(suffix=extension, delete=False) as f:
            temp_path = f.name

        try:
            mode, flags = decide_input_mode(temp_path)

            assert mode == InputMode.TWO_D
            assert flags.input_mode == InputMode.TWO_D
            assert flags.is_2d_projection is True
            assert flags.extrusion_severity == "severe"
            assert flags.spacing_known is False
        finally:
            os.unlink(temp_path)

    def test_2d_with_pixel_spacing_metadata(self):
        """Test 2D input with pixel spacing in metadata."""
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            temp_path = f.name

        try:
            metadata = {"pixel_spacing": (0.5, 0.5)}
            mode, flags = decide_input_mode(temp_path, metadata)

            assert mode == InputMode.TWO_D
            assert flags.spacing_known is True
            assert flags.spacing_values == (0.5, 0.5, 1.0)
        finally:
            os.unlink(temp_path)

    def test_2d_uppercase_extension(self):
        """Test that uppercase extensions work."""
        with tempfile.NamedTemporaryFile(suffix=".PNG", delete=False) as f:
            temp_path = f.name

        try:
            mode, flags = decide_input_mode(temp_path)
            assert mode == InputMode.TWO_D
        finally:
            os.unlink(temp_path)


# =============================================================================
# decide_input_mode() Tests - 3D Inputs
# =============================================================================

class TestDecideInputMode3D:
    """Tests for decide_input_mode with 3D inputs."""

    def test_nifti_extension(self):
        """Test NIfTI file detection."""
        # Test .nii
        mode, flags = decide_input_mode("brain_volume.nii")
        assert mode == InputMode.THREE_D
        assert flags.is_2d_projection is False
        assert flags.extrusion_severity == "none"

    def test_nifti_gz_extension(self):
        """Test compressed NIfTI file detection."""
        mode, flags = decide_input_mode("brain_volume.nii.gz")
        assert mode == InputMode.THREE_D
        assert flags.is_2d_projection is False

    def test_dicom_extension(self):
        """Test single DICOM file detection."""
        mode, flags = decide_input_mode("slice.dcm")
        assert mode == InputMode.THREE_D

    def test_numpy_extension(self):
        """Test NumPy array detection."""
        mode, flags = decide_input_mode("volume.npy")
        assert mode == InputMode.THREE_D

    def test_3d_with_spacing_metadata(self):
        """Test 3D input with spacing in metadata."""
        metadata = {"spacing": (1.0, 1.0, 2.5)}
        mode, flags = decide_input_mode("volume.nii.gz", metadata)

        assert mode == InputMode.THREE_D
        assert flags.spacing_known is True
        assert flags.spacing_values == (1.0, 1.0, 2.5)

    def test_3d_with_voxel_size_metadata(self):
        """Test 3D input with voxel_size in metadata."""
        metadata = {"voxel_size": [0.5, 0.5, 1.0]}
        mode, flags = decide_input_mode("volume.nii", metadata)

        assert mode == InputMode.THREE_D
        assert flags.spacing_known is True
        assert flags.spacing_values == (0.5, 0.5, 1.0)


# =============================================================================
# decide_input_mode() Tests - DICOM Series
# =============================================================================

class TestDecideInputModeDicomSeries:
    """Tests for decide_input_mode with DICOM series directories."""

    def test_dicom_series_directory(self):
        """Test directory with multiple DICOM files."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create multiple .dcm files
            for i in range(5):
                Path(tmpdir, f"slice_{i:03d}.dcm").touch()

            mode, flags = decide_input_mode(tmpdir)

            assert mode == InputMode.THREE_D
            assert flags.is_2d_projection is False

    def test_single_dicom_in_directory(self):
        """Test directory with single DICOM file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            Path(tmpdir, "single.dcm").touch()

            mode, flags = decide_input_mode(tmpdir)

            # Single DICOM without multi-frame metadata = 2D
            assert mode == InputMode.TWO_D

    def test_single_dicom_multiframe(self):
        """Test single DICOM with multi-frame metadata."""
        with tempfile.TemporaryDirectory() as tmpdir:
            Path(tmpdir, "multiframe.dcm").touch()

            metadata = {"num_frames": 50}
            mode, flags = decide_input_mode(tmpdir, metadata)

            assert mode == InputMode.THREE_D

    def test_empty_directory(self):
        """Test empty directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            mode, flags = decide_input_mode(tmpdir)

            assert flags.has_errors is True


# =============================================================================
# decide_input_mode() Tests - Force Mode
# =============================================================================

class TestDecideInputModeForced:
    """Tests for forced mode override."""

    def test_force_2d_mode(self):
        """Test forcing 2D mode."""
        metadata = {"force_mode": "2d"}
        mode, flags = decide_input_mode("volume.nii.gz", metadata)

        assert mode == InputMode.TWO_D
        assert flags.is_2d_projection is True
        assert flags.has_warnings is True

    def test_force_3d_mode(self):
        """Test forcing 3D mode."""
        metadata = {"force_mode": "3d"}
        mode, flags = decide_input_mode("image.png", metadata)

        assert mode == InputMode.THREE_D
        assert flags.is_2d_projection is False
        assert flags.has_warnings is True

    def test_force_mode_case_insensitive(self):
        """Test that force_mode is case insensitive."""
        metadata = {"force_mode": "3D"}
        mode, flags = decide_input_mode("image.jpg", metadata)

        assert mode == InputMode.THREE_D


# =============================================================================
# decide_input_mode() Tests - Unknown Extensions
# =============================================================================

class TestDecideInputModeUnknown:
    """Tests for unknown file extensions."""

    def test_unknown_extension_default_2d(self):
        """Test that unknown extensions default to 2D."""
        mode, flags = decide_input_mode("file.xyz")

        assert mode == InputMode.TWO_D
        assert flags.has_warnings is True

    def test_unknown_extension_with_slices_metadata(self):
        """Test unknown extension with num_slices metadata."""
        metadata = {"num_slices": 100}
        mode, flags = decide_input_mode("file.xyz", metadata)

        assert mode == InputMode.THREE_D


# =============================================================================
# Utility Function Tests
# =============================================================================

class TestUtilityFunctions:
    """Tests for utility functions."""

    def test_get_supported_extensions(self):
        """Test get_supported_extensions returns expected structure."""
        exts = get_supported_extensions()

        assert "2d" in exts
        assert "3d" in exts
        assert ".png" in exts["2d"]
        assert ".nii.gz" in exts["3d"]

    @pytest.mark.parametrize("path,expected", [
        ("scan.png", True),
        ("scan.jpg", True),
        ("volume.nii", True),
        ("volume.nii.gz", True),
        ("slice.dcm", True),
        ("file.xyz", False),
        ("file.doc", False),
    ])
    def test_is_supported_format(self, path, expected):
        """Test is_supported_format for various extensions."""
        assert is_supported_format(path) == expected

    def test_is_supported_format_directory(self):
        """Test that directories are considered supported."""
        with tempfile.TemporaryDirectory() as tmpdir:
            assert is_supported_format(tmpdir) is True

    def test_create_flags_from_status_2d(self):
        """Test creating flags from 2D status."""
        status_3d = {
            "input_type_used": "2D_jpg",
            "patient_volume_used": False,
            "mask_postprocess": {"components_found": 3},
            "warnings": ["Test warning"],
        }

        flags = create_flags_from_status(status_3d)

        assert flags.input_mode == InputMode.TWO_D
        assert flags.is_2d_projection is True
        assert flags.extrusion_severity == "severe"
        assert flags.num_components == 3
        assert "Test warning" in flags.warnings

    def test_create_flags_from_status_3d(self):
        """Test creating flags from 3D status."""
        status_3d = {
            "input_type_used": "nifti_volume",
            "patient_volume_used": True,
            "mask_postprocess": {"components_found": 1},
        }

        flags = create_flags_from_status(status_3d)

        assert flags.input_mode == InputMode.THREE_D
        assert flags.is_2d_projection is False
        assert flags.extrusion_severity == "none"
        assert flags.spacing_known is True


# =============================================================================
# Extension Coverage Tests
# =============================================================================

class TestExtensionCoverage:
    """Ensure all documented extensions are covered."""

    def test_2d_extensions_documented(self):
        """Test that all 2D extensions in constant are handled."""
        expected_2d = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp", ".gif"}
        assert TWO_D_EXTENSIONS == expected_2d

    def test_3d_extensions_documented(self):
        """Test that all 3D extensions in constant are handled."""
        expected_3d = {".nii", ".nii.gz", ".dcm", ".npy", ".npz", ".mha", ".mhd", ".nrrd"}
        assert THREE_D_EXTENSIONS == expected_3d


# =============================================================================
# 2D Input Blocking Tests
# =============================================================================

class TestProjectionExtrusionBlocking:
    """Tests for projection_extrusion_blocked flag and 2D input blocking."""

    def test_projection_extrusion_blocked_default_false(self):
        """Test that projection_extrusion_blocked defaults to False."""
        flags = ReliabilityFlags()
        assert flags.projection_extrusion_blocked is False

    def test_projection_extrusion_blocked_can_be_set(self):
        """Test that projection_extrusion_blocked can be set to True."""
        flags = ReliabilityFlags()
        flags.projection_extrusion_blocked = True
        assert flags.projection_extrusion_blocked is True

    def test_2d_input_requires_extrusion(self):
        """Test that 2D mode indicates extrusion is required."""
        mode, flags = decide_input_mode("scan.png")
        assert mode == InputMode.TWO_D
        assert mode.requires_extrusion is True
        assert flags.is_2d_projection is True

    def test_3d_input_does_not_require_extrusion(self):
        """Test that 3D mode does not require extrusion."""
        with tempfile.NamedTemporaryFile(suffix=".nii") as f:
            mode, flags = decide_input_mode(f.name)
            assert mode == InputMode.THREE_D
            assert mode.requires_extrusion is False
            assert flags.is_2d_projection is False

    def test_reliability_flags_for_2d_jpg(self):
        """Test reliability flags for JPG input."""
        mode, flags = decide_input_mode("brain_scan.jpg")
        assert mode == InputMode.TWO_D
        assert flags.is_2d_projection is True
        assert flags.extrusion_severity == "severe"

    def test_reliability_flags_for_2d_png(self):
        """Test reliability flags for PNG input."""
        mode, flags = decide_input_mode("brain_scan.png")
        assert mode == InputMode.TWO_D
        assert flags.is_2d_projection is True

    def test_reliability_flags_for_3d_nifti(self):
        """Test reliability flags for NIfTI input."""
        with tempfile.NamedTemporaryFile(suffix=".nii.gz") as f:
            mode, flags = decide_input_mode(f.name)
            assert mode == InputMode.THREE_D
            assert flags.is_2d_projection is False
            assert flags.extrusion_severity == "none"

    def test_2d_input_should_block_tumor_mesh(self):
        """Test that 2D input mode indicates tumor mesh should be blocked.

        This test verifies the flag can be set for 2D inputs.
        Actual mesh blocking is tested in integration tests.
        """
        mode, flags = decide_input_mode("scan.png")
        assert mode == InputMode.TWO_D

        # Application code should set this flag when 2D input is detected
        flags.projection_extrusion_blocked = True
        assert flags.projection_extrusion_blocked is True
        assert flags.is_2d_projection is True

    def test_3d_input_should_not_block_tumor_mesh(self):
        """Test that 3D input mode does not block tumor mesh."""
        with tempfile.NamedTemporaryFile(suffix=".nii") as f:
            mode, flags = decide_input_mode(f.name)
            assert mode == InputMode.THREE_D

            # For 3D inputs, projection_extrusion_blocked should remain False
            assert flags.projection_extrusion_blocked is False
            assert flags.is_2d_projection is False

    def test_create_flags_sets_extrusion_severity_for_2d(self):
        """Test that create_flags_from_status sets extrusion severity correctly."""
        status_3d = {
            "input_type_used": "2D_png",
            "patient_volume_used": False,
        }
        flags = create_flags_from_status(status_3d)
        assert flags.is_2d_projection is True
        assert flags.extrusion_severity == "severe"
        assert flags.input_mode == InputMode.TWO_D


class TestTumorMeshBlockingIntegration:
    """Integration tests for tumor mesh blocking.

    These tests verify the blocking behavior is correctly applied
    when processing 2D inputs.
    """

    def test_2d_input_detection_for_common_formats(self):
        """Test that common 2D formats are detected correctly."""
        for ext in [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]:
            mode, flags = decide_input_mode(f"scan{ext}")
            assert mode == InputMode.TWO_D, f"Expected 2D for {ext}"
            assert flags.is_2d_projection is True, f"Expected is_2d_projection for {ext}"

    def test_3d_input_detection_for_medical_formats(self):
        """Test that medical 3D formats are detected correctly."""
        for ext in [".nii", ".nii.gz", ".dcm", ".npy", ".mha", ".nrrd"]:
            with tempfile.NamedTemporaryFile(suffix=ext) as f:
                mode, flags = decide_input_mode(f.name)
                assert mode == InputMode.THREE_D, f"Expected 3D for {ext}"
                assert flags.is_2d_projection is False, f"Expected not is_2d_projection for {ext}"

    def test_flags_to_dict_includes_projection_blocked(self):
        """Test that ReliabilityFlags.to_dict includes projection_extrusion_blocked."""
        flags = ReliabilityFlags()
        flags.projection_extrusion_blocked = True

        d = flags.to_dict()
        assert "projection_extrusion_blocked" in d
        assert d["projection_extrusion_blocked"] is True

    def test_flags_to_dict_projection_blocked_default_false(self):
        """Test that projection_extrusion_blocked is False by default in dict."""
        flags = ReliabilityFlags()
        d = flags.to_dict()
        assert d["projection_extrusion_blocked"] is False


# =============================================================================
# Volume Metrics Unavailable Tests (2D Input / Unknown Spacing)
# =============================================================================

class TestVolumeMetricsUnavailable:
    """Tests for volume metrics being None when input is 2D or spacing unknown."""

    def test_2d_input_volume_mm3_should_be_none(self):
        """Test that volume_mm3 should be None for 2D inputs.

        When input_mode is TWO_D, volume metrics computed from extrusion
        are unreliable and should be set to None.
        """
        mode, flags = decide_input_mode("scan.png")
        assert mode == InputMode.TWO_D

        # For 2D inputs, apps should set volume_mm3 to None
        # This test documents the expected behavior
        assert flags.is_2d_projection is True
        assert mode.requires_extrusion is True

        # Volume metrics should be considered unavailable for 2D
        # The actual None setting happens in app_orchestrator._package_results
        # Here we verify the conditions that trigger it

    def test_2d_jpg_volume_metrics_unavailable(self):
        """Test JPG input should have unavailable volume metrics."""
        mode, flags = decide_input_mode("brain_scan.jpg")
        assert mode == InputMode.TWO_D
        assert flags.is_2d_projection is True
        # Extrusion severity should be severe for 2D
        assert flags.extrusion_severity == "severe"

    def test_2d_png_volume_metrics_unavailable(self):
        """Test PNG input should have unavailable volume metrics."""
        mode, flags = decide_input_mode("mri_slice.png")
        assert mode == InputMode.TWO_D
        assert flags.is_2d_projection is True

    def test_3d_nifti_with_spacing_has_volume_metrics(self):
        """Test NIfTI with known spacing should have volume metrics available."""
        with tempfile.NamedTemporaryFile(suffix=".nii") as f:
            metadata = {"spacing": (1.0, 1.0, 2.0)}
            mode, flags = decide_input_mode(f.name, metadata)

            assert mode == InputMode.THREE_D
            assert flags.is_2d_projection is False
            assert flags.spacing_known is True
            # Volume metrics should be available for 3D with known spacing

    def test_3d_without_spacing_volume_mm3_unavailable(self):
        """Test 3D input without spacing should have volume_mm3 unavailable."""
        with tempfile.NamedTemporaryFile(suffix=".nii") as f:
            # No spacing metadata provided
            mode, flags = decide_input_mode(f.name)

            assert mode == InputMode.THREE_D
            # Without spacing metadata, spacing_known may be False
            # z_extent_slices can still be computed (slice count)
            # but volume_mm3 requires physical spacing

    def test_reliability_flags_spacing_known_affects_metrics(self):
        """Test that spacing_known flag determines metric availability."""
        flags_known = ReliabilityFlags(
            spacing_known=True,
            spacing_values=(1.0, 1.0, 2.0)
        )
        assert flags_known.spacing_known is True

        flags_unknown = ReliabilityFlags(
            spacing_known=False,
            spacing_values=None
        )
        assert flags_unknown.spacing_known is False

    def test_2d_input_mode_requires_extrusion_true(self):
        """Test that 2D input mode requires_extrusion is True."""
        assert InputMode.TWO_D.requires_extrusion is True

    def test_3d_input_mode_requires_extrusion_false(self):
        """Test that 3D input mode requires_extrusion is False."""
        assert InputMode.THREE_D.requires_extrusion is False


class TestVolumeMetricsNullHandling:
    """Tests for proper null/None handling in volume metrics."""

    def test_flags_to_dict_handles_none_spacing(self):
        """Test that to_dict properly handles None spacing_values."""
        flags = ReliabilityFlags(
            spacing_known=False,
            spacing_values=None
        )
        d = flags.to_dict()
        assert d["spacing_known"] is False
        assert d["spacing_values"] is None

    def test_flags_to_dict_includes_tuple_spacing(self):
        """Test that to_dict properly includes spacing tuple."""
        flags = ReliabilityFlags(
            spacing_known=True,
            spacing_values=(1.0, 1.0, 2.0)
        )
        d = flags.to_dict()
        assert d["spacing_known"] is True
        # spacing_values is returned as tuple (JSON serialization handles conversion)
        assert d["spacing_values"] == (1.0, 1.0, 2.0) or d["spacing_values"] == [1.0, 1.0, 2.0]

    def test_2d_input_all_common_formats(self):
        """Test all common 2D formats should have unavailable volume metrics."""
        formats_2d = [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp", ".gif"]
        for ext in formats_2d:
            mode, flags = decide_input_mode(f"scan{ext}")
            assert mode == InputMode.TWO_D, f"Expected 2D mode for {ext}"
            assert flags.is_2d_projection is True, f"Expected is_2d_projection for {ext}"
            # For all 2D inputs, volume metrics from extrusion are unreliable

    def test_3d_input_all_medical_formats(self):
        """Test all medical 3D formats should support volume metrics."""
        formats_3d = [".nii", ".nii.gz", ".dcm", ".npy", ".mha", ".nrrd"]
        for ext in formats_3d:
            with tempfile.NamedTemporaryFile(suffix=ext) as f:
                mode, flags = decide_input_mode(f.name)
                assert mode == InputMode.THREE_D, f"Expected 3D mode for {ext}"
                assert flags.is_2d_projection is False, f"Expected not is_2d_projection for {ext}"
                # For 3D inputs, volume metrics are potentially available
                # (depends on spacing being known)


# =============================================================================
# Run tests
# =============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
