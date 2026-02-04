#!/usr/bin/env python3
"""
Tests for Volume I/O Module
============================

Tests volume metadata logging and save/load functionality.

Run with:
    pytest tests/test_volume_io.py -v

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

from volume_io import (
    TumorSource,
    VolumeMetadata,
    VolumeLogger,
    save_tumor_volume,
    load_tumor_volume,
    create_default_affine,
    infer_tumor_source,
)


# =============================================================================
# FIXTURES
# =============================================================================

@pytest.fixture
def synthetic_volume():
    """Create a synthetic 3D tumor volume."""
    volume = np.zeros((64, 64, 32), dtype=np.float32)
    z, y, x = np.ogrid[:64, :64, :32]
    tumor = ((x - 32) ** 2 + (y - 32) ** 2 + (z - 16) ** 2) < 200
    volume[tumor] = 1.0
    return volume


@pytest.fixture
def binary_volume():
    """Create a binary 3D volume."""
    volume = np.zeros((32, 32, 16), dtype=np.uint8)
    volume[10:20, 10:20, 5:12] = 1
    return volume


@pytest.fixture
def default_spacing():
    """Default voxel spacing."""
    return (1.0, 1.0, 2.0)


# =============================================================================
# TUMOR SOURCE TESTS
# =============================================================================

class TestTumorSource:
    """Test TumorSource enum."""

    def test_all_sources_have_description(self):
        """All sources should have descriptions."""
        for source in TumorSource:
            assert len(source.description) > 0

    def test_all_sources_have_reliability(self):
        """All sources should have reliability rating."""
        for source in TumorSource:
            assert source.reliability in ["LOW", "MEDIUM", "HIGH", "UNKNOWN"]

    def test_str_conversion(self):
        """TumorSource should convert to string."""
        assert str(TumorSource.SINGLE_2D_CAM) == "single_2d_cam_projection"
        assert str(TumorSource.REAL_SEGMENTATION) == "real_3d_segmentation"

    def test_source_from_value(self):
        """Should create TumorSource from string value."""
        source = TumorSource("single_2d_cam_projection")
        assert source == TumorSource.SINGLE_2D_CAM


# =============================================================================
# VOLUME METADATA TESTS
# =============================================================================

class TestVolumeMetadata:
    """Test VolumeMetadata dataclass."""

    def test_to_dict(self, synthetic_volume, default_spacing):
        """Metadata should serialize to dict."""
        metadata = VolumeMetadata(
            shape=synthetic_volume.shape,
            dtype=str(synthetic_volume.dtype),
            unique_values=[0.0, 1.0],
            num_unique=2,
            voxel_spacing=default_spacing,
            affine=np.eye(4),
            source=TumorSource.SINGLE_2D_CAM,
            min_value=0.0,
            max_value=1.0,
            mean_value=0.5,
            std_value=0.5,
            nonzero_count=1000,
            nonzero_fraction=0.1,
            volume_mm3=2000.0,
        )

        d = metadata.to_dict()
        assert isinstance(d, dict)
        assert d['shape'] == [64, 64, 32]
        assert d['source'] == "single_2d_cam_projection"
        assert d['source_reliability'] == "LOW"

    def test_to_dict_json_serializable(self, synthetic_volume):
        """to_dict output should be JSON serializable."""
        metadata = VolumeMetadata(
            shape=synthetic_volume.shape,
            dtype=str(synthetic_volume.dtype),
            unique_values=np.unique(synthetic_volume).tolist(),
            num_unique=2,
            voxel_spacing=(1.0, 1.0, 1.0),
            affine=np.eye(4),
            source=TumorSource.SINGLE_2D_CAM,
            min_value=0.0,
            max_value=1.0,
            mean_value=0.5,
            std_value=0.5,
            nonzero_count=1000,
            nonzero_fraction=0.1,
        )

        # Should not raise
        json_str = json.dumps(metadata.to_dict())
        assert len(json_str) > 0


# =============================================================================
# VOLUME LOGGER TESTS
# =============================================================================

class TestVolumeLogger:
    """Test VolumeLogger class."""

    def test_log_volume_returns_metadata(self, synthetic_volume, default_spacing):
        """log_volume should return VolumeMetadata."""
        logger = VolumeLogger(print_output=False)
        metadata = logger.log_volume(
            synthetic_volume,
            spacing=default_spacing,
            source=TumorSource.SINGLE_2D_CAM,
        )

        assert isinstance(metadata, VolumeMetadata)
        assert metadata.shape == synthetic_volume.shape
        assert metadata.dtype == "float32"

    def test_log_volume_computes_stats(self, synthetic_volume):
        """log_volume should compute correct statistics."""
        logger = VolumeLogger(print_output=False)
        metadata = logger.log_volume(synthetic_volume)

        assert metadata.min_value == 0.0
        assert metadata.max_value == 1.0
        assert metadata.nonzero_count > 0
        assert 0 < metadata.nonzero_fraction < 1

    def test_log_volume_computes_volume_mm3(self, synthetic_volume, default_spacing):
        """log_volume should compute volume in mm³."""
        logger = VolumeLogger(print_output=False)
        metadata = logger.log_volume(synthetic_volume, spacing=default_spacing)

        assert metadata.volume_mm3 is not None
        assert metadata.volume_mm3 > 0

        # Manual check: nonzero_count * voxel_volume
        expected_volume = metadata.nonzero_count * np.prod(default_spacing)
        assert abs(metadata.volume_mm3 - expected_volume) < 0.1

    def test_log_volume_unique_values(self, binary_volume):
        """log_volume should list unique values."""
        logger = VolumeLogger(print_output=False)
        metadata = logger.log_volume(binary_volume)

        assert metadata.num_unique == 2
        assert 0 in metadata.unique_values
        assert 1 in metadata.unique_values

    def test_log_volume_prints_output(self, synthetic_volume, capsys):
        """log_volume with print_output=True should print."""
        logger = VolumeLogger(print_output=True)
        logger.log_volume(synthetic_volume, name="test_vol")

        captured = capsys.readouterr()
        assert "VOLUME METADATA: test_vol" in captured.out
        assert "Shape:" in captured.out


# =============================================================================
# SAVE/LOAD TESTS
# =============================================================================

class TestSaveLoad:
    """Test save and load functions."""

    def test_save_creates_npy(self, synthetic_volume, tmp_path):
        """save_tumor_volume should create .npy file."""
        saved = save_tumor_volume(
            synthetic_volume, tmp_path,
            save_nifti=False, log_output=False
        )

        assert 'npy' in saved
        assert saved['npy'].exists()
        assert saved['npy'].suffix == '.npy'

    def test_save_creates_nifti(self, synthetic_volume, tmp_path, default_spacing):
        """save_tumor_volume should create .nii.gz file."""
        saved = save_tumor_volume(
            synthetic_volume, tmp_path,
            spacing=default_spacing,
            save_npy=False, log_output=False
        )

        assert 'nifti' in saved
        assert saved['nifti'].exists()
        assert '.nii' in str(saved['nifti'])

    def test_save_creates_metadata_json(self, synthetic_volume, tmp_path):
        """save_tumor_volume should create metadata JSON."""
        saved = save_tumor_volume(
            synthetic_volume, tmp_path,
            save_npy=False, save_nifti=False,
            log_output=False
        )

        assert 'metadata' in saved
        assert saved['metadata'].exists()

        with open(saved['metadata']) as f:
            data = json.load(f)
        assert 'shape' in data
        assert 'source' in data

    def test_load_npy_roundtrip(self, synthetic_volume, tmp_path):
        """Saved .npy should load correctly."""
        saved = save_tumor_volume(
            synthetic_volume, tmp_path,
            save_nifti=False, log_output=False
        )

        loaded, metadata = load_tumor_volume(saved['npy'])

        assert loaded.shape == synthetic_volume.shape
        assert np.allclose(loaded, synthetic_volume)

    def test_load_npy_with_metadata(self, synthetic_volume, tmp_path, default_spacing):
        """Loading .npy should also load metadata if available."""
        saved = save_tumor_volume(
            synthetic_volume, tmp_path,
            spacing=default_spacing,
            source=TumorSource.SINGLE_2D_CAM,
            save_nifti=False, log_output=False
        )

        loaded, metadata = load_tumor_volume(saved['npy'])

        assert metadata is not None
        assert metadata.source == TumorSource.SINGLE_2D_CAM
        assert metadata.voxel_spacing == default_spacing

    def test_load_nifti_roundtrip(self, synthetic_volume, tmp_path, default_spacing):
        """Saved NIfTI should load correctly."""
        saved = save_tumor_volume(
            synthetic_volume, tmp_path,
            spacing=default_spacing,
            save_npy=False, log_output=False
        )

        loaded, metadata = load_tumor_volume(saved['nifti'])

        assert loaded.shape == synthetic_volume.shape
        assert metadata is not None
        assert metadata.voxel_spacing == default_spacing

    def test_save_with_custom_prefix(self, synthetic_volume, tmp_path):
        """save_tumor_volume should use custom prefix."""
        saved = save_tumor_volume(
            synthetic_volume, tmp_path,
            prefix="my_tumor",
            save_nifti=False, log_output=False
        )

        assert "my_tumor" in saved['npy'].name

    def test_save_includes_source(self, synthetic_volume, tmp_path):
        """Saved metadata should include source."""
        saved = save_tumor_volume(
            synthetic_volume, tmp_path,
            source=TumorSource.REAL_SEGMENTATION,
            save_npy=False, save_nifti=False,
            log_output=False
        )

        with open(saved['metadata']) as f:
            data = json.load(f)

        assert data['source'] == "real_3d_segmentation"
        assert data['source_reliability'] == "HIGH"


# =============================================================================
# HELPER FUNCTION TESTS
# =============================================================================

class TestHelpers:
    """Test helper functions."""

    def test_create_default_affine(self):
        """create_default_affine should create valid affine."""
        affine = create_default_affine(spacing=(1.0, 1.0, 2.0))

        assert affine.shape == (4, 4)
        assert affine[0, 0] == 1.0
        assert affine[1, 1] == 1.0
        assert affine[2, 2] == 2.0
        assert affine[3, 3] == 1.0

    def test_create_default_affine_with_origin(self):
        """create_default_affine should include origin."""
        affine = create_default_affine(
            spacing=(1.0, 1.0, 1.0),
            origin=(10.0, 20.0, 30.0)
        )

        assert affine[0, 3] == 10.0
        assert affine[1, 3] == 20.0
        assert affine[2, 3] == 30.0

    def test_infer_tumor_source_single_cam(self):
        """Default should be single 2D CAM."""
        source = infer_tumor_source()
        assert source == TumorSource.SINGLE_2D_CAM

    def test_infer_tumor_source_segmentation(self):
        """Segmentation network should be highest priority."""
        source = infer_tumor_source(
            has_multiple_slices_cam=True,
            has_segmentation_network=True,
        )
        assert source == TumorSource.REAL_SEGMENTATION

    def test_infer_tumor_source_per_slice(self):
        """Per-slice CAM should be inferred."""
        source = infer_tumor_source(has_multiple_slices_cam=True)
        assert source == TumorSource.PER_SLICE_CAM_STACK

    def test_infer_tumor_source_atlas(self):
        """Atlas-based should be inferred."""
        source = infer_tumor_source(is_atlas_based=True)
        assert source == TumorSource.ATLAS_BASED

    def test_infer_tumor_source_manual(self):
        """Manual should be highest priority."""
        source = infer_tumor_source(
            has_segmentation_network=True,
            is_manual=True,
        )
        assert source == TumorSource.MANUAL


# =============================================================================
# EDGE CASES
# =============================================================================

class TestEdgeCases:
    """Test edge cases."""

    def test_empty_volume(self, tmp_path):
        """Handle empty volume."""
        volume = np.zeros((32, 32, 16), dtype=np.float32)

        saved = save_tumor_volume(
            volume, tmp_path,
            log_output=False, save_nifti=False
        )

        loaded, metadata = load_tumor_volume(saved['npy'])
        assert metadata.nonzero_count == 0
        assert metadata.nonzero_fraction == 0.0

    def test_all_ones_volume(self, tmp_path):
        """Handle volume with all ones."""
        volume = np.ones((32, 32, 16), dtype=np.float32)

        logger = VolumeLogger(print_output=False)
        metadata = logger.log_volume(volume)

        assert metadata.nonzero_fraction == 1.0
        assert metadata.num_unique == 1

    def test_continuous_values(self, tmp_path):
        """Handle volume with continuous values."""
        volume = np.random.rand(32, 32, 16).astype(np.float32)

        logger = VolumeLogger(print_output=False)
        metadata = logger.log_volume(volume)

        assert metadata.num_unique > 2
        assert metadata.min_value >= 0
        assert metadata.max_value <= 1


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
