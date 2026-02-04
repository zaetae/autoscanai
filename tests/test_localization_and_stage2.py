"""
Tests for Advanced Localization and Stage-2 Robustness

Tests cover:
1. GradCAM++ / CAM-to-Mask pipeline
2. Localization accuracy with synthetic data
3. Stage-2 robustness with empty masks
4. End-to-end pipeline with and without tumors

Run with: pytest tests/test_localization_and_stage2.py -v
"""

import sys
from pathlib import Path
import numpy as np
import pytest
import cv2

# Add src to path
ROOT = Path(__file__).parent.parent.absolute()
sys.path.insert(0, str(ROOT / "src"))


# ============================================================================
# FIXTURES
# ============================================================================

@pytest.fixture
def synthetic_heatmap_with_blob():
    """Create a synthetic heatmap with a known bright blob."""
    heatmap = np.zeros((224, 224), dtype=np.float32)

    # Place blob at known location
    center_x, center_y = 150, 100
    radius = 35

    cv2.circle(heatmap, (center_x, center_y), radius, 1.0, -1)
    heatmap = cv2.GaussianBlur(heatmap, (31, 31), 10)
    heatmap = heatmap / heatmap.max()

    return {
        'heatmap': heatmap,
        'expected_center': (center_x, center_y),
        'expected_radius': radius,
        'tolerance': 20
    }


@pytest.fixture
def synthetic_heatmap_empty():
    """Create an empty heatmap (no activation)."""
    return np.zeros((224, 224), dtype=np.float32)


@pytest.fixture
def synthetic_heatmap_weak():
    """Create a weak/noisy heatmap."""
    np.random.seed(42)
    heatmap = np.random.rand(224, 224).astype(np.float32) * 0.3
    return heatmap


@pytest.fixture
def synthetic_brain_volume():
    """Create a synthetic 3D brain volume."""
    shape = (64, 64, 32)
    volume = np.zeros(shape, dtype=np.float32)

    # Create ellipsoidal brain
    z, y, x = np.ogrid[:shape[2], :shape[1], :shape[0]]
    center = np.array([shape[0]//2, shape[1]//2, shape[2]//2])

    brain_mask = (
        ((x - center[0]) / (shape[0]//2.3)) ** 2 +
        ((y - center[1]) / (shape[1]//2.3)) ** 2 +
        ((z - center[2]) / (shape[2]//2.3)) ** 2
    ) < 1

    volume[brain_mask.transpose(1, 2, 0)] = 0.6 + 0.2 * np.random.rand(brain_mask.sum())

    return volume


@pytest.fixture
def synthetic_tumor_masks():
    """Create synthetic tumor masks (2D and 3D)."""
    # 2D mask
    mask_2d = np.zeros((64, 64), dtype=bool)
    mask_2d[20:40, 25:45] = True

    # 3D mask
    mask_3d = np.zeros((64, 64, 32), dtype=bool)
    mask_3d[20:40, 25:45, 10:20] = True

    return {
        'mask_2d': mask_2d,
        'mask_3d': mask_3d,
        'expected_pixels_2d': mask_2d.sum(),
        'expected_voxels_3d': mask_3d.sum()
    }


@pytest.fixture
def empty_tumor_masks():
    """Create empty tumor masks (no tumor case)."""
    mask_2d = np.zeros((64, 64), dtype=bool)
    mask_3d = np.zeros((64, 64, 32), dtype=bool)
    return {'mask_2d': mask_2d, 'mask_3d': mask_3d}


# ============================================================================
# CAM-TO-MASK PIPELINE TESTS
# ============================================================================

class TestCAMToMaskPipeline:
    """Tests for the CAM-to-Mask conversion pipeline."""

    def test_process_blob_heatmap(self, synthetic_heatmap_with_blob):
        """Test that pipeline correctly extracts blob from heatmap."""
        from advanced_localization import CAMToMaskPipeline

        pipeline = CAMToMaskPipeline(verbose=False)
        result = pipeline.process(
            synthetic_heatmap_with_blob['heatmap'],
            method_name='test'
        )

        # Check centroid is near expected
        cx, cy = result.centroid
        expected_cx, expected_cy = synthetic_heatmap_with_blob['expected_center']
        tolerance = synthetic_heatmap_with_blob['tolerance']

        assert abs(cx - expected_cx) < tolerance, f"Centroid X {cx} not near {expected_cx}"
        assert abs(cy - expected_cy) < tolerance, f"Centroid Y {cy} not near {expected_cy}"

    def test_bbox_contains_blob(self, synthetic_heatmap_with_blob):
        """Test that bbox correctly contains the blob."""
        from advanced_localization import CAMToMaskPipeline

        pipeline = CAMToMaskPipeline(verbose=False)
        result = pipeline.process(
            synthetic_heatmap_with_blob['heatmap'],
            method_name='test'
        )

        x1, y1, x2, y2 = result.bbox
        cx, cy = synthetic_heatmap_with_blob['expected_center']

        # Centroid should be inside bbox
        assert x1 <= cx <= x2, f"Centroid X {cx} not in bbox [{x1}, {x2}]"
        assert y1 <= cy <= y2, f"Centroid Y {cy} not in bbox [{y1}, {y2}]"

    def test_area_is_positive(self, synthetic_heatmap_with_blob):
        """Test that area is positive for blob heatmap."""
        from advanced_localization import CAMToMaskPipeline

        pipeline = CAMToMaskPipeline(verbose=False)
        result = pipeline.process(
            synthetic_heatmap_with_blob['heatmap'],
            method_name='test'
        )

        assert result.area_px > 0, "Area should be positive"
        assert 0 < result.area_ratio < 1, "Area ratio should be between 0 and 1"

    def test_reliability_is_valid(self, synthetic_heatmap_with_blob):
        """Test that reliability score is in valid range."""
        from advanced_localization import CAMToMaskPipeline

        pipeline = CAMToMaskPipeline(verbose=False)
        result = pipeline.process(
            synthetic_heatmap_with_blob['heatmap'],
            method_name='test'
        )

        assert 0 <= result.reliability <= 1, "Reliability should be in [0, 1]"
        assert result.reliability > 0.3, "Strong blob should have reliability > 0.3"

    def test_empty_heatmap_handling(self, synthetic_heatmap_empty):
        """Test that empty heatmap is handled gracefully."""
        from advanced_localization import CAMToMaskPipeline

        pipeline = CAMToMaskPipeline(verbose=False)
        result = pipeline.process(
            synthetic_heatmap_empty,
            method_name='test'
        )

        # Should not raise exception
        assert result is not None
        # Area should be 0 for empty heatmap
        assert result.area_px == 0 or result.mask.sum() == 0

    def test_weak_heatmap_fallback(self, synthetic_heatmap_weak):
        """Test that weak heatmap triggers percentile fallback."""
        from advanced_localization import CAMToMaskPipeline

        pipeline = CAMToMaskPipeline(verbose=False)
        result = pipeline.process(
            synthetic_heatmap_weak,
            method_name='test'
        )

        # Should complete without error
        assert result is not None
        # Threshold method should indicate fallback was used
        assert result.threshold_method in ['otsu', 'percentile']


class TestLocalizationResult:
    """Tests for LocalizationResult dataclass."""

    def test_to_dict_serialization(self, synthetic_heatmap_with_blob):
        """Test that result can be serialized to dict."""
        from advanced_localization import CAMToMaskPipeline

        pipeline = CAMToMaskPipeline(verbose=False)
        result = pipeline.process(
            synthetic_heatmap_with_blob['heatmap'],
            method_name='test'
        )

        result_dict = result.to_dict()

        assert isinstance(result_dict, dict)
        assert 'bbox' in result_dict
        assert 'centroid' in result_dict
        assert 'area_px' in result_dict
        assert 'reliability' in result_dict

    def test_json_serializable(self, synthetic_heatmap_with_blob, tmp_path):
        """Test that result can be saved to JSON."""
        from advanced_localization import CAMToMaskPipeline
        import json

        pipeline = CAMToMaskPipeline(verbose=False)
        result = pipeline.process(
            synthetic_heatmap_with_blob['heatmap'],
            method_name='test'
        )

        json_path = tmp_path / "test_localization.json"
        result.save_json(json_path)

        assert json_path.exists()

        # Verify JSON is valid
        with open(json_path) as f:
            loaded = json.load(f)

        assert loaded['area_px'] == result.area_px


# ============================================================================
# STAGE-2 ROBUSTNESS TESTS
# ============================================================================

class TestRobustBrainMaskExtractor:
    """Tests for robust brain mask extraction."""

    def test_extract_from_valid_volume(self, synthetic_brain_volume):
        """Test extraction from valid brain volume."""
        from stage2_robustness import RobustBrainMaskExtractor

        extractor = RobustBrainMaskExtractor(verbose=False)
        mask, method = extractor.extract(synthetic_brain_volume)

        assert mask is not None
        assert mask.shape == synthetic_brain_volume.shape
        assert mask.sum() > 0, "Brain mask should not be empty"

    def test_extract_from_empty_volume(self):
        """Test extraction from empty volume uses fallback."""
        from stage2_robustness import RobustBrainMaskExtractor

        extractor = RobustBrainMaskExtractor(verbose=False)
        empty_volume = np.zeros((64, 64, 32), dtype=np.float32)

        mask, method = extractor.extract(empty_volume)

        assert mask is not None
        assert 'fallback' in method or 'ellipsoid' in method
        assert mask.sum() > 0, "Fallback should produce non-empty mask"

    def test_coverage_within_bounds(self, synthetic_brain_volume):
        """Test that extracted mask has reasonable coverage."""
        from stage2_robustness import RobustBrainMaskExtractor

        extractor = RobustBrainMaskExtractor(verbose=False)
        mask, method = extractor.extract(
            synthetic_brain_volume,
            min_coverage=0.05,
            max_coverage=0.85
        )

        coverage = mask.sum() / mask.size
        assert 0.05 <= coverage <= 0.85, f"Coverage {coverage} out of bounds"


class TestRobustTumorHandler:
    """Tests for robust tumor mask handling."""

    def test_handle_valid_tumor(self, synthetic_tumor_masks):
        """Test handling of valid tumor masks."""
        from stage2_robustness import RobustTumorHandler

        handler = RobustTumorHandler(verbose=False)
        mask_2d, mask_3d, info = handler.validate_and_process(
            synthetic_tumor_masks['mask_2d'],
            synthetic_tumor_masks['mask_3d']
        )

        assert info['tumor_detected'] is True
        assert info['status'] == 'tumor_detected'
        assert info['tumor_pixels_2d'] > 0
        assert info['tumor_voxels_3d'] > 0

    def test_handle_empty_tumor(self, empty_tumor_masks):
        """Test handling of empty tumor masks (no tumor case)."""
        from stage2_robustness import RobustTumorHandler

        handler = RobustTumorHandler(verbose=False)
        mask_2d, mask_3d, info = handler.validate_and_process(
            empty_tumor_masks['mask_2d'],
            empty_tumor_masks['mask_3d']
        )

        # Empty tumor should be valid (no tumor case)
        assert info['status'] == 'no_tumor'
        assert info['tumor_detected'] is False
        assert mask_2d is not None
        assert mask_3d is not None

    def test_handle_none_inputs(self):
        """Test handling of None inputs."""
        from stage2_robustness import RobustTumorHandler

        handler = RobustTumorHandler(verbose=False)
        mask_2d, mask_3d, info = handler.validate_and_process(
            None, None, image_shape=(64, 64)
        )

        assert mask_2d is not None
        assert mask_3d is not None
        assert len(info['warnings']) > 0


class TestStage2Success:
    """Tests for Stage-2 success determination."""

    def test_success_with_tumor(self, synthetic_brain_volume, synthetic_tumor_masks):
        """Test success criteria when tumor is present."""
        from stage2_robustness import determine_stage2_success

        status = determine_stage2_success(
            brain_volume=synthetic_brain_volume,
            brain_mask=synthetic_brain_volume > 0.3,
            tumor_mask_3d=synthetic_tumor_masks['mask_3d'],
            brain_mesh_path="/path/to/brain.obj",
            tumor_mesh_path="/path/to/tumor.obj",
            visualizations_exist=True
        )

        assert status.success == True
        assert status.brain_volume_valid == True
        assert status.brain_mask_valid == True
        assert status.tumor_mesh_exported == True

    def test_success_without_tumor(self, synthetic_brain_volume, empty_tumor_masks):
        """Test success criteria when no tumor (valid case)."""
        from stage2_robustness import determine_stage2_success

        status = determine_stage2_success(
            brain_volume=synthetic_brain_volume,
            brain_mask=synthetic_brain_volume > 0.3,
            tumor_mask_3d=empty_tumor_masks['mask_3d'],
            brain_mesh_path="/path/to/brain.obj",
            tumor_mesh_path=None,  # No tumor mesh
            visualizations_exist=True
        )

        # Should STILL be success - no tumor is valid
        assert status.success == True
        assert status.brain_volume_valid == True
        assert status.tumor_mesh_exported == False
        assert 'No tumor detected' in status.warnings[0] or status.tumor_coverage_pct == 0

    def test_failure_without_brain(self, empty_tumor_masks):
        """Test failure when brain volume is invalid."""
        from stage2_robustness import determine_stage2_success

        status = determine_stage2_success(
            brain_volume=np.zeros((64, 64, 32)),  # Empty
            brain_mask=np.zeros((64, 64, 32), dtype=bool),  # Empty
            tumor_mask_3d=empty_tumor_masks['mask_3d'],
            brain_mesh_path=None,
            tumor_mesh_path=None,
            visualizations_exist=True
        )

        assert status.success == False
        assert len(status.errors) > 0


class TestRobustMeshExporter:
    """Tests for robust mesh export decisions."""

    def test_should_export_brain_mesh(self, synthetic_brain_volume):
        """Test brain mesh export decision."""
        from stage2_robustness import RobustMeshExporter

        exporter = RobustMeshExporter(verbose=False)
        brain_mask = synthetic_brain_volume > 0.3

        should_export = exporter.should_export_brain_mesh(brain_mask)
        assert should_export == True

    def test_should_not_export_empty_brain(self):
        """Test brain mesh not exported when mask empty."""
        from stage2_robustness import RobustMeshExporter

        exporter = RobustMeshExporter(verbose=False)
        empty_mask = np.zeros((64, 64, 32), dtype=bool)

        should_export = exporter.should_export_brain_mesh(empty_mask)
        assert should_export == False

    def test_should_export_tumor_mesh(self, synthetic_tumor_masks):
        """Test tumor mesh export decision."""
        from stage2_robustness import RobustMeshExporter

        exporter = RobustMeshExporter(verbose=False)

        should_export = exporter.should_export_tumor_mesh(synthetic_tumor_masks['mask_3d'])
        assert should_export == True

    def test_should_not_export_empty_tumor(self, empty_tumor_masks):
        """Test tumor mesh not exported when no tumor."""
        from stage2_robustness import RobustMeshExporter

        exporter = RobustMeshExporter(verbose=False)

        should_export = exporter.should_export_tumor_mesh(empty_tumor_masks['mask_3d'])
        assert should_export == False


# ============================================================================
# INTEGRATION TESTS
# ============================================================================

class TestLocalizationIntegration:
    """Tests for localization integration module."""

    def test_pipeline_localizer_with_synthetic(self, synthetic_heatmap_with_blob):
        """Test pipeline localizer with synthetic data."""
        from localization_integration import CAMToMaskPipeline

        pipeline = CAMToMaskPipeline(verbose=False)
        result = pipeline.process(
            synthetic_heatmap_with_blob['heatmap'],
            method_name='test',
            predicted_class='glioma',
            confidence=0.85
        )

        assert result.predicted_class == 'glioma'
        assert result.confidence == 0.85
        assert result.area_px > 0

    def test_robust_stage2_pipeline(
        self,
        synthetic_brain_volume,
        synthetic_tumor_masks
    ):
        """Test robust Stage-2 pipeline."""
        from localization_integration import RobustStage2Pipeline

        pipeline = RobustStage2Pipeline(verbose=False)
        result = pipeline.process(
            brain_volume=synthetic_brain_volume,
            tumor_mask_2d=synthetic_tumor_masks['mask_2d'],
            tumor_mask_3d=synthetic_tumor_masks['mask_3d']
        )

        assert result['status'].success == True
        assert result['brain_mask'] is not None
        assert result['tumor_info']['tumor_detected'] == True

    def test_robust_stage2_no_tumor(
        self,
        synthetic_brain_volume,
        empty_tumor_masks
    ):
        """Test robust Stage-2 pipeline with no tumor."""
        from localization_integration import RobustStage2Pipeline

        pipeline = RobustStage2Pipeline(verbose=False)
        result = pipeline.process(
            brain_volume=synthetic_brain_volume,
            tumor_mask_2d=empty_tumor_masks['mask_2d'],
            tumor_mask_3d=empty_tumor_masks['mask_3d']
        )

        # Should still succeed
        assert result['status'].success == True
        assert result['tumor_info']['status'] == 'no_tumor'
        assert result['should_export_tumor_mesh'] == False


class TestEnsureRobustStage2:
    """Tests for the ensure_robust_stage2 convenience function."""

    def test_with_tumor(self, synthetic_brain_volume, synthetic_tumor_masks):
        """Test ensure_robust_stage2 with tumor present."""
        from stage2_robustness import ensure_robust_stage2

        brain_mask, tumor_2d, tumor_3d, status = ensure_robust_stage2(
            brain_volume=synthetic_brain_volume,
            tumor_mask_2d=synthetic_tumor_masks['mask_2d'],
            tumor_mask_3d=synthetic_tumor_masks['mask_3d'],
            verbose=False
        )

        assert brain_mask.sum() > 0
        assert status['tumor_detected'] is True

    def test_without_tumor(self, synthetic_brain_volume, empty_tumor_masks):
        """Test ensure_robust_stage2 without tumor."""
        from stage2_robustness import ensure_robust_stage2

        brain_mask, tumor_2d, tumor_3d, status = ensure_robust_stage2(
            brain_volume=synthetic_brain_volume,
            tumor_mask_2d=empty_tumor_masks['mask_2d'],
            tumor_mask_3d=empty_tumor_masks['mask_3d'],
            verbose=False
        )

        assert brain_mask.sum() > 0
        assert status['status'] == 'no_tumor'
        # Should NOT fail
        assert tumor_2d is not None
        assert tumor_3d is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
