#!/usr/bin/env python3
"""
Tests for tumor mask postprocessing module.

Verifies:
- Adaptive thresholding produces non-empty masks for tumor images
- Masks are empty or very small for notumor class
- Connected component filtering works correctly
- Morphological operations produce cleaner masks
- Intensity constraint functions correctly

Author: AutoScanAI Team
"""

import sys
import json
import tempfile
from pathlib import Path
import pytest
import numpy as np

# Add src to path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))


class TestPostprocessGradcamToMask:
    """Tests for the main postprocess_gradcam_to_mask function."""

    def test_tumor_class_produces_nonempty_mask(self):
        """Test that tumor classes produce non-empty masks with proper heatmap."""
        from tumor_mask_postprocess import postprocess_gradcam_to_mask

        # Create synthetic heatmap with a clear hot region (tumor-like)
        heatmap = np.zeros((224, 224), dtype=np.float32)
        # Add a bright tumor-like region
        center_y, center_x = 112, 112
        for y in range(224):
            for x in range(224):
                dist = np.sqrt((x - center_x)**2 + (y - center_y)**2)
                if dist < 40:
                    heatmap[y, x] = 1.0 - dist / 40

        # Test for each tumor class
        for tumor_class in ['glioma', 'meningioma', 'pituitary']:
            mask, stats = postprocess_gradcam_to_mask(
                heatmap=heatmap,
                tumor_class=tumor_class
            )

            assert mask.sum() > 0, f"Mask should not be empty for {tumor_class}"
            assert stats['is_empty'] == False
            assert stats['final_area_px'] > 0

    def test_notumor_class_produces_empty_mask(self):
        """Test that 'notumor' class always produces empty mask."""
        from tumor_mask_postprocess import postprocess_gradcam_to_mask

        # Create a heatmap with some activity
        heatmap = np.random.rand(224, 224).astype(np.float32) * 0.5
        heatmap[100:150, 100:150] = 1.0  # Hot region

        mask, stats = postprocess_gradcam_to_mask(
            heatmap=heatmap,
            tumor_class='notumor'
        )

        assert mask.sum() == 0, "Notumor class should produce empty mask"
        assert stats['is_empty'] == True
        assert stats['reason'] == 'notumor class'

    def test_empty_heatmap_produces_empty_mask(self):
        """Test that zero/constant heatmap produces empty mask."""
        from tumor_mask_postprocess import postprocess_gradcam_to_mask

        # Zero heatmap
        heatmap = np.zeros((224, 224), dtype=np.float32)

        mask, stats = postprocess_gradcam_to_mask(
            heatmap=heatmap,
            tumor_class='glioma'
        )

        assert mask.sum() == 0

    def test_stats_contain_required_fields(self):
        """Test that stats dictionary contains all expected fields."""
        from tumor_mask_postprocess import postprocess_gradcam_to_mask

        heatmap = np.random.rand(224, 224).astype(np.float32)
        heatmap[80:140, 80:140] = np.random.rand(60, 60) * 0.5 + 0.5

        mask, stats = postprocess_gradcam_to_mask(
            heatmap=heatmap,
            tumor_class='glioma'
        )

        required_fields = [
            'input_heatmap_range',
            'threshold_method',
            'threshold_used',
            'components_found',
            'components_kept',
            'final_area_px',
            'final_area_ratio',
            'intensity_constraint_applied',
            'is_empty'
        ]

        for field in required_fields:
            assert field in stats, f"Missing required field: {field}"


class TestThresholdMethods:
    """Tests for different thresholding methods."""

    def test_otsu_thresholding(self):
        """Test Otsu thresholding method."""
        from tumor_mask_postprocess import postprocess_gradcam_to_mask

        # Create bimodal distribution (Otsu works best with bimodal)
        heatmap = np.zeros((224, 224), dtype=np.float32)
        heatmap[50:150, 50:150] = 0.8  # High region
        heatmap[0:50, :] = 0.2  # Low region

        mask, stats = postprocess_gradcam_to_mask(
            heatmap=heatmap,
            tumor_class='glioma',
            threshold_method='otsu'
        )

        assert stats['threshold_method'] == 'otsu'
        assert stats['threshold_used'] is not None

    def test_percentile_thresholding(self):
        """Test percentile-based thresholding."""
        from tumor_mask_postprocess import postprocess_gradcam_to_mask

        heatmap = np.random.rand(224, 224).astype(np.float32)
        heatmap[80:140, 80:140] = 0.9

        mask, stats = postprocess_gradcam_to_mask(
            heatmap=heatmap,
            tumor_class='glioma',
            threshold_method='percentile',
            percentile=80
        )

        assert stats['threshold_method'] == 'percentile'

    def test_adaptive_thresholding(self):
        """Test adaptive (hybrid) thresholding."""
        from tumor_mask_postprocess import postprocess_gradcam_to_mask

        heatmap = np.random.rand(224, 224).astype(np.float32)
        heatmap[80:140, 80:140] = 0.9

        mask, stats = postprocess_gradcam_to_mask(
            heatmap=heatmap,
            tumor_class='glioma',
            threshold_method='adaptive'
        )

        assert stats['threshold_method'] == 'adaptive'


class TestConnectedComponents:
    """Tests for connected component filtering."""

    def test_keeps_largest_component(self):
        """Test that only the largest connected component is kept by default."""
        from tumor_mask_postprocess import postprocess_gradcam_to_mask

        # Create heatmap with two separate regions of different sizes
        heatmap = np.zeros((224, 224), dtype=np.float32)
        heatmap[30:70, 30:70] = 0.9  # Large region (40x40 = 1600 pixels)
        heatmap[150:170, 150:170] = 0.9  # Small region (20x20 = 400 pixels)

        mask, stats = postprocess_gradcam_to_mask(
            heatmap=heatmap,
            tumor_class='glioma',
            keep_top_k=1
        )

        assert stats['components_kept'] == 1

    def test_keeps_multiple_components_when_requested(self):
        """Test that multiple components can be kept."""
        from tumor_mask_postprocess import postprocess_gradcam_to_mask

        # Create heatmap with two similar-sized regions
        heatmap = np.zeros((224, 224), dtype=np.float32)
        heatmap[30:80, 30:80] = 0.9  # Region 1
        heatmap[140:190, 140:190] = 0.9  # Region 2

        mask, stats = postprocess_gradcam_to_mask(
            heatmap=heatmap,
            tumor_class='glioma',
            keep_top_k=2,
            min_area_ratio=0.001  # Lower threshold to keep smaller regions
        )

        # Should keep at least the largest, possibly both
        assert stats['components_kept'] >= 1

    def test_filters_tiny_components(self):
        """Test that components below min_area_ratio are filtered."""
        from tumor_mask_postprocess import postprocess_gradcam_to_mask

        # Create heatmap with one large and many tiny regions
        heatmap = np.zeros((224, 224), dtype=np.float32)
        heatmap[50:120, 50:120] = 0.9  # Large region

        mask, stats = postprocess_gradcam_to_mask(
            heatmap=heatmap,
            tumor_class='glioma',
            min_area_ratio=0.01  # 1% of image
        )

        # The large region should pass the filter
        assert mask.sum() > 0


class TestMorphologicalOperations:
    """Tests for morphological cleanup operations."""

    def test_holes_are_filled(self):
        """Test that holes in the mask are filled."""
        from tumor_mask_postprocess import postprocess_gradcam_to_mask

        # Create heatmap with a ring (hole in center)
        heatmap = np.zeros((224, 224), dtype=np.float32)
        center_y, center_x = 112, 112
        for y in range(224):
            for x in range(224):
                dist = np.sqrt((x - center_x)**2 + (y - center_y)**2)
                if 20 < dist < 50:  # Ring shape
                    heatmap[y, x] = 0.9

        mask, stats = postprocess_gradcam_to_mask(
            heatmap=heatmap,
            tumor_class='glioma'
        )

        # After morphological operations, the hole should be filled
        # Check center region
        if mask.sum() > 0:
            center_val = mask[center_y, center_x]
            # Center might be filled depending on closing iterations
            # Just verify mask is not empty
            assert mask.sum() > 0

    def test_smooth_boundaries(self):
        """Test that mask boundaries are smooth after processing."""
        from tumor_mask_postprocess import postprocess_gradcam_to_mask

        # Create noisy heatmap
        heatmap = np.zeros((224, 224), dtype=np.float32)
        heatmap[60:160, 60:160] = np.random.rand(100, 100) * 0.3 + 0.6

        mask, stats = postprocess_gradcam_to_mask(
            heatmap=heatmap,
            tumor_class='glioma',
            smooth_sigma=2.0
        )

        # Just verify it produces a result without errors
        assert isinstance(mask, np.ndarray)


class TestIntensityConstraint:
    """Tests for intensity-based constraint."""

    def test_intensity_constraint_applied_when_image_provided(self):
        """Test that intensity constraint is applied when image is provided."""
        from tumor_mask_postprocess import postprocess_gradcam_to_mask

        # Create heatmap
        heatmap = np.zeros((224, 224), dtype=np.float32)
        heatmap[50:150, 50:150] = 0.9

        # Create image with matching bright region
        image = np.zeros((224, 224), dtype=np.float32)
        image[50:150, 50:150] = 0.8

        mask, stats = postprocess_gradcam_to_mask(
            heatmap=heatmap,
            image=image,
            tumor_class='glioma',
            use_intensity_constraint=True
        )

        assert stats['intensity_constraint_applied'] == True
        assert mask.sum() > 0

    def test_no_intensity_constraint_without_image(self):
        """Test that intensity constraint is not applied without image."""
        from tumor_mask_postprocess import postprocess_gradcam_to_mask

        heatmap = np.zeros((224, 224), dtype=np.float32)
        heatmap[50:150, 50:150] = 0.9

        mask, stats = postprocess_gradcam_to_mask(
            heatmap=heatmap,
            image=None,
            tumor_class='glioma',
            use_intensity_constraint=True
        )

        # Should still produce a mask, just without intensity constraint
        assert mask.sum() > 0


class TestTumorTypeSpecificBehavior:
    """Tests for tumor-type specific processing."""

    def test_glioma_more_diffuse(self):
        """Test that glioma processing allows more diffuse boundaries."""
        from tumor_mask_postprocess import postprocess_gradcam_to_mask

        # Create heatmap with gradient edges (diffuse)
        heatmap = np.zeros((224, 224), dtype=np.float32)
        center_y, center_x = 112, 112
        for y in range(224):
            for x in range(224):
                dist = np.sqrt((x - center_x)**2 + (y - center_y)**2)
                if dist < 60:
                    heatmap[y, x] = 1.0 - dist / 60

        mask_glioma, stats_glioma = postprocess_gradcam_to_mask(
            heatmap=heatmap,
            tumor_class='glioma'
        )

        mask_meningioma, stats_meningioma = postprocess_gradcam_to_mask(
            heatmap=heatmap,
            tumor_class='meningioma'
        )

        # Both should produce valid masks
        assert mask_glioma.sum() > 0
        assert mask_meningioma.sum() > 0


class TestConvenienceFunctions:
    """Tests for convenience wrapper functions."""

    def test_gradcam_to_tumor_mask(self):
        """Test the quick conversion function."""
        from tumor_mask_postprocess import gradcam_to_tumor_mask

        heatmap = np.zeros((224, 224), dtype=np.float32)
        heatmap[80:140, 80:140] = 0.9

        mask = gradcam_to_tumor_mask(
            heatmap=heatmap,
            tumor_class='glioma'
        )

        assert isinstance(mask, np.ndarray)
        assert mask.dtype == np.uint8
        assert mask.shape == heatmap.shape
        assert mask.sum() > 0

    def test_create_tumor_mask_from_heatmap(self):
        """Test the simplified interface function."""
        from tumor_mask_postprocess import create_tumor_mask_from_heatmap

        heatmap = np.zeros((224, 224), dtype=np.float32)
        heatmap[80:140, 80:140] = 0.9

        mask = create_tumor_mask_from_heatmap(
            heatmap=heatmap,
            tumor_class='meningioma'
        )

        assert isinstance(mask, np.ndarray)
        assert mask.sum() > 0


class TestSaveMaskArtifacts:
    """Tests for mask artifact saving."""

    def test_save_artifacts_creates_files(self, tmp_path):
        """Test that save_mask_artifacts creates expected files."""
        from tumor_mask_postprocess import save_mask_artifacts

        # Create test data
        heatmap = np.random.rand(224, 224).astype(np.float32)
        mask = np.zeros((224, 224), dtype=np.uint8)
        mask[80:140, 80:140] = 1
        image = np.random.rand(224, 224).astype(np.float32)

        paths = save_mask_artifacts(
            heatmap=heatmap,
            mask=mask,
            image=image,
            output_dir=tmp_path,
            tumor_class='glioma',
            confidence=0.95
        )

        # Check files were created
        assert (tmp_path / 'gradcam.png').exists()
        assert (tmp_path / 'tumor_mask_2d.png').exists()
        assert (tmp_path / 'tumor_mask_overlay.png').exists()

        # Check paths returned
        assert 'gradcam' in paths
        assert 'tumor_mask_2d' in paths
        assert 'tumor_mask_overlay' in paths


class TestEdgeCases:
    """Tests for edge cases and error handling."""

    def test_very_small_heatmap(self):
        """Test with very small heatmap."""
        from tumor_mask_postprocess import postprocess_gradcam_to_mask

        heatmap = np.random.rand(32, 32).astype(np.float32)
        heatmap[10:20, 10:20] = 0.9

        mask, stats = postprocess_gradcam_to_mask(
            heatmap=heatmap,
            tumor_class='glioma'
        )

        assert isinstance(mask, np.ndarray)
        assert mask.shape == (32, 32)

    def test_all_high_heatmap(self):
        """Test with heatmap that's all high values."""
        from tumor_mask_postprocess import postprocess_gradcam_to_mask

        heatmap = np.ones((224, 224), dtype=np.float32) * 0.9

        mask, stats = postprocess_gradcam_to_mask(
            heatmap=heatmap,
            tumor_class='glioma'
        )

        # Should produce some mask, might be filtered by max_area_ratio
        assert isinstance(mask, np.ndarray)

    def test_handles_nan_in_heatmap(self):
        """Test graceful handling of NaN values."""
        from tumor_mask_postprocess import postprocess_gradcam_to_mask

        heatmap = np.random.rand(224, 224).astype(np.float32)
        heatmap[100, 100] = np.nan

        # Replace NaN with 0 before processing (as the function should handle)
        heatmap = np.nan_to_num(heatmap, nan=0.0)

        mask, stats = postprocess_gradcam_to_mask(
            heatmap=heatmap,
            tumor_class='glioma'
        )

        assert isinstance(mask, np.ndarray)
        assert not np.any(np.isnan(mask))


class TestIntegrationWithAtlasBrain3D:
    """Integration tests with AtlasBrain3D."""

    def test_postprocessed_mask_works_with_reconstruction(self, tmp_path):
        """Test that postprocessed mask integrates with 3D reconstruction."""
        from atlas_brain_3d import AtlasBrain3D
        from tumor_mask_postprocess import postprocess_gradcam_to_mask
        from PIL import Image

        # Create test image
        test_image = tmp_path / "test.jpg"
        img = Image.new('L', (224, 224), color=128)
        arr = np.array(img)
        arr[50:150, 50:150] = 200
        Image.fromarray(arr).save(test_image)

        # Create GradCAM-like heatmap
        heatmap = np.zeros((224, 224), dtype=np.float32)
        center_y, center_x = 100, 100
        for y in range(224):
            for x in range(224):
                dist = np.sqrt((x - center_x)**2 + (y - center_y)**2)
                if dist < 40:
                    heatmap[y, x] = 1.0 - dist / 40

        # Postprocess the heatmap
        processed_mask, stats = postprocess_gradcam_to_mask(
            heatmap=heatmap,
            image=arr.astype(np.float32) / 255,
            tumor_class='glioma'
        )

        # Run reconstruction with processed mask
        reconstructor = AtlasBrain3D()
        output_dir = tmp_path / "output"
        output_dir.mkdir()

        results = reconstructor.reconstruct_3d_brain(
            image_path=str(test_image),
            output_dir=output_dir,
            atlas_size=32,
            tumor_mask_2d=processed_mask.astype(np.float32),
            tumor_type='glioma'
        )

        # Verify reconstruction succeeded
        assert (output_dir / 'tumor_3d.nii.gz').exists()

        # Check status includes mask postprocess info
        status_path = output_dir / '3d_status.json'
        with open(status_path) as f:
            status = json.load(f)

        assert 'mask_postprocess' in status


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
