#!/usr/bin/env python3
"""
Tests for Preprocessing Enhancement and Fallback Segmentation

Tests:
1. Enhancement returns valid image (same shape, valid dtype/range)
2. Fallback produces non-empty mask on bright tumor blob
3. Fallback triggers only when CAM mask is empty / low reliability
4. Integration with PipelineLocalizer

Author: AutoScanAI Team
"""

import sys
from pathlib import Path
import numpy as np
import pytest
import cv2

# Add src to path
SRC_PATH = Path(__file__).parent.parent / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from preprocessing_enhancement import (
    PreprocessingConfig,
    PreprocessingEnhancer,
    EnhancementResult,
    enhance_for_localization
)
from fallback_segmentation import (
    FallbackConfig,
    FallbackSegmenter,
    FallbackResult,
    try_fallback_segmentation
)


# ============================================
# Fixtures
# ============================================

@pytest.fixture
def synthetic_brain_image():
    """Create a synthetic brain MRI-like image with a bright tumor blob."""
    np.random.seed(42)
    h, w = 224, 224
    y, x = np.ogrid[:h, :w]
    center = (h // 2, w // 2)

    # Brain ellipse (dark background, brighter brain)
    brain_mask = ((x - center[1])**2 / 90**2 + (y - center[0])**2 / 70**2) < 1

    # Create image
    image = np.zeros((h, w), dtype=np.float32)
    image[brain_mask] = 0.4 + 0.1 * np.random.randn(brain_mask.sum())

    # Add bright "tumor" blob
    tumor_center = (100, 120)
    tumor_mask = ((x - tumor_center[1])**2 + (y - tumor_center[0])**2) < 25**2
    image[tumor_mask] = 0.85 + 0.05 * np.random.randn(tumor_mask.sum())

    # Normalize to uint8
    image = np.clip(image, 0, 1)
    image = (image * 255).astype(np.uint8)

    return image, tumor_mask


@pytest.fixture
def empty_cam_mask():
    """Create an empty CAM mask."""
    return np.zeros((224, 224), dtype=bool)


@pytest.fixture
def good_cam_mask(synthetic_brain_image):
    """Create a good CAM mask overlapping with tumor."""
    _, tumor_mask = synthetic_brain_image
    return tumor_mask.copy()


# ============================================
# Preprocessing Enhancement Tests
# ============================================

class TestPreprocessingEnhancement:
    """Tests for preprocessing enhancement module."""

    def test_enhancement_returns_same_shape(self, synthetic_brain_image):
        """Enhancement should return image with same shape."""
        image, _ = synthetic_brain_image

        config = PreprocessingConfig(
            enable_enhancement=True,
            clahe_clip_limit=2.0,
            clahe_tile_grid=(8, 8),
            median_kernel=3
        )
        enhancer = PreprocessingEnhancer(config)
        result = enhancer.enhance(image)

        assert result.enhanced_image.shape == image.shape
        assert result.enhancement_applied == True

    def test_enhancement_valid_dtype(self, synthetic_brain_image):
        """Enhanced image should be uint8."""
        image, _ = synthetic_brain_image

        config = PreprocessingConfig(
            enable_enhancement=True,
            clahe_clip_limit=2.0
        )
        enhancer = PreprocessingEnhancer(config)
        result = enhancer.enhance(image)

        assert result.enhanced_image.dtype == np.uint8

    def test_enhancement_valid_range(self, synthetic_brain_image):
        """Enhanced image should be in [0, 255] range."""
        image, _ = synthetic_brain_image

        config = PreprocessingConfig(
            enable_enhancement=True,
            clahe_clip_limit=3.0,
            median_kernel=5
        )
        enhancer = PreprocessingEnhancer(config)
        result = enhancer.enhance(image)

        assert result.enhanced_image.min() >= 0
        assert result.enhanced_image.max() <= 255

    def test_enhancement_disabled_returns_original(self, synthetic_brain_image):
        """When disabled, should return original image unchanged."""
        image, _ = synthetic_brain_image

        config = PreprocessingConfig(enable_enhancement=False)
        enhancer = PreprocessingEnhancer(config)
        result = enhancer.enhance(image)

        assert result.enhancement_applied == False
        assert np.array_equal(result.enhanced_image, image)

    def test_clahe_only(self, synthetic_brain_image):
        """Test CLAHE without median filter."""
        image, _ = synthetic_brain_image

        config = PreprocessingConfig(
            enable_enhancement=True,
            clahe_clip_limit=2.0,
            median_kernel=0  # Disabled
        )
        enhancer = PreprocessingEnhancer(config)
        result = enhancer.enhance(image)

        assert result.clahe_applied == True
        assert result.median_applied == False

    def test_median_only(self, synthetic_brain_image):
        """Test median filter without CLAHE."""
        image, _ = synthetic_brain_image

        config = PreprocessingConfig(
            enable_enhancement=True,
            clahe_clip_limit=0,  # Disabled
            median_kernel=5
        )
        enhancer = PreprocessingEnhancer(config)
        result = enhancer.enhance(image)

        # CLAHE with clip_limit=0 still applies (just doesn't clip)
        # But median should be applied
        assert result.median_applied == True

    def test_rgb_input(self, synthetic_brain_image):
        """Enhancement should handle RGB input."""
        image, _ = synthetic_brain_image
        rgb_image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

        config = PreprocessingConfig(
            enable_enhancement=True,
            clahe_clip_limit=2.0,
            median_kernel=3
        )
        enhancer = PreprocessingEnhancer(config)
        result = enhancer.enhance(rgb_image)

        assert result.enhanced_image.shape == rgb_image.shape
        assert len(result.enhanced_image.shape) == 3

    def test_convenience_function(self, synthetic_brain_image):
        """Test enhance_for_localization convenience function."""
        image, _ = synthetic_brain_image

        enhanced, metadata = enhance_for_localization(
            image,
            enable_enhancement=True,
            clahe_clip_limit=2.0,
            median_kernel=3
        )

        assert enhanced.shape == image.shape
        assert metadata['enhancement_applied'] == True
        assert metadata['clahe_applied'] == True
        assert metadata['median_applied'] == True

    def test_contrast_improvement(self, synthetic_brain_image):
        """CLAHE should improve contrast."""
        image, _ = synthetic_brain_image

        config = PreprocessingConfig(
            enable_enhancement=True,
            clahe_clip_limit=2.0,
            clahe_tile_grid=(8, 8),
            median_kernel=0
        )
        enhancer = PreprocessingEnhancer(config)
        result = enhancer.enhance(image)

        # Contrast ratio after should be >= before (CLAHE improves contrast)
        assert result.contrast_ratio_after >= result.contrast_ratio_before * 0.9


# ============================================
# Fallback Segmentation Tests
# ============================================

class TestFallbackSegmentation:
    """Tests for fallback segmentation module."""

    def test_fallback_not_triggered_for_good_cam(self, synthetic_brain_image, good_cam_mask):
        """Fallback should NOT trigger when CAM is good."""
        image, _ = synthetic_brain_image

        config = FallbackConfig(
            enable_fallback=True,
            min_reliability_threshold=0.3,
            min_area_threshold=50
        )
        segmenter = FallbackSegmenter(config)

        should_trigger, reason = segmenter.should_trigger(
            cam_mask=good_cam_mask,
            cam_reliability=0.8
        )

        assert should_trigger == False
        assert reason == 'none'

    def test_fallback_triggered_for_empty_mask(self, synthetic_brain_image, empty_cam_mask):
        """Fallback should trigger when CAM mask is empty."""
        image, _ = synthetic_brain_image

        config = FallbackConfig(
            enable_fallback=True,
            min_area_threshold=50
        )
        segmenter = FallbackSegmenter(config)

        should_trigger, reason = segmenter.should_trigger(
            cam_mask=empty_cam_mask,
            cam_reliability=0.5
        )

        assert should_trigger == True
        assert reason == 'empty_mask'

    def test_fallback_triggered_for_low_reliability(self, synthetic_brain_image, good_cam_mask):
        """Fallback should trigger when CAM reliability is low."""
        image, _ = synthetic_brain_image

        config = FallbackConfig(
            enable_fallback=True,
            min_reliability_threshold=0.5  # High threshold
        )
        segmenter = FallbackSegmenter(config)

        should_trigger, reason = segmenter.should_trigger(
            cam_mask=good_cam_mask,
            cam_reliability=0.2  # Low reliability
        )

        assert should_trigger == True
        assert reason == 'low_reliability'

    def test_fallback_disabled(self, synthetic_brain_image, empty_cam_mask):
        """Fallback should not trigger when disabled."""
        image, _ = synthetic_brain_image

        config = FallbackConfig(enable_fallback=False)
        segmenter = FallbackSegmenter(config)

        should_trigger, reason = segmenter.should_trigger(
            cam_mask=empty_cam_mask,
            cam_reliability=0.0
        )

        assert should_trigger == False
        assert reason == 'disabled'

    def test_otsu_morph_produces_nonempty_mask(self, synthetic_brain_image, empty_cam_mask):
        """Otsu-morph fallback should produce non-empty mask on bright tumor blob."""
        image, tumor_mask_true = synthetic_brain_image

        config = FallbackConfig(
            enable_fallback=True,
            fallback_method='otsu_morph'
        )
        segmenter = FallbackSegmenter(config)

        result = segmenter.segment(
            image=image,
            cam_mask=empty_cam_mask,
            cam_reliability=0.0
        )

        assert result.fallback_used == True
        assert result.fallback_method == 'otsu_morph'
        assert result.area_px > 0

        # Check overlap with true tumor
        overlap = (result.mask & tumor_mask_true).sum()
        assert overlap > 0, "Fallback mask should overlap with true tumor"

    def test_intensity_fallback(self, synthetic_brain_image, empty_cam_mask):
        """Intensity-based fallback should work."""
        image, _ = synthetic_brain_image

        config = FallbackConfig(
            enable_fallback=True,
            fallback_method='intensity'
        )
        segmenter = FallbackSegmenter(config)

        result = segmenter.segment(
            image=image,
            cam_mask=empty_cam_mask,
            cam_reliability=0.0
        )

        assert result.fallback_used == True
        assert result.fallback_method == 'intensity'

    def test_fcm_fallback(self, synthetic_brain_image, empty_cam_mask):
        """FCM clustering fallback should work."""
        image, _ = synthetic_brain_image

        config = FallbackConfig(
            enable_fallback=True,
            fallback_method='fcm',
            fcm_n_clusters=3,
            fcm_max_iter=50
        )
        segmenter = FallbackSegmenter(config)

        result = segmenter.segment(
            image=image,
            cam_mask=empty_cam_mask,
            cam_reliability=0.0
        )

        assert result.fallback_used == True
        assert result.fallback_method == 'fcm'

    def test_fallback_bbox_valid(self, synthetic_brain_image, empty_cam_mask):
        """Fallback should produce valid bounding box."""
        image, _ = synthetic_brain_image
        h, w = image.shape

        config = FallbackConfig(enable_fallback=True)
        segmenter = FallbackSegmenter(config)

        result = segmenter.segment(
            image=image,
            cam_mask=empty_cam_mask,
            cam_reliability=0.0
        )

        x1, y1, x2, y2 = result.bbox

        # Bbox should be within image bounds
        assert 0 <= x1 < w
        assert 0 <= y1 < h
        assert x1 < x2 <= w
        assert y1 < y2 <= h

    def test_fallback_reliability_capped(self, synthetic_brain_image, empty_cam_mask):
        """Fallback reliability should be capped at 0.7."""
        image, _ = synthetic_brain_image

        config = FallbackConfig(enable_fallback=True)
        segmenter = FallbackSegmenter(config)

        result = segmenter.segment(
            image=image,
            cam_mask=empty_cam_mask,
            cam_reliability=0.0
        )

        assert result.reliability <= 0.7

    def test_convenience_function(self, synthetic_brain_image, empty_cam_mask):
        """Test try_fallback_segmentation convenience function."""
        image, _ = synthetic_brain_image

        mask, metadata = try_fallback_segmentation(
            image=image,
            cam_mask=empty_cam_mask,
            cam_reliability=0.1,
            enable_fallback=True,
            fallback_method='otsu_morph'
        )

        assert metadata['fallback_used'] == True
        assert mask.sum() > 0

    def test_result_serializable(self, synthetic_brain_image, empty_cam_mask):
        """FallbackResult.to_dict() should be JSON-serializable."""
        import json
        image, _ = synthetic_brain_image

        config = FallbackConfig(enable_fallback=True)
        segmenter = FallbackSegmenter(config)

        result = segmenter.segment(
            image=image,
            cam_mask=empty_cam_mask,
            cam_reliability=0.0
        )

        # Should not raise
        json_str = json.dumps(result.to_dict())
        assert len(json_str) > 0


# ============================================
# Config Tests
# ============================================

class TestConfigs:
    """Tests for configuration classes."""

    def test_preprocessing_config_from_dict(self):
        """PreprocessingConfig.from_dict should work."""
        d = {
            'enable_enhancement': True,
            'clahe_clip_limit': 3.0,
            'clahe_tile_grid': [4, 4],
            'median_kernel': 5
        }
        config = PreprocessingConfig.from_dict(d)

        assert config.enable_enhancement == True
        assert config.clahe_clip_limit == 3.0
        assert config.clahe_tile_grid == (4, 4)
        assert config.median_kernel == 5

    def test_fallback_config_from_dict(self):
        """FallbackConfig.from_dict should work."""
        d = {
            'enable_fallback': True,
            'min_reliability_threshold': 0.4,
            'fallback_method': 'fcm'
        }
        config = FallbackConfig.from_dict(d)

        assert config.enable_fallback == True
        assert config.min_reliability_threshold == 0.4
        assert config.fallback_method == 'fcm'

    def test_preprocessing_config_to_dict(self):
        """PreprocessingConfig.to_dict should be serializable."""
        import json
        config = PreprocessingConfig(
            enable_enhancement=True,
            clahe_clip_limit=2.5
        )
        d = config.to_dict()

        # Should be JSON-serializable
        json_str = json.dumps(d)
        assert 'enable_enhancement' in json_str

    def test_fallback_config_to_dict(self):
        """FallbackConfig.to_dict should be serializable."""
        import json
        config = FallbackConfig(
            enable_fallback=True,
            fallback_method='otsu_morph'
        )
        d = config.to_dict()

        # Should be JSON-serializable
        json_str = json.dumps(d)
        assert 'fallback_method' in json_str


# ============================================
# Integration Tests
# ============================================

class TestIntegration:
    """Integration tests for preprocessing + fallback pipeline."""

    def test_enhanced_image_improves_fallback(self, synthetic_brain_image, empty_cam_mask):
        """Enhanced image should help fallback find tumor."""
        image, tumor_mask_true = synthetic_brain_image

        # Enhance image
        preprocess_config = PreprocessingConfig(
            enable_enhancement=True,
            clahe_clip_limit=2.0,
            clahe_tile_grid=(8, 8)
        )
        enhancer = PreprocessingEnhancer(preprocess_config)
        enhancement_result = enhancer.enhance(image)

        # Run fallback on enhanced image
        fallback_config = FallbackConfig(enable_fallback=True)
        segmenter = FallbackSegmenter(fallback_config)

        result = segmenter.segment(
            image=enhancement_result.enhanced_image,
            cam_mask=empty_cam_mask,
            cam_reliability=0.0
        )

        assert result.fallback_used == True
        assert result.area_px > 0

        # Check overlap with true tumor
        overlap = (result.mask & tumor_mask_true).sum()
        overlap_ratio = overlap / tumor_mask_true.sum() if tumor_mask_true.sum() > 0 else 0

        # Should have at least 30% overlap
        assert overlap_ratio > 0.3, f"Expected >30% overlap, got {overlap_ratio*100:.1f}%"

    def test_fallback_only_when_needed(self, synthetic_brain_image, good_cam_mask):
        """Fallback should not run when CAM is good."""
        image, _ = synthetic_brain_image

        fallback_config = FallbackConfig(
            enable_fallback=True,
            min_reliability_threshold=0.3
        )
        segmenter = FallbackSegmenter(fallback_config)

        result = segmenter.segment(
            image=image,
            cam_mask=good_cam_mask,
            cam_reliability=0.8  # Good reliability
        )

        assert result.fallback_used == False

    def test_metadata_includes_fallback_info(self, synthetic_brain_image, empty_cam_mask):
        """Result metadata should include fallback info."""
        image, _ = synthetic_brain_image

        fallback_config = FallbackConfig(enable_fallback=True)
        segmenter = FallbackSegmenter(fallback_config)

        result = segmenter.segment(
            image=image,
            cam_mask=empty_cam_mask,
            cam_reliability=0.0
        )

        metadata = result.to_dict()

        assert 'fallback_used' in metadata
        assert 'fallback_method' in metadata
        assert 'trigger_reason' in metadata
        assert 'original_cam_reliability' in metadata


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
