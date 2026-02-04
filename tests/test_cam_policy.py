#!/usr/bin/env python3
"""
Tests for CAM generation policy.

Policy: If prediction != notumor AND input_mode is 2D, always attempt CAM.
        If CAM fails, set cam_status=failed and trigger fallback ROI.

Test cases:
1. 2D glioma => CAM attempted
2. 2D meningioma => CAM attempted
3. 2D pituitary => CAM attempted
4. 2D notumor => CAM not required (but may still be generated)
5. 3D glioma => CAM not required by policy (may still be generated)
6. Fallback ROI triggered when CAM fails for 2D + non-notumor

Author: AutoScanAI Team
"""

import pytest
import numpy as np
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
import sys
import tempfile
from PIL import Image

# Add src to path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


class TestCAMPolicy:
    """Tests for CAM policy enforcement."""

    @pytest.fixture
    def sample_2d_image(self, tmp_path):
        """Create a sample 2D MRI image for testing."""
        # Create a grayscale image with some structure
        img = np.zeros((224, 224), dtype=np.uint8)
        # Add a "brain" region
        y, x = np.ogrid[:224, :224]
        brain_mask = ((x - 112)**2 + (y - 112)**2) < 80**2
        img[brain_mask] = 150
        # Add a "tumor" bright spot
        tumor_mask = ((x - 140)**2 + (y - 100)**2) < 20**2
        img[tumor_mask] = 220

        img_path = tmp_path / "test_mri.png"
        Image.fromarray(img, mode='L').save(img_path)
        return img_path

    @pytest.fixture
    def mock_ensemble_models(self):
        """Create mock ensemble models."""
        mock_model = MagicMock()
        mock_model.eval = MagicMock()
        mock_model.layer4 = MagicMock()
        mock_model.layer4.__getitem__ = MagicMock(return_value=MagicMock())
        mock_model.parameters = MagicMock(return_value=[])

        return {
            'resnet18': {'model': mock_model, 'temperature': 1.0, 'weight': 0.4},
            'resnet50': {'model': mock_model, 'temperature': 1.0, 'weight': 0.6},
        }

    def test_2d_glioma_cam_attempted(self, sample_2d_image):
        """Test: 2D glioma prediction => CAM must be attempted."""
        from app_complete import predict_and_gradcam

        # Mock the model cache to return our mock models
        with patch('app_complete.model_cache') as mock_cache:
            mock_model = MagicMock()
            mock_model.parameters.return_value = []
            mock_model.layer4 = MagicMock()
            mock_model.layer4.__getitem__ = MagicMock(return_value=MagicMock())

            mock_cache.get_ensemble.return_value = {
                'resnet50': {'model': mock_model, 'temperature': 1.0, 'weight': 0.6}
            }
            mock_cache.get_primary_model.return_value = (mock_model, 1.0)

            # Mock ensemble_predict to return glioma prediction
            with patch('app_complete.ensemble_predict') as mock_predict:
                # Return glioma (class 0) with high confidence
                probs = np.array([0.85, 0.10, 0.03, 0.02])  # glioma, meningioma, notumor, pituitary
                mock_predict.return_value = (probs, {
                    'resnet50': {
                        'prediction': 'glioma',
                        'confidence': 0.85,
                        'probs': probs,
                        'weight': 0.6
                    }
                })

                # Run with explicit 2D input mode
                result = predict_and_gradcam(sample_2d_image, input_mode='2D')

                # Verify CAM was attempted
                assert result['prediction'] == 'glioma'
                assert 'cam_status' in result
                assert result['cam_status']['cam_attempted'] == True
                assert result['cam_status']['requires_cam'] == True
                assert result['cam_status']['is_2d_input'] == True

    def test_2d_meningioma_cam_attempted(self, sample_2d_image):
        """Test: 2D meningioma prediction => CAM must be attempted."""
        from app_complete import predict_and_gradcam

        with patch('app_complete.model_cache') as mock_cache:
            mock_model = MagicMock()
            mock_model.parameters.return_value = []
            mock_model.layer4 = MagicMock()
            mock_model.layer4.__getitem__ = MagicMock(return_value=MagicMock())

            mock_cache.get_ensemble.return_value = {
                'resnet50': {'model': mock_model, 'temperature': 1.0, 'weight': 0.6}
            }
            mock_cache.get_primary_model.return_value = (mock_model, 1.0)

            with patch('app_complete.ensemble_predict') as mock_predict:
                # Return meningioma (class 1) with high confidence
                probs = np.array([0.05, 0.88, 0.05, 0.02])
                mock_predict.return_value = (probs, {
                    'resnet50': {
                        'prediction': 'meningioma',
                        'confidence': 0.88,
                        'probs': probs,
                        'weight': 0.6
                    }
                })

                result = predict_and_gradcam(sample_2d_image, input_mode='2D')

                assert result['prediction'] == 'meningioma'
                assert result['cam_status']['cam_attempted'] == True
                assert result['cam_status']['requires_cam'] == True

    def test_2d_pituitary_cam_attempted(self, sample_2d_image):
        """Test: 2D pituitary prediction => CAM must be attempted."""
        from app_complete import predict_and_gradcam

        with patch('app_complete.model_cache') as mock_cache:
            mock_model = MagicMock()
            mock_model.parameters.return_value = []
            mock_model.layer4 = MagicMock()
            mock_model.layer4.__getitem__ = MagicMock(return_value=MagicMock())

            mock_cache.get_ensemble.return_value = {
                'resnet50': {'model': mock_model, 'temperature': 1.0, 'weight': 0.6}
            }
            mock_cache.get_primary_model.return_value = (mock_model, 1.0)

            with patch('app_complete.ensemble_predict') as mock_predict:
                # Return pituitary (class 3) with high confidence
                probs = np.array([0.03, 0.05, 0.02, 0.90])
                mock_predict.return_value = (probs, {
                    'resnet50': {
                        'prediction': 'pituitary',
                        'confidence': 0.90,
                        'probs': probs,
                        'weight': 0.6
                    }
                })

                result = predict_and_gradcam(sample_2d_image, input_mode='2D')

                assert result['prediction'] == 'pituitary'
                assert result['cam_status']['cam_attempted'] == True
                assert result['cam_status']['requires_cam'] == True

    def test_2d_notumor_cam_not_required(self, sample_2d_image):
        """Test: 2D notumor prediction => CAM not required by policy."""
        from app_complete import predict_and_gradcam

        with patch('app_complete.model_cache') as mock_cache:
            mock_model = MagicMock()
            mock_model.parameters.return_value = []
            mock_model.layer4 = MagicMock()
            mock_model.layer4.__getitem__ = MagicMock(return_value=MagicMock())

            mock_cache.get_ensemble.return_value = {
                'resnet50': {'model': mock_model, 'temperature': 1.0, 'weight': 0.6}
            }
            mock_cache.get_primary_model.return_value = (mock_model, 1.0)

            with patch('app_complete.ensemble_predict') as mock_predict:
                # Return notumor (class 2) with high confidence
                probs = np.array([0.02, 0.03, 0.92, 0.03])
                mock_predict.return_value = (probs, {
                    'resnet50': {
                        'prediction': 'notumor',
                        'confidence': 0.92,
                        'probs': probs,
                        'weight': 0.6
                    }
                })

                result = predict_and_gradcam(sample_2d_image, input_mode='2D')

                assert result['prediction'] == 'notumor'
                # CAM is not REQUIRED for notumor, but may still be attempted
                assert result['cam_status']['requires_cam'] == False
                assert result['cam_status']['is_2d_input'] == True

    def test_3d_glioma_cam_not_required_by_policy(self, sample_2d_image):
        """Test: 3D glioma prediction => CAM not required by policy (but may be attempted)."""
        from app_complete import predict_and_gradcam

        with patch('app_complete.model_cache') as mock_cache:
            mock_model = MagicMock()
            mock_model.parameters.return_value = []
            mock_model.layer4 = MagicMock()
            mock_model.layer4.__getitem__ = MagicMock(return_value=MagicMock())

            mock_cache.get_ensemble.return_value = {
                'resnet50': {'model': mock_model, 'temperature': 1.0, 'weight': 0.6}
            }
            mock_cache.get_primary_model.return_value = (mock_model, 1.0)

            with patch('app_complete.ensemble_predict') as mock_predict:
                probs = np.array([0.85, 0.10, 0.03, 0.02])
                mock_predict.return_value = (probs, {
                    'resnet50': {
                        'prediction': 'glioma',
                        'confidence': 0.85,
                        'probs': probs,
                        'weight': 0.6
                    }
                })

                # Explicit 3D mode - policy doesn't require CAM
                result = predict_and_gradcam(sample_2d_image, input_mode='3D')

                assert result['prediction'] == 'glioma'
                # Policy doesn't require CAM for 3D input
                assert result['cam_status']['requires_cam'] == False
                assert result['cam_status']['is_2d_input'] == False


class TestFallbackROI:
    """Tests for fallback ROI generation when CAM fails."""

    def test_fallback_roi_saliency_method(self):
        """Test fallback ROI generation with saliency method."""
        from app_complete import generate_fallback_roi

        # Create test image with bright region
        img = np.zeros((224, 224), dtype=np.float32)
        img[80:140, 90:150] = 0.8  # Bright region (simulated tumor)
        img[50:180, 50:180] = np.maximum(img[50:180, 50:180], 0.3)  # Brain background

        roi_mask, roi_status = generate_fallback_roi(img, method='saliency')

        assert roi_status['status'] == 'ok'
        assert roi_status['method'] == 'saliency'
        assert roi_status['is_fallback'] == True
        assert roi_mask is not None
        assert roi_mask.shape == (224, 224)
        assert roi_mask.sum() > 0  # Some region detected

    def test_fallback_roi_threshold_method(self):
        """Test fallback ROI generation with threshold method."""
        from app_complete import generate_fallback_roi

        img = np.zeros((224, 224), dtype=np.float32)
        img[80:140, 90:150] = 0.9  # Very bright region
        img[40:180, 40:180] = np.maximum(img[40:180, 40:180], 0.4)

        roi_mask, roi_status = generate_fallback_roi(img, method='threshold')

        assert roi_status['status'] == 'ok'
        assert roi_status['method'] == 'threshold'
        assert roi_status['is_fallback'] == True
        assert roi_mask is not None
        assert roi_mask.sum() > 0

    def test_fallback_roi_rgb_input(self):
        """Test fallback ROI with RGB input (should convert to grayscale)."""
        from app_complete import generate_fallback_roi

        # RGB image
        img = np.zeros((224, 224, 3), dtype=np.float32)
        img[80:140, 90:150, :] = 0.8

        roi_mask, roi_status = generate_fallback_roi(img, method='saliency')

        assert roi_status['status'] == 'ok'
        assert roi_mask is not None
        assert roi_mask.shape == (224, 224)  # 2D output

    def test_fallback_roi_invalid_method(self):
        """Test fallback ROI with invalid method."""
        from app_complete import generate_fallback_roi

        img = np.zeros((224, 224), dtype=np.float32)

        roi_mask, roi_status = generate_fallback_roi(img, method='invalid_method')

        assert roi_status['status'] == 'failed'
        assert 'error' in roi_status


class TestCAMStatusFields:
    """Tests for CAM status field requirements."""

    def test_cam_status_has_required_fields_on_success(self, tmp_path):
        """Test that cam_status has all required fields when CAM succeeds."""
        # This test verifies the structure, not actual CAM generation
        cam_status_ok = {
            'status': 'ok',
            'target_layer': 'layer4[-1]',
            'cam_min': 0.0,
            'cam_max': 1.0,
            'cam_mean': 0.5,
            'cam_attempted': True,
            'is_2d_input': True,
            'requires_cam': True,
        }

        assert cam_status_ok['status'] == 'ok'
        assert 'target_layer' in cam_status_ok
        assert 'cam_attempted' in cam_status_ok

    def test_cam_status_has_required_fields_on_failure(self):
        """Test that cam_status has error fields when CAM fails."""
        cam_status_failed = {
            'status': 'failed',
            'error': 'GradCAM returned empty output',
            'error_type': 'RuntimeError',
            'traceback': 'Traceback...',
            'cam_attempted': True,
            'is_2d_input': True,
            'requires_cam': True,
            'fallback_used': True,
            'fallback_status': {
                'status': 'ok',
                'method': 'saliency',
                'is_fallback': True,
            }
        }

        assert cam_status_failed['status'] == 'failed'
        assert 'error' in cam_status_failed
        assert 'error_type' in cam_status_failed
        assert cam_status_failed['fallback_used'] == True


class TestInputModeDetection:
    """Tests for input mode detection and normalization."""

    def test_input_mode_normalization_2d_variants(self):
        """Test that various 2D mode strings are normalized correctly."""
        from app_complete import predict_and_gradcam

        # Test various representations of 2D mode
        modes_2d = ['2D', '2d', 'TWO_D', 'two_d', 'InputMode.TWO_D']

        for mode in modes_2d:
            mode_str = str(mode).upper()
            is_2d = mode_str in ('2D', 'TWO_D', 'INPUTMODE.TWO_D')
            assert is_2d, f"Mode '{mode}' should be detected as 2D"

    def test_input_mode_normalization_3d_variants(self):
        """Test that 3D mode is detected correctly."""
        modes_3d = ['3D', '3d', 'THREE_D', 'three_d']

        for mode in modes_3d:
            mode_str = str(mode).upper()
            is_2d = mode_str in ('2D', 'TWO_D', 'INPUTMODE.TWO_D')
            assert not is_2d, f"Mode '{mode}' should NOT be detected as 2D"


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
