#!/usr/bin/env python3
"""
Tests for Flask endpoint explanation grounding.

Tests that:
1. With grounded=1: response includes explanation_json with structured data
2. Without grounded: response returns legacy text format
3. X-Grounded header works the same as query param
"""

import io
import json
import pytest
from unittest.mock import patch, MagicMock
from pathlib import Path


# Mock prediction results with all expected fields
MOCK_PREDICTION_RESULTS = {
    'prediction': 'glioma',
    'confidence': 0.87,
    'probabilities': {
        'glioma': 0.87,
        'meningioma': 0.08,
        'pituitary': 0.03,
        'notumor': 0.02,
    },
    'gradcam_path': '/static/outputs/test/test_gradcam.png',
    'gradcam_heatmap': None,
    'motion_detected': False,
    'entropy': 0.45,
    'triage_level': 'routine',
    'tumor_metrics': {
        'coverage_percent': 3.5,
        'estimated_volume_cm3': 15.0,
        'width_mm': 35.0,
        'height_mm': 28.0,
        'depth_mm': 30.0,
        'pixel_count': 1850,
        'centroid': (145, 128),
        'size_category': 'medium',
        'location': 'central',
    },
    'reliability': {
        'badge': 'high',
        'label': 'High Confidence',
        'color': '#28a745',
        'is_inconclusive': False,
        'guidance': None,
    },
    'needs_review': False,
}

# Mock grounded explanation results (what run_prediction_pipeline returns with grounded=True)
MOCK_GROUNDED_RESULTS = {
    **MOCK_PREDICTION_RESULTS,
    'explanation': 'AI analysis suggests glioma with 87% confidence.',
    'explanation_text': 'AI analysis suggests glioma with 87% confidence.',
    'explanation_json': {
        'summary': 'AI analysis suggests glioma with 87% confidence.',
        'model_prediction': {
            'predicted_class': 'glioma',
            'confidence': 0.87,
            'confidence_level': 'high',
            'runner_up': None,
            'who_2021_classification': 'Adult-Type Diffuse Glioma (WHO CNS5 2021)',
        },
        'quantitative_findings': {
            '2d_metrics': {
                'area_px': 1850,
                'tumor_percentage': 3.5,
                'centroid': [145.0, 128.0],
            },
            '3d_metrics': {
                'voxel_count': 14500,
                'z_extent_slices': 28,
                'volume_efficiency': 0.68,
                'volume_mm3': 15000.0,
                'volume_cm3': 15.0,
                'dimensions_mm': [35.0, 28.0, 30.0],
            },
            'shape_analysis': {
                'volume_efficiency_interpretation': 'volume efficiency 0.68 (moderately irregular shape)',
                'z_extent_interpretation': 'z-extent 28 slices (moderate depth involvement)',
            },
        },
        'image_quality': {
            'motion_detected': False,
            'noise_detected': False,
            'quality_assessment': 'Image quality adequate for diagnostic interpretation.',
        },
        'uncertainty_and_limits': {
            'confidence_concerns': 'High confidence prediction.',
            'limitations': [
                'AI research tool only',
                'requires radiologist verification',
                'molecular testing needed for WHO 2021',
            ],
            'differential_diagnoses': ['Metastasis', 'Primary CNS lymphoma'],
        },
        'suggested_next_steps': [
            'Correlation with clinical history recommended',
            'Radiologist review required for clinical use',
        ],
    },
    'facts_context': '• Pred: glioma (p=0.87)\n• 2D area: 1850 px (~3.5%), centroid: (y=128, x=145)\n• Quality: motion=False, noise=False',
    'model_info': {
        'model_name': 'MedicalLLMExplainer',
        'is_fallback': False,
        'output_format': 'json',
        'grounded': True,
    },
}

# Mock non-grounded results (legacy text format)
MOCK_TEXT_RESULTS = {
    **MOCK_PREDICTION_RESULTS,
    'explanation': '# Glioma Detected\n\nThe AI model detected a glioma tumor...',
    'explanation_text': '# Glioma Detected\n\nThe AI model detected a glioma tumor...',
    'explanation_json': None,
    'facts_context': None,
    'model_info': {
        'model_name': 'basic_template',
        'is_fallback': True,
        'output_format': 'text',
        'grounded': False,
    },
}


@pytest.fixture
def flask_app():
    """Create Flask test app."""
    # Import here to avoid import errors if Flask app has issues
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))

    from app_flask import app
    app.config['TESTING'] = True
    app.config['UPLOAD_FOLDER'] = '/tmp/test_uploads'
    app.config['OUTPUT_FOLDER'] = '/tmp/test_outputs'

    # Create test directories
    Path(app.config['UPLOAD_FOLDER']).mkdir(parents=True, exist_ok=True)
    Path(app.config['OUTPUT_FOLDER']).mkdir(parents=True, exist_ok=True)

    return app


@pytest.fixture
def client(flask_app):
    """Create Flask test client."""
    return flask_app.test_client()


@pytest.fixture
def mock_image():
    """Create a mock image file for upload."""
    # Create a simple 1x1 grayscale PNG
    import struct
    import zlib

    def create_minimal_png():
        """Create minimal valid PNG."""
        signature = b'\x89PNG\r\n\x1a\n'

        # IHDR chunk
        ihdr_data = struct.pack('>IIBBBBB', 1, 1, 8, 0, 0, 0, 0)
        ihdr_crc = zlib.crc32(b'IHDR' + ihdr_data) & 0xffffffff
        ihdr = struct.pack('>I', 13) + b'IHDR' + ihdr_data + struct.pack('>I', ihdr_crc)

        # IDAT chunk (1x1 grayscale pixel)
        raw_data = b'\x00\x80'  # filter byte + gray pixel
        compressed = zlib.compress(raw_data)
        idat_crc = zlib.crc32(b'IDAT' + compressed) & 0xffffffff
        idat = struct.pack('>I', len(compressed)) + b'IDAT' + compressed + struct.pack('>I', idat_crc)

        # IEND chunk
        iend_crc = zlib.crc32(b'IEND') & 0xffffffff
        iend = struct.pack('>I', 0) + b'IEND' + struct.pack('>I', iend_crc)

        return signature + ihdr + idat + iend

    return io.BytesIO(create_minimal_png())


class TestFlaskGroundedExplanation:
    """Tests for grounded=1 explanation mode."""

    def test_grounded_query_param_returns_json_explanation(self, client, mock_image):
        """Test that grounded=1 query param returns structured JSON explanation."""
        with patch('app_flask.run_prediction_pipeline') as mock_pipeline:
            mock_pipeline.return_value = MOCK_GROUNDED_RESULTS

            response = client.post(
                '/upload?grounded=1',
                data={'file': (mock_image, 'test_scan.png')},
                content_type='multipart/form-data'
            )

        assert response.status_code == 200
        data = response.get_json()

        # Should have success
        assert data.get('success') is True

        # Should have explanation_json with model_prediction
        assert data.get('explanation_json') is not None
        assert 'model_prediction' in data['explanation_json']
        assert data['explanation_json']['model_prediction']['predicted_class'] == 'glioma'
        assert data['explanation_json']['model_prediction']['confidence'] == 0.87

        # Should have facts_context
        assert data.get('facts_context') is not None
        assert 'glioma' in data['facts_context']

        # Should have model_info
        assert data.get('model_info') is not None
        assert data['model_info']['grounded'] is True

    def test_grounded_header_returns_json_explanation(self, client, mock_image):
        """Test that X-Grounded: 1 header returns structured JSON explanation."""
        with patch('app_flask.run_prediction_pipeline') as mock_pipeline:
            mock_pipeline.return_value = MOCK_GROUNDED_RESULTS

            response = client.post(
                '/upload',
                data={'file': (mock_image, 'test_scan.png')},
                content_type='multipart/form-data',
                headers={'X-Grounded': '1'}
            )

        assert response.status_code == 200
        data = response.get_json()

        assert data.get('explanation_json') is not None
        assert data['explanation_json']['model_prediction']['predicted_class'] == 'glioma'

    def test_grounded_includes_numeric_values(self, client, mock_image):
        """Test that grounded response includes numeric values from metrics."""
        with patch('app_flask.run_prediction_pipeline') as mock_pipeline:
            mock_pipeline.return_value = MOCK_GROUNDED_RESULTS

            response = client.post(
                '/upload?grounded=1',
                data={'file': (mock_image, 'test_scan.png')},
                content_type='multipart/form-data'
            )

        assert response.status_code == 200
        data = response.get_json()

        explanation_json = data.get('explanation_json')
        assert explanation_json is not None

        # Check quantitative_findings has numeric values
        quant = explanation_json.get('quantitative_findings', {})

        # 2D metrics
        metrics_2d = quant.get('2d_metrics', {})
        assert metrics_2d.get('area_px') == 1850
        assert metrics_2d.get('tumor_percentage') == 3.5

        # 3D metrics
        metrics_3d = quant.get('3d_metrics', {})
        assert metrics_3d.get('voxel_count') == 14500
        assert metrics_3d.get('z_extent_slices') == 28
        assert metrics_3d.get('volume_efficiency') == 0.68
        assert metrics_3d.get('volume_mm3') == 15000.0

    def test_grounded_includes_shape_analysis(self, client, mock_image):
        """Test that grounded response includes shape analysis interpretations."""
        with patch('app_flask.run_prediction_pipeline') as mock_pipeline:
            mock_pipeline.return_value = MOCK_GROUNDED_RESULTS

            response = client.post(
                '/upload?grounded=1',
                data={'file': (mock_image, 'test_scan.png')},
                content_type='multipart/form-data'
            )

        assert response.status_code == 200
        data = response.get_json()

        explanation_json = data.get('explanation_json')
        shape_analysis = explanation_json.get('quantitative_findings', {}).get('shape_analysis', {})

        assert 'volume_efficiency_interpretation' in shape_analysis
        assert 'z_extent_interpretation' in shape_analysis
        assert '0.68' in shape_analysis['volume_efficiency_interpretation']
        assert '28' in shape_analysis['z_extent_interpretation']


class TestFlaskLegacyTextExplanation:
    """Tests for default (non-grounded) text explanation mode."""

    def test_no_grounded_param_returns_text_explanation(self, client, mock_image):
        """Test that without grounded param, returns legacy text format."""
        with patch('app_flask.run_prediction_pipeline') as mock_pipeline:
            mock_pipeline.return_value = MOCK_TEXT_RESULTS

            response = client.post(
                '/upload',
                data={'file': (mock_image, 'test_scan.png')},
                content_type='multipart/form-data'
            )

        assert response.status_code == 200
        data = response.get_json()

        # Should have success
        assert data.get('success') is True

        # Should have explanation_text (legacy format)
        assert data.get('explanation_text') is not None
        assert isinstance(data['explanation_text'], str)
        assert len(data['explanation_text']) > 0

        # Should NOT have explanation_json
        assert data.get('explanation_json') is None

        # Should NOT have facts_context
        assert data.get('facts_context') is None

        # model_info should indicate non-grounded
        model_info = data.get('model_info')
        assert model_info is not None
        assert model_info.get('grounded') is False

    def test_grounded_false_returns_text_explanation(self, client, mock_image):
        """Test that grounded=0 returns legacy text format."""
        with patch('app_flask.run_prediction_pipeline') as mock_pipeline:
            mock_pipeline.return_value = MOCK_TEXT_RESULTS

            response = client.post(
                '/upload?grounded=0',
                data={'file': (mock_image, 'test_scan.png')},
                content_type='multipart/form-data'
            )

        assert response.status_code == 200
        data = response.get_json()

        # Should NOT have explanation_json
        assert data.get('explanation_json') is None

    def test_legacy_explanation_field_always_present(self, client, mock_image):
        """Test that 'explanation' field is always present for backward compatibility."""
        with patch('app_flask.run_prediction_pipeline') as mock_pipeline:
            mock_pipeline.return_value = MOCK_TEXT_RESULTS

            response = client.post(
                '/upload',
                data={'file': (mock_image, 'test_scan.png')},
                content_type='multipart/form-data'
            )

        assert response.status_code == 200
        data = response.get_json()

        # 'explanation' field should be present for backward compatibility
        assert 'explanation' in data
        assert isinstance(data['explanation'], str)


class TestFlaskPipelineIntegration:
    """Tests that verify the pipeline is called with correct parameters."""

    def test_grounded_param_passed_to_pipeline(self, client, mock_image):
        """Test that grounded=1 is passed to run_prediction_pipeline."""
        with patch('app_flask.run_prediction_pipeline') as mock_pipeline:
            mock_pipeline.return_value = MOCK_GROUNDED_RESULTS

            client.post(
                '/upload?grounded=1',
                data={'file': (mock_image, 'test_scan.png')},
                content_type='multipart/form-data'
            )

        # Check that pipeline was called with grounded=True
        mock_pipeline.assert_called_once()
        call_kwargs = mock_pipeline.call_args[1]
        assert call_kwargs.get('grounded') is True

    def test_output_dir_passed_to_pipeline(self, client, mock_image):
        """Test that output_dir is passed to run_prediction_pipeline."""
        with patch('app_flask.run_prediction_pipeline') as mock_pipeline:
            mock_pipeline.return_value = MOCK_TEXT_RESULTS

            client.post(
                '/upload',
                data={'file': (mock_image, 'test_scan.png')},
                content_type='multipart/form-data'
            )

        # Check that pipeline was called with output_dir
        mock_pipeline.assert_called_once()
        call_kwargs = mock_pipeline.call_args[1]
        assert 'output_dir' in call_kwargs
        assert call_kwargs['output_dir'] is not None


class TestFlaskResponseStructure:
    """Tests for the response structure."""

    def test_response_includes_prediction_fields(self, client, mock_image):
        """Test that response includes all prediction fields."""
        with patch('app_flask.run_prediction_pipeline') as mock_pipeline:
            mock_pipeline.return_value = MOCK_TEXT_RESULTS

            response = client.post(
                '/upload',
                data={'file': (mock_image, 'test_scan.png')},
                content_type='multipart/form-data'
            )

        assert response.status_code == 200
        data = response.get_json()

        # Check all expected fields are present
        assert 'prediction' in data
        assert 'confidence' in data
        assert 'probabilities' in data
        assert 'explanation' in data
        assert 'explanation_text' in data
        assert 'model_info' in data

    def test_grounded_response_has_all_fields(self, client, mock_image):
        """Test that grounded response has all expected fields."""
        with patch('app_flask.run_prediction_pipeline') as mock_pipeline:
            mock_pipeline.return_value = MOCK_GROUNDED_RESULTS

            response = client.post(
                '/upload?grounded=1',
                data={'file': (mock_image, 'test_scan.png')},
                content_type='multipart/form-data'
            )

        assert response.status_code == 200
        data = response.get_json()

        # All grounded-specific fields should be present
        assert 'explanation_text' in data
        assert 'explanation_json' in data
        assert 'facts_context' in data
        assert 'model_info' in data

        # explanation_json should have required keys
        explanation_json = data['explanation_json']
        assert 'summary' in explanation_json
        assert 'model_prediction' in explanation_json
        assert 'quantitative_findings' in explanation_json
        assert 'image_quality' in explanation_json
        assert 'uncertainty_and_limits' in explanation_json
        assert 'suggested_next_steps' in explanation_json
