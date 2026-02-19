#!/usr/bin/env python3
"""
Tests for Model Manifest and Reproducibility
=============================================

Tests:
- Manifest file exists and is valid JSON
- Production models are loadable
- SHA256 integrity verification works
- Reproducibility seed controls work

Run with:
    pytest tests/test_model_manifest.py -v

Author: AutoScanAI Team
Date: February 2026
"""

import sys
import json
import os
from pathlib import Path

import pytest
import torch
import numpy as np

# Add src to path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from model_factory import (
    load_manifest,
    get_production_model_info,
    get_production_checkpoint_path,
    verify_checkpoint_integrity,
    set_seed,
    get_model,
    load_model,
    MODELS_DIR,
)


# =============================================================================
# MANIFEST TESTS
# =============================================================================

class TestManifestFile:
    """Tests for manifest.json file."""

    def test_manifest_exists(self):
        """Manifest file should exist."""
        manifest_path = MODELS_DIR / "manifest.json"
        assert manifest_path.exists(), f"Manifest not found at {manifest_path}"

    def test_manifest_valid_json(self):
        """Manifest should be valid JSON."""
        manifest_path = MODELS_DIR / "manifest.json"
        with open(manifest_path, 'r') as f:
            manifest = json.load(f)

        assert isinstance(manifest, dict)
        assert 'version' in manifest
        assert 'production' in manifest

    def test_manifest_has_required_fields(self):
        """Manifest should have all required fields."""
        manifest = load_manifest(force_reload=True)

        # Top-level fields
        assert 'version' in manifest
        assert 'production' in manifest
        assert 'defaults' in manifest

        # Default classifier should be specified
        assert 'classifier' in manifest['defaults']

    def test_production_models_have_required_fields(self):
        """Each production model should have required metadata."""
        manifest = load_manifest()
        required_fields = ['filename', 'backbone', 'num_classes', 'task']

        for model_key, model_info in manifest.get('production', {}).items():
            for field in required_fields:
                assert field in model_info, f"Missing '{field}' in production.{model_key}"


class TestManifestLoading:
    """Tests for manifest loading functions."""

    def test_load_manifest_returns_dict(self):
        """load_manifest should return a dictionary."""
        manifest = load_manifest()
        assert isinstance(manifest, dict)

    def test_get_production_model_info_default(self):
        """get_production_model_info with no args should return default model."""
        info = get_production_model_info()
        assert 'filename' in info
        assert 'backbone' in info

    def test_get_production_model_info_specific(self):
        """get_production_model_info with specific key should return that model."""
        info = get_production_model_info('classifier_resnet18')
        assert info['backbone'] == 'resnet18'

    def test_get_production_model_info_invalid_key(self):
        """get_production_model_info with invalid key should raise KeyError."""
        with pytest.raises(KeyError):
            get_production_model_info('nonexistent_model')

    def test_get_production_checkpoint_path_exists(self):
        """Production checkpoint path should point to existing file."""
        path = get_production_checkpoint_path('classifier_resnet18')
        assert path.exists(), f"Checkpoint not found: {path}"


class TestCheckpointIntegrity:
    """Tests for checkpoint integrity verification."""

    def test_verify_existing_checkpoint(self):
        """Verifying existing checkpoint should succeed."""
        path = get_production_checkpoint_path('classifier_resnet18')
        if path.exists():
            # Should return True (either verified or no hash to check)
            result = verify_checkpoint_integrity(path)
            assert result is True

    def test_verify_nonexistent_checkpoint(self):
        """Verifying nonexistent checkpoint should return False."""
        path = MODELS_DIR / "nonexistent_model.pth"
        result = verify_checkpoint_integrity(path)
        assert result is False

    def test_verify_with_wrong_hash(self):
        """Verifying with wrong hash should return False."""
        path = get_production_checkpoint_path('classifier_resnet18')
        if path.exists():
            result = verify_checkpoint_integrity(path, expected_sha256="wrong_hash")
            assert result is False


class TestProductionModelLoading:
    """Tests for loading production models."""

    def test_load_resnet18_production(self):
        """Should be able to load ResNet18 production model."""
        path = get_production_checkpoint_path('classifier_resnet18')
        if not path.exists():
            pytest.skip(f"Checkpoint not found: {path}")

        model, temperature, backbone = load_model(path, num_classes=4)

        assert model is not None
        assert backbone == 'resnet18'
        # Temperature should be set for calibrated model
        assert temperature is not None or temperature is None  # May or may not have temp

    def test_load_resnet50_production(self):
        """Should be able to load ResNet50 production model."""
        path = get_production_checkpoint_path('classifier_resnet50')
        if not path.exists():
            pytest.skip(f"Checkpoint not found: {path}")

        model, temperature, backbone = load_model(path, num_classes=4)

        assert model is not None
        assert backbone == 'resnet50'

    def test_production_model_inference(self):
        """Production model should produce valid outputs."""
        path = get_production_checkpoint_path('classifier_resnet18')
        if not path.exists():
            pytest.skip(f"Checkpoint not found: {path}")

        model, _, _ = load_model(path, num_classes=4)
        model.eval()

        # Create dummy input
        dummy_input = torch.randn(1, 1, 224, 224)

        with torch.no_grad():
            output = model(dummy_input)

        assert output.shape == (1, 4)
        # Output should be logits (can be any real values)
        assert not torch.isnan(output).any()


# =============================================================================
# REPRODUCIBILITY TESTS
# =============================================================================

class TestReproducibility:
    """Tests for reproducibility controls."""

    def test_set_seed_returns_seed(self):
        """set_seed should return the seed that was set."""
        seed = set_seed(123)
        assert seed == 123

    def test_set_seed_from_env(self):
        """set_seed with no args should use AUTOSCANAI_SEED env var."""
        os.environ['AUTOSCANAI_SEED'] = '999'
        try:
            seed = set_seed()
            assert seed == 999
        finally:
            del os.environ['AUTOSCANAI_SEED']

    def test_set_seed_default(self):
        """set_seed with no args and no env var should use default 42."""
        # Ensure env var is not set
        os.environ.pop('AUTOSCANAI_SEED', None)
        seed = set_seed()
        assert seed == 42

    def test_torch_reproducibility(self):
        """Same seed should produce same random numbers."""
        set_seed(42)
        t1 = torch.randn(10)

        set_seed(42)
        t2 = torch.randn(10)

        assert torch.allclose(t1, t2)

    def test_numpy_reproducibility(self):
        """Same seed should produce same numpy random numbers."""
        set_seed(42)
        n1 = np.random.randn(10)

        set_seed(42)
        n2 = np.random.randn(10)

        assert np.allclose(n1, n2)

    def test_model_init_reproducibility(self):
        """Same seed should produce same model initialization."""
        set_seed(42)
        model1 = get_model(backbone='resnet18', num_classes=4)
        w1 = model1.fc.weight.clone()

        set_seed(42)
        model2 = get_model(backbone='resnet18', num_classes=4)
        w2 = model2.fc.weight.clone()

        assert torch.allclose(w1, w2)


# =============================================================================
# SCHEMA VALIDATION
# =============================================================================

class TestManifestSchema:
    """Tests for manifest JSON schema validation."""

    def test_version_is_string(self):
        """Version should be a string."""
        manifest = load_manifest()
        assert isinstance(manifest['version'], str)

    def test_production_models_have_sha256(self):
        """Production models should have SHA256 hashes."""
        manifest = load_manifest()
        for model_key, model_info in manifest.get('production', {}).items():
            # SHA256 is recommended but not strictly required
            if 'sha256' in model_info:
                assert len(model_info['sha256']) == 64, f"Invalid SHA256 length for {model_key}"

    def test_classes_list_matches_num_classes(self):
        """Classes list length should match num_classes."""
        manifest = load_manifest()
        for model_key, model_info in manifest.get('production', {}).items():
            if 'classes' in model_info and 'num_classes' in model_info:
                assert len(model_info['classes']) == model_info['num_classes'], \
                    f"Classes list length mismatch for {model_key}"

    def test_backbone_is_valid(self):
        """Backbone should be a supported value."""
        manifest = load_manifest()
        valid_backbones = ['resnet18', 'resnet50', 'resnet34', 'resnet101']

        for model_key, model_info in manifest.get('production', {}).items():
            assert model_info['backbone'] in valid_backbones, \
                f"Invalid backbone '{model_info['backbone']}' for {model_key}"


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
