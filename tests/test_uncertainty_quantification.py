#!/usr/bin/env python3
"""
Tests for Uncertainty Quantification Module

Author: AutoScanAI Team
"""

import sys
from pathlib import Path
import numpy as np
import pytest

# Add src to path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))


class TestUncertaintyMetrics:
    """Tests for uncertainty metric calculations."""

    def test_predictive_entropy_uniform(self):
        """Uniform distribution should have maximum entropy."""
        from uncertainty_quantification import predictive_entropy

        # Uniform over 4 classes
        uniform_probs = np.array([0.25, 0.25, 0.25, 0.25])
        entropy = predictive_entropy(uniform_probs)

        # Max entropy for 4 classes is ln(4) ≈ 1.386
        expected = np.log(4)
        assert abs(entropy - expected) < 0.01, f"Expected ~{expected:.3f}, got {entropy:.3f}"

    def test_predictive_entropy_confident(self):
        """Confident prediction should have low entropy."""
        from uncertainty_quantification import predictive_entropy

        # Very confident prediction
        confident_probs = np.array([0.98, 0.01, 0.005, 0.005])
        entropy = predictive_entropy(confident_probs)

        # Should be close to 0
        assert entropy < 0.2, f"Confident prediction should have low entropy, got {entropy:.3f}"

    def test_mutual_information_single_sample(self):
        """Single sample should have zero mutual information."""
        from uncertainty_quantification import mutual_information

        single_sample = np.array([[0.8, 0.1, 0.05, 0.05]])
        mi = mutual_information(single_sample)

        assert abs(mi) < 0.01, f"Single sample should have ~0 MI, got {mi:.3f}"

    def test_mutual_information_disagreement(self):
        """Disagreeing samples should have high mutual information."""
        from uncertainty_quantification import mutual_information

        # Two samples that completely disagree
        disagreeing_samples = np.array([
            [0.9, 0.05, 0.03, 0.02],  # Predicts class 0
            [0.05, 0.9, 0.03, 0.02],  # Predicts class 1
        ])
        mi = mutual_information(disagreeing_samples)

        # Should have significant MI
        assert mi > 0.3, f"Disagreeing samples should have high MI, got {mi:.3f}"

    def test_compute_uncertainty_metrics_complete(self):
        """Test that all metrics are computed."""
        from uncertainty_quantification import compute_uncertainty_metrics

        probs = np.array([
            [0.7, 0.15, 0.1, 0.05],
            [0.65, 0.2, 0.1, 0.05],
            [0.75, 0.1, 0.1, 0.05],
        ])

        metrics = compute_uncertainty_metrics(probs)

        # Check all keys exist
        expected_keys = [
            'mean_probs', 'confidence', 'predicted_class',
            'predictive_entropy', 'expected_entropy',
            'mutual_information', 'prediction_variance', 'num_samples'
        ]
        for key in expected_keys:
            assert key in metrics, f"Missing key: {key}"

        # Check values are reasonable
        assert 0 <= metrics['confidence'] <= 1
        assert metrics['predictive_entropy'] >= 0
        assert metrics['mutual_information'] >= 0
        assert metrics['num_samples'] == 3


class TestReliabilityBadges:
    """Tests for reliability badge logic."""

    def test_high_confidence_badge(self):
        """High confidence should get green badge."""
        from uncertainty_quantification import get_reliability_badge

        badge = get_reliability_badge(confidence=0.95, entropy=0.1)

        assert badge['badge'] == 'high'
        assert badge['is_inconclusive'] is False
        assert 'High' in badge['label']

    def test_medium_confidence_badge(self):
        """Medium confidence should get yellow badge."""
        from uncertainty_quantification import get_reliability_badge

        badge = get_reliability_badge(confidence=0.70, entropy=0.5)

        assert badge['badge'] == 'medium'
        assert badge['is_inconclusive'] is False

    def test_low_confidence_badge(self):
        """Low confidence should get orange badge."""
        from uncertainty_quantification import get_reliability_badge

        badge = get_reliability_badge(confidence=0.55, entropy=0.7)

        assert badge['badge'] == 'low'
        assert badge['is_inconclusive'] is False

    def test_inconclusive_low_confidence(self):
        """Very low confidence should be inconclusive."""
        from uncertainty_quantification import get_reliability_badge

        badge = get_reliability_badge(confidence=0.35, entropy=0.5)

        assert badge['badge'] == 'inconclusive'
        assert badge['is_inconclusive'] is True
        assert badge['guidance'] is not None
        assert 'review' in badge['guidance'].lower()

    def test_inconclusive_high_entropy(self):
        """Very high entropy should be inconclusive."""
        from uncertainty_quantification import get_reliability_badge

        badge = get_reliability_badge(confidence=0.60, entropy=1.5)

        assert badge['badge'] == 'inconclusive'
        assert badge['is_inconclusive'] is True


class TestConfigurable:
    """Tests for configuration."""

    def test_config_from_env(self, monkeypatch):
        """Config should read from environment variables."""
        from uncertainty_quantification import UncertaintyConfig

        # Set env vars
        monkeypatch.setenv('UNCERTAINTY_HIGH_CONF_THRESHOLD', '0.90')
        monkeypatch.setenv('MC_DROPOUT_PASSES', '20')

        config = UncertaintyConfig.from_env()

        assert config.HIGH_CONFIDENCE_THRESHOLD == 0.90
        assert config.MC_DROPOUT_PASSES == 20

    def test_default_config(self):
        """Default config should have reasonable values."""
        from uncertainty_quantification import UncertaintyConfig

        config = UncertaintyConfig()

        assert 0 < config.HIGH_CONFIDENCE_THRESHOLD <= 1.0
        assert 0 < config.CONFIDENCE_INCONCLUSIVE_THRESHOLD < config.HIGH_CONFIDENCE_THRESHOLD
        assert config.MC_DROPOUT_PASSES > 0
        assert config.TTA_AUGMENTATIONS > 0


class TestMCDropout:
    """Tests for MC Dropout functionality."""

    def test_enable_disable_dropout(self):
        """Dropout enable/disable should work correctly."""
        import torch
        import torch.nn as nn
        from uncertainty_quantification import enable_dropout, disable_dropout

        # Create simple model with dropout
        model = nn.Sequential(
            nn.Linear(10, 10),
            nn.Dropout(0.5),
            nn.Linear(10, 4)
        )

        # Set to eval (dropout disabled by default)
        model.eval()
        assert not model[1].training

        # Enable dropout
        enable_dropout(model)
        assert model[1].training

        # Disable dropout
        disable_dropout(model)
        assert not model[1].training


class TestTTA:
    """Tests for Test-Time Augmentation."""

    def test_tta_transforms_count(self):
        """TTA should generate correct number of transforms."""
        from uncertainty_quantification import get_tta_transforms, UncertaintyConfig

        config = UncertaintyConfig()
        config.TTA_AUGMENTATIONS = 5

        transforms = get_tta_transforms(config)

        assert len(transforms) == 5


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
