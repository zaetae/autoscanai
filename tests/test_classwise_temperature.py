#!/usr/bin/env python3
"""
Tests for Class-Wise Temperature Scaling
==========================================

Tests:
  - ClasswiseTemperatureScaler: fit, scale, to_dict
  - compute_ece, compute_per_class_ece, compute_per_class_conf_acc_gap

Run with:
    pytest tests/test_classwise_temperature.py -v

Author: AutoScanAI Team
"""

import sys
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from classwise_temperature import (
    ClasswiseTemperatureScaler,
    compute_ece,
    compute_per_class_ece,
    compute_per_class_conf_acc_gap,
)


# =============================================================================
# Tests: ClasswiseTemperatureScaler
# =============================================================================

class TestClasswiseTemperatureScaler:
    def test_init_temperatures_are_one(self):
        scaler = ClasswiseTemperatureScaler(4)
        np.testing.assert_array_almost_equal(scaler.temperatures,
                                              np.ones(4))

    def test_scale_returns_valid_probs(self):
        scaler = ClasswiseTemperatureScaler(4)
        scaler.temperatures = np.array([0.5, 1.0, 1.5, 2.0])
        logits = np.array([2.0, 1.0, 0.5, 0.1])
        probs = scaler.scale(logits)
        assert probs.shape == (4,)
        assert probs.sum() == pytest.approx(1.0, abs=1e-5)
        assert (probs >= 0).all()

    def test_scale_uses_predicted_class_temperature(self):
        scaler = ClasswiseTemperatureScaler(4)
        scaler.temperatures = np.array([0.1, 10.0, 10.0, 10.0])
        logits = np.array([3.0, 1.0, 0.5, 0.1])  # pred = class 0
        probs = scaler.scale(logits)
        # T=0.1 makes class 0 very confident
        assert probs[0] > 0.99

    def test_higher_temperature_reduces_confidence(self):
        scaler = ClasswiseTemperatureScaler(4)
        logits = np.array([3.0, 1.0, 0.5, 0.1])

        scaler.temperatures = np.array([0.5, 1.0, 1.0, 1.0])
        probs_low_T = scaler.scale(logits)

        scaler.temperatures = np.array([5.0, 1.0, 1.0, 1.0])
        probs_high_T = scaler.scale(logits)

        # Higher T → lower max confidence
        assert probs_high_T.max() < probs_low_T.max()

    def test_to_dict_has_all_classes(self):
        scaler = ClasswiseTemperatureScaler(4)
        d = scaler.to_dict()
        assert set(d.keys()) == {"glioma", "meningioma", "notumor",
                                  "pituitary"}

    def test_fit_modifies_temperatures(self):
        """Fit on synthetic data should change temperatures from init."""
        np.random.seed(42)
        n = 200
        logits = np.random.randn(n, 4).astype(np.float32)
        labels = np.random.randint(0, 4, n)

        scaler = ClasswiseTemperatureScaler(4)
        scaler.fit(logits, labels, lr=0.01, max_iter=50)

        # At least some temperature should differ from 1.0
        assert not np.allclose(scaler.temperatures, 1.0, atol=0.01)

    def test_fit_temperatures_positive(self):
        """Fitted temperatures should be clamped to positive values."""
        np.random.seed(123)
        logits = np.random.randn(100, 4).astype(np.float32)
        labels = np.random.randint(0, 4, 100)

        scaler = ClasswiseTemperatureScaler(4)
        scaler.fit(logits, labels, lr=0.01, max_iter=50)
        assert (scaler.temperatures > 0).all()


# =============================================================================
# Tests: compute_ece
# =============================================================================

class TestComputeECE:
    def test_all_correct_low_ece(self):
        """All correct with high confidence → low ECE."""
        # 100% accuracy means gap = conf - 1.0
        probs = np.array([
            [0.9, 0.1, 0.0, 0.0],
            [0.8, 0.1, 0.05, 0.05],
            [0.7, 0.2, 0.05, 0.05],
        ])
        labels = np.array([0, 0, 0])
        ece = compute_ece(probs, labels, n_bins=10)
        # With 3 samples all correct, gap = avg_conf - 1.0 = 0.8 - 1.0
        # ECE will be moderate since conf < 1.0 but acc = 1.0
        assert ece < 0.25

    def test_overconfident_positive_ece(self):
        """Always predicts conf=0.99 but only 50% right → high ECE."""
        n = 100
        probs = np.zeros((n, 4))
        probs[:, 0] = 0.99
        probs[:, 1:] = 0.01 / 3
        labels = np.zeros(n, dtype=int)
        labels[50:] = 1  # half wrong
        ece = compute_ece(probs, labels, n_bins=15)
        assert ece > 0.3

    def test_ece_non_negative(self):
        np.random.seed(42)
        probs = np.random.dirichlet([1, 1, 1, 1], size=50)
        labels = np.random.randint(0, 4, 50)
        ece = compute_ece(probs, labels)
        assert ece >= 0.0

    def test_ece_at_most_one(self):
        np.random.seed(42)
        probs = np.random.dirichlet([1, 1, 1, 1], size=50)
        labels = np.random.randint(0, 4, 50)
        ece = compute_ece(probs, labels)
        assert ece <= 1.0


# =============================================================================
# Tests: compute_per_class_ece
# =============================================================================

class TestComputePerClassECE:
    def test_all_classes_present(self):
        np.random.seed(42)
        probs = np.random.dirichlet([1, 1, 1, 1], size=40)
        labels = np.array([0] * 10 + [1] * 10 + [2] * 10 + [3] * 10)
        per_class = compute_per_class_ece(probs, labels)
        assert len(per_class) == 4
        for cn in ["glioma", "meningioma", "notumor", "pituitary"]:
            assert cn in per_class
            assert per_class[cn]["ece"] is not None
            assert per_class[cn]["count"] == 10

    def test_missing_class_returns_none(self):
        probs = np.array([[0.9, 0.05, 0.03, 0.02]] * 10)
        labels = np.array([0] * 10)  # only class 0
        per_class = compute_per_class_ece(probs, labels)
        assert per_class["meningioma"]["ece"] is None
        assert per_class["meningioma"]["count"] == 0


# =============================================================================
# Tests: compute_per_class_conf_acc_gap
# =============================================================================

class TestComputePerClassConfAccGap:
    def test_perfect_predictions_small_gap(self):
        """When accuracy == confidence, gap should be ~0."""
        probs = np.array([
            [0.95, 0.02, 0.02, 0.01],
            [0.90, 0.05, 0.03, 0.02],
        ])
        labels = np.array([0, 0])
        per_class = compute_per_class_conf_acc_gap(probs, labels)
        # Both correct, avg conf ~0.925, acc = 1.0
        # Gap = conf - acc = 0.925 - 1.0 = -0.075
        assert per_class["glioma"]["gap"] < 0

    def test_overconfident_large_positive_gap(self):
        """High conf but all wrong → large positive gap."""
        probs = np.array([
            [0.05, 0.05, 0.05, 0.85],
            [0.03, 0.02, 0.05, 0.90],
        ])
        labels = np.array([0, 0])  # true class is 0 but pred is 3
        per_class = compute_per_class_conf_acc_gap(probs, labels)
        # acc = 0, conf ≈ 0.875 → gap ≈ +0.875
        assert per_class["glioma"]["gap"] > 0.5

    def test_returns_all_fields(self):
        probs = np.array([[0.7, 0.1, 0.1, 0.1]] * 5)
        labels = np.array([0] * 5)
        per_class = compute_per_class_conf_acc_gap(probs, labels)
        for cn in ["glioma", "meningioma", "notumor", "pituitary"]:
            assert "gap" in per_class[cn]
            assert "mean_conf" in per_class[cn]
            assert "accuracy" in per_class[cn]
            assert "count" in per_class[cn]
