#!/usr/bin/env python3
"""
Tests for eval_classifier.py

Tests:
- metrics computation doesn't crash
- confusion matrix shape matches number of classes
- leakage checker detects overlap
- patient ID extraction works correctly

Author: AutoScanAI Team
"""

import sys
from pathlib import Path
import pytest
import numpy as np
import tempfile
import pandas as pd

# Add scripts to path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from eval_classifier import (
    extract_patient_id,
    check_patient_overlap,
    compute_metrics,
    CLASS_NAMES,
)


# =============================================================================
# Patient ID Extraction Tests
# =============================================================================

class TestPatientIdExtraction:
    """Tests for extract_patient_id function."""

    def test_brats_format(self):
        """Test BraTS2020_XXXXX pattern extraction."""
        filename = "BraTS2020_00001_slice_42.jpg"
        patient_id = extract_patient_id(filename)
        assert patient_id == "BraTS2020_00001"

    def test_pdgm_format(self):
        """Test PDGM-XXXX pattern extraction."""
        filename = "PDGM-1234_T1_axial.png"
        patient_id = extract_patient_id(filename)
        assert patient_id == "PDGM-1234"

    def test_patient_format(self):
        """Test patient_XXX pattern extraction."""
        filename = "patient_123_scan1.jpg"
        patient_id = extract_patient_id(filename)
        assert patient_id == "patient_123"

    def test_image_format(self):
        """Test image(XXX) pattern extraction."""
        filename = "image(456).jpg"
        patient_id = extract_patient_id(filename)
        assert patient_id == "img_456"

    def test_image_underscore_format(self):
        """Test Image_XXX pattern extraction."""
        filename = "Image_789.png"
        patient_id = extract_patient_id(filename)
        assert patient_id == "img_789"

    def test_te_format(self):
        """Test Te-gl_XXXX pattern extraction."""
        filename = "Te-gl_0001_slice.jpg"
        patient_id = extract_patient_id(filename)
        assert patient_id == "Te-gl_0001"

    def test_fallback_hash(self):
        """Test that unknown patterns get hash-based ID."""
        filename = "random_file_name.jpg"
        patient_id = extract_patient_id(filename)
        assert patient_id.startswith("hash_")
        assert len(patient_id) == 13  # "hash_" + 8 hex chars

    def test_case_insensitive(self):
        """Test case insensitivity of patterns."""
        filename = "BRATS2020_00005_FLAIR.JPG"
        patient_id = extract_patient_id(filename)
        assert patient_id == "BRATS2020_00005"


# =============================================================================
# Leakage Detection Tests
# =============================================================================

class TestLeakageDetection:
    """Tests for check_patient_overlap function."""

    def test_no_overlap(self):
        """Test that no overlap is correctly detected."""
        train_ids = {"patient_1", "patient_2", "patient_3"}
        test_ids = {"patient_4", "patient_5", "patient_6"}

        has_leak, overlap = check_patient_overlap(train_ids, test_ids, verbose=False)

        assert has_leak is False
        assert len(overlap) == 0

    def test_overlap_detected(self):
        """Test that overlap is correctly detected."""
        train_ids = {"patient_1", "patient_2", "patient_3"}
        test_ids = {"patient_3", "patient_4", "patient_5"}

        has_leak, overlap = check_patient_overlap(train_ids, test_ids, verbose=False)

        assert has_leak is True
        assert overlap == {"patient_3"}

    def test_multiple_overlaps(self):
        """Test detection of multiple overlapping patients."""
        train_ids = {"p1", "p2", "p3", "p4"}
        test_ids = {"p2", "p3", "p5", "p6"}

        has_leak, overlap = check_patient_overlap(train_ids, test_ids, verbose=False)

        assert has_leak is True
        assert overlap == {"p2", "p3"}

    def test_complete_overlap(self):
        """Test when all test patients are in train set."""
        train_ids = {"p1", "p2", "p3"}
        test_ids = {"p1", "p2"}

        has_leak, overlap = check_patient_overlap(train_ids, test_ids, verbose=False)

        assert has_leak is True
        assert overlap == {"p1", "p2"}

    def test_empty_sets(self):
        """Test handling of empty sets."""
        has_leak, overlap = check_patient_overlap(set(), set(), verbose=False)
        assert has_leak is False
        assert len(overlap) == 0


# =============================================================================
# Metrics Computation Tests
# =============================================================================

class TestMetricsComputation:
    """Tests for compute_metrics function."""

    def test_metrics_computation_doesnt_crash(self):
        """Test that metrics computation runs without errors."""
        # Create synthetic data
        np.random.seed(42)
        n_samples = 100
        n_classes = 4

        y_true = np.random.randint(0, n_classes, n_samples)
        y_pred = np.random.randint(0, n_classes, n_samples)
        y_probs = np.random.rand(n_samples, n_classes)
        y_probs = y_probs / y_probs.sum(axis=1, keepdims=True)  # Normalize

        # Should not raise any exception
        metrics = compute_metrics(y_true, y_pred, y_probs, CLASS_NAMES)

        assert metrics is not None
        assert 'accuracy' in metrics
        assert 'balanced_accuracy' in metrics
        assert 'macro_f1' in metrics

    def test_confusion_matrix_shape(self):
        """Test that confusion matrix shape matches number of classes."""
        np.random.seed(42)
        n_samples = 100

        for n_classes in [2, 4, 6, 10]:
            class_names = [f"class_{i}" for i in range(n_classes)]

            y_true = np.random.randint(0, n_classes, n_samples)
            y_pred = np.random.randint(0, n_classes, n_samples)
            y_probs = np.random.rand(n_samples, n_classes)
            y_probs = y_probs / y_probs.sum(axis=1, keepdims=True)

            metrics = compute_metrics(y_true, y_pred, y_probs, class_names)

            cm = np.array(metrics['confusion_matrix'])
            assert cm.shape == (n_classes, n_classes), \
                f"Expected shape ({n_classes}, {n_classes}), got {cm.shape}"

            cm_norm = np.array(metrics['confusion_matrix_normalized'])
            assert cm_norm.shape == (n_classes, n_classes)

    def test_perfect_predictions(self):
        """Test metrics with perfect predictions."""
        y_true = np.array([0, 0, 1, 1, 2, 2, 3, 3])
        y_pred = np.array([0, 0, 1, 1, 2, 2, 3, 3])
        y_probs = np.eye(4)[y_pred]

        metrics = compute_metrics(y_true, y_pred, y_probs, CLASS_NAMES)

        assert metrics['accuracy'] == 1.0
        assert metrics['balanced_accuracy'] == 1.0
        assert metrics['macro_f1'] == 1.0

    def test_random_predictions(self):
        """Test that random predictions give ~0.25 accuracy for 4 classes."""
        np.random.seed(42)
        n_samples = 10000

        y_true = np.random.randint(0, 4, n_samples)
        y_pred = np.random.randint(0, 4, n_samples)
        y_probs = np.random.rand(n_samples, 4)
        y_probs = y_probs / y_probs.sum(axis=1, keepdims=True)

        metrics = compute_metrics(y_true, y_pred, y_probs, CLASS_NAMES)

        # Random 4-class classifier should get ~25% accuracy
        assert 0.20 < metrics['accuracy'] < 0.30

    def test_per_class_metrics_structure(self):
        """Test that per-class metrics have correct structure."""
        y_true = np.array([0, 0, 1, 1, 2, 2, 3, 3])
        y_pred = np.array([0, 1, 1, 1, 2, 3, 3, 3])
        y_probs = np.eye(4)[y_pred]

        metrics = compute_metrics(y_true, y_pred, y_probs, CLASS_NAMES)

        for cls_name in CLASS_NAMES:
            assert cls_name in metrics['per_class']
            cls_metrics = metrics['per_class'][cls_name]
            assert 'precision' in cls_metrics
            assert 'recall' in cls_metrics
            assert 'f1' in cls_metrics
            assert 'support' in cls_metrics

            # Check value ranges
            assert 0.0 <= cls_metrics['precision'] <= 1.0
            assert 0.0 <= cls_metrics['recall'] <= 1.0
            assert 0.0 <= cls_metrics['f1'] <= 1.0
            assert cls_metrics['support'] >= 0

    def test_metric_value_ranges(self):
        """Test that all metrics are in valid ranges."""
        np.random.seed(42)
        y_true = np.random.randint(0, 4, 100)
        y_pred = np.random.randint(0, 4, 100)
        y_probs = np.random.rand(100, 4)
        y_probs = y_probs / y_probs.sum(axis=1, keepdims=True)

        metrics = compute_metrics(y_true, y_pred, y_probs, CLASS_NAMES)

        assert 0.0 <= metrics['accuracy'] <= 1.0
        assert 0.0 <= metrics['balanced_accuracy'] <= 1.0
        assert 0.0 <= metrics['macro_f1'] <= 1.0
        assert 0.0 <= metrics['weighted_f1'] <= 1.0

    def test_normalized_confusion_matrix_sums_to_one(self):
        """Test that normalized confusion matrix rows sum to 1."""
        np.random.seed(42)
        y_true = np.random.randint(0, 4, 100)
        y_pred = np.random.randint(0, 4, 100)
        y_probs = np.random.rand(100, 4)
        y_probs = y_probs / y_probs.sum(axis=1, keepdims=True)

        metrics = compute_metrics(y_true, y_pred, y_probs, CLASS_NAMES)

        cm_norm = np.array(metrics['confusion_matrix_normalized'])
        row_sums = cm_norm.sum(axis=1)

        # Rows with samples should sum to ~1
        for i, s in enumerate(row_sums):
            if np.array(metrics['confusion_matrix'])[i].sum() > 0:
                assert np.isclose(s, 1.0, atol=1e-6)

    def test_auroc_computation(self):
        """Test AUROC computation with well-separated classes."""
        np.random.seed(42)
        n_samples = 400

        # Create well-separated predictions
        y_true = np.repeat([0, 1, 2, 3], n_samples // 4)
        y_probs = np.zeros((n_samples, 4))

        for i in range(n_samples):
            true_class = y_true[i]
            y_probs[i, true_class] = 0.8 + 0.2 * np.random.rand()
            remaining = (1 - y_probs[i, true_class]) / 3
            for j in range(4):
                if j != true_class:
                    y_probs[i, j] = remaining

        y_pred = y_probs.argmax(axis=1)

        metrics = compute_metrics(y_true, y_pred, y_probs, CLASS_NAMES)

        # With well-separated predictions, AUROC should be high
        if metrics['macro_auroc'] is not None:
            assert metrics['macro_auroc'] > 0.9


# =============================================================================
# Integration Tests
# =============================================================================

class TestIntegration:
    """Integration tests for the evaluation pipeline."""

    def test_end_to_end_metrics_flow(self):
        """Test complete metrics computation flow."""
        # Simulate realistic evaluation scenario
        np.random.seed(42)
        n_samples = 200

        # Create somewhat realistic predictions (70% accuracy)
        y_true = np.random.randint(0, 4, n_samples)
        y_pred = y_true.copy()

        # Flip 30% of predictions
        flip_indices = np.random.choice(n_samples, int(0.3 * n_samples), replace=False)
        for idx in flip_indices:
            y_pred[idx] = (y_pred[idx] + np.random.randint(1, 4)) % 4

        # Create probability distribution
        y_probs = np.random.rand(n_samples, 4) * 0.1
        for i in range(n_samples):
            y_probs[i, y_pred[i]] += 0.7
        y_probs = y_probs / y_probs.sum(axis=1, keepdims=True)

        metrics = compute_metrics(y_true, y_pred, y_probs, CLASS_NAMES)

        # Check expected accuracy range
        assert 0.65 < metrics['accuracy'] < 0.75

        # Check all required fields present
        required_fields = [
            'accuracy', 'balanced_accuracy', 'macro_f1', 'weighted_f1',
            'confusion_matrix', 'confusion_matrix_normalized',
            'per_class', 'n_samples', 'n_classes', 'class_names'
        ]
        for field in required_fields:
            assert field in metrics, f"Missing field: {field}"

    def test_handles_imbalanced_data(self):
        """Test metrics computation with imbalanced class distribution."""
        # Create highly imbalanced dataset
        y_true = np.concatenate([
            np.zeros(100),  # 100 samples of class 0
            np.ones(20),    # 20 samples of class 1
            np.full(10, 2), # 10 samples of class 2
            np.full(5, 3)   # 5 samples of class 3
        ]).astype(int)

        y_pred = y_true.copy()
        y_probs = np.eye(4)[y_pred]

        metrics = compute_metrics(y_true, y_pred, y_probs, CLASS_NAMES)

        # Perfect predictions
        assert metrics['accuracy'] == 1.0
        assert metrics['balanced_accuracy'] == 1.0

        # Check support reflects imbalance
        assert metrics['per_class']['glioma']['support'] == 100
        assert metrics['per_class']['meningioma']['support'] == 20
        assert metrics['per_class']['notumor']['support'] == 10
        assert metrics['per_class']['pituitary']['support'] == 5


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
