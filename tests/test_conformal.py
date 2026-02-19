#!/usr/bin/env python3
"""
Tests for RAPS Conformal Prediction
====================================

All tests are model-free — they use synthetic numpy arrays only.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from conformal import ConformalResult, RAPSConformalPredictor


# ═══════════════════════════════════════════════════════════════════════
# TestRAPSScore
# ═══════════════════════════════════════════════════════════════════════

class TestRAPSScore:
    """Tests for the RAPS nonconformity score computation."""

    def test_perfect_prediction_low_score(self):
        """When true class has prob ~1.0, score should be low."""
        probs = np.array([0.97, 0.01, 0.01, 0.01])
        score = RAPSConformalPredictor.compute_score(
            probs, true_class=0, lam=0.01, k_reg=1, u=0.5,
        )
        assert 0.0 < score < 1.0

    def test_wrong_prediction_high_score(self):
        """When true class has the lowest prob, score should be high."""
        probs = np.array([0.01, 0.01, 0.97, 0.01])
        score = RAPSConformalPredictor.compute_score(
            probs, true_class=0, lam=0.01, k_reg=1, u=0.5,
        )
        # Must accumulate almost all probability mass to reach class 0
        assert score > 0.98

    def test_uniform_probs(self):
        """Uniform probabilities should give a score in (0, 1]."""
        probs = np.array([0.25, 0.25, 0.25, 0.25])
        score = RAPSConformalPredictor.compute_score(
            probs, true_class=2, lam=0.0, k_reg=1, u=0.5,
        )
        assert 0.0 < score <= 1.0

    def test_regularization_increases_score_for_low_rank(self):
        """Lambda penalty should increase scores for classes ranked > k_reg."""
        probs = np.array([0.7, 0.2, 0.05, 0.05])
        score_no_reg = RAPSConformalPredictor.compute_score(
            probs, true_class=3, lam=0.0, k_reg=1, u=0.5,
        )
        score_with_reg = RAPSConformalPredictor.compute_score(
            probs, true_class=3, lam=0.1, k_reg=1, u=0.5,
        )
        assert score_with_reg > score_no_reg

    def test_deterministic_u_gives_consistent_results(self):
        """With fixed u, scores should be deterministic."""
        probs = np.array([0.6, 0.2, 0.15, 0.05])
        s1 = RAPSConformalPredictor.compute_score(probs, true_class=1, u=0.5)
        s2 = RAPSConformalPredictor.compute_score(probs, true_class=1, u=0.5)
        assert s1 == s2

    def test_score_is_scalar_float(self):
        """Score should be a scalar float."""
        probs = np.array([0.5, 0.3, 0.15, 0.05])
        score = RAPSConformalPredictor.compute_score(probs, true_class=0)
        assert isinstance(score, float)

    def test_top_class_rank1_no_regularization(self):
        """Top-ranked class with k_reg=1 gets no regularization penalty."""
        probs = np.array([0.8, 0.1, 0.05, 0.05])
        score_lam0 = RAPSConformalPredictor.compute_score(
            probs, true_class=0, lam=0.0, k_reg=1, u=0.5,
        )
        score_lam1 = RAPSConformalPredictor.compute_score(
            probs, true_class=0, lam=1.0, k_reg=1, u=0.5,
        )
        # rank 1 -> max(0, 1-1)=0 -> no penalty regardless of lam
        assert score_lam0 == score_lam1


# ═══════════════════════════════════════════════════════════════════════
# TestCalibration
# ═══════════════════════════════════════════════════════════════════════

class TestCalibration:
    """Tests for the calibration (q_hat computation)."""

    def test_calibrate_returns_float(self):
        np.random.seed(42)
        probs = np.random.dirichlet([1, 1, 1, 1], size=100)
        labels = np.random.randint(0, 4, size=100)
        q_hat = RAPSConformalPredictor.calibrate(probs, labels, alpha=0.02)
        assert isinstance(q_hat, float)

    def test_calibrate_q_hat_positive(self):
        np.random.seed(42)
        probs = np.random.dirichlet([1, 1, 1, 1], size=100)
        labels = np.random.randint(0, 4, size=100)
        q_hat = RAPSConformalPredictor.calibrate(probs, labels, alpha=0.02)
        assert q_hat > 0.0

    def test_higher_alpha_gives_lower_or_equal_q_hat(self):
        """More permissive alpha should give a lower or equal threshold."""
        np.random.seed(42)
        probs = np.random.dirichlet([5, 1, 1, 1], size=200)
        labels = np.zeros(200, dtype=int)
        q1 = RAPSConformalPredictor.calibrate(probs, labels, alpha=0.02)
        q2 = RAPSConformalPredictor.calibrate(probs, labels, alpha=0.10)
        assert q2 <= q1

    def test_coverage_guarantee_on_calibration(self):
        """On calibration data, coverage should be >= 1 - alpha."""
        np.random.seed(42)
        N = 500
        probs = np.random.dirichlet([3, 1, 1, 1], size=N)
        labels = np.random.randint(0, 4, size=N)
        q_hat = RAPSConformalPredictor.calibrate(
            probs, labels, alpha=0.05, lam=0.01, k_reg=1,
        )
        predictor = RAPSConformalPredictor(
            q_hat=q_hat, alpha=0.05, lam=0.01, k_reg=1,
        )
        covered = sum(
            1 for i in range(N)
            if labels[i] in predictor.predict(probs[i]).prediction_set
        )
        # Allow small margin for finite sample
        assert covered / N >= 0.93


# ═══════════════════════════════════════════════════════════════════════
# TestPredict
# ═══════════════════════════════════════════════════════════════════════

class TestPredict:
    """Tests for the prediction set construction."""

    def test_singleton_for_confident_prediction(self):
        """Very high confidence with tight q_hat should produce singleton."""
        predictor = RAPSConformalPredictor(
            q_hat=0.6, alpha=0.02, class_names=["a", "b", "c", "d"],
        )
        probs = np.array([0.98, 0.01, 0.005, 0.005])
        result = predictor.predict(probs)
        assert result.is_singleton
        assert result.set_size == 1
        assert result.prediction_set == [0]

    def test_ambiguous_for_close_probs(self):
        """Close top-2 probabilities should produce an ambiguous set."""
        predictor = RAPSConformalPredictor(
            q_hat=0.7, alpha=0.02, lam=0.0, k_reg=4,
            class_names=["a", "b", "c", "d"],
        )
        probs = np.array([0.45, 0.44, 0.06, 0.05])
        result = predictor.predict(probs)
        assert result.set_size >= 2
        assert result.is_ambiguous

    def test_ambiguity_description_two_classes(self):
        """Two-class set should use 'and' format."""
        predictor = RAPSConformalPredictor(
            q_hat=0.7, alpha=0.02, lam=0.0, k_reg=4,
            class_names=["glioma", "meningioma", "notumor", "pituitary"],
        )
        probs = np.array([0.45, 0.44, 0.06, 0.05])
        result = predictor.predict(probs)
        if result.set_size == 2:
            assert "and" in result.ambiguity_description
            assert "Ambiguous between" in result.ambiguity_description

    def test_prediction_set_contains_argmax_for_reasonable_q_hat(self):
        """For a reasonable q_hat, the most likely class should be in the set."""
        predictor = RAPSConformalPredictor(
            q_hat=1.5, alpha=0.02, class_names=["a", "b", "c", "d"],
        )
        probs = np.array([0.7, 0.15, 0.10, 0.05])
        result = predictor.predict(probs)
        assert 0 in result.prediction_set

    def test_deterministic_mode_is_reproducible(self):
        predictor = RAPSConformalPredictor(
            q_hat=0.8, alpha=0.02, class_names=["a", "b", "c", "d"],
        )
        probs = np.array([0.5, 0.3, 0.15, 0.05])
        r1 = predictor.predict(probs, deterministic=True)
        r2 = predictor.predict(probs, deterministic=True)
        assert r1.prediction_set == r2.prediction_set

    def test_result_to_dict_has_required_keys(self):
        predictor = RAPSConformalPredictor(
            q_hat=0.8, alpha=0.02, class_names=["a", "b", "c", "d"],
        )
        probs = np.array([0.5, 0.3, 0.15, 0.05])
        result = predictor.predict(probs)
        d = result.to_dict()
        for key in ["prediction_set", "set_size", "is_singleton",
                     "is_ambiguous", "q_hat", "alpha"]:
            assert key in d

    def test_prediction_set_sorted_by_probability(self):
        """Prediction set should be sorted by descending probability."""
        predictor = RAPSConformalPredictor(
            q_hat=1.5, alpha=0.02, lam=0.0, k_reg=4,
            class_names=["a", "b", "c", "d"],
        )
        probs = np.array([0.1, 0.4, 0.3, 0.2])
        result = predictor.predict(probs)
        if result.set_size > 1:
            for i in range(result.set_size - 1):
                assert probs[result.prediction_set[i]] >= probs[result.prediction_set[i + 1]]


# ═══════════════════════════════════════════════════════════════════════
# TestConformalResult
# ═══════════════════════════════════════════════════════════════════════

class TestConformalResult:
    """Tests for the ConformalResult dataclass."""

    def test_singleton_fields(self):
        result = ConformalResult(
            prediction_set=[2],
            prediction_set_names=["notumor"],
            set_size=1,
            is_singleton=True,
            is_ambiguous=False,
            is_empty=False,
            ambiguity_description=None,
            singleton_prediction=2,
            singleton_prediction_name="notumor",
            conformal_scores={"glioma": 0.9, "notumor": 0.3},
            q_hat=0.8,
            alpha=0.02,
        )
        assert result.is_singleton
        assert not result.is_ambiguous
        assert result.singleton_prediction_name == "notumor"

    def test_to_dict_json_serializable(self):
        result = ConformalResult(
            prediction_set=[0, 1],
            prediction_set_names=["glioma", "meningioma"],
            set_size=2,
            is_singleton=False,
            is_ambiguous=True,
            is_empty=False,
            ambiguity_description="Ambiguous between glioma and meningioma",
            singleton_prediction=None,
            singleton_prediction_name=None,
            conformal_scores={"glioma": 0.5, "meningioma": 0.6},
            q_hat=0.8,
            alpha=0.02,
        )
        d = result.to_dict()
        json_str = json.dumps(d)
        assert "Ambiguous" in json_str


# ═══════════════════════════════════════════════════════════════════════
# TestFromJson
# ═══════════════════════════════════════════════════════════════════════

class TestFromJson:
    """Tests for loading conformal predictor from JSON."""

    def test_from_json_valid(self, tmp_path):
        params = {
            "q_hat": 0.95,
            "alpha": 0.02,
            "lambda": 0.01,
            "k_reg": 1,
            "class_names": ["glioma", "meningioma", "notumor", "pituitary"],
        }
        path = tmp_path / "conformal_params.json"
        path.write_text(json.dumps(params))
        predictor = RAPSConformalPredictor.from_json(path)
        assert predictor.q_hat == 0.95
        assert predictor.alpha == 0.02
        assert predictor.lam == 0.01
        assert predictor.k_reg == 1
        assert len(predictor.class_names) == 4

    def test_from_json_missing_file_raises(self):
        with pytest.raises((FileNotFoundError, OSError)):
            RAPSConformalPredictor.from_json("/nonexistent/path.json")
