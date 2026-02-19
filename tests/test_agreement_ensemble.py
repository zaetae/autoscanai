#!/usr/bin/env python3
"""
Tests for Agreement-Based Ensemble Decision Functions
======================================================

Tests the pure decision-logic functions:
  - single_pass_decision
  - entropy_weighted_decision
  - agreement_decision

Run with:
    pytest tests/test_agreement_ensemble.py -v

Author: AutoScanAI Team
"""

import sys
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from agreement_ensemble import (
    single_pass_decision,
    entropy_weighted_decision,
    agreement_decision,
    get_four_views,
)


# =============================================================================
# Tests: single_pass_decision
# =============================================================================

class TestSinglePassDecision:
    def test_returns_original_view_pred(self):
        probs = {"original": np.array([0.1, 0.7, 0.1, 0.1]),
                 "histeq": np.array([0.8, 0.1, 0.05, 0.05]),
                 "series_norm": np.array([0.3, 0.3, 0.3, 0.1]),
                 "light_blur": np.array([0.2, 0.2, 0.2, 0.4])}
        pred, conf, abstained = single_pass_decision(probs)
        assert pred == 1  # argmax of original
        assert conf == pytest.approx(0.7)
        assert abstained is False

    def test_never_abstains(self):
        probs = {"original": np.array([0.25, 0.25, 0.25, 0.25]),
                 "histeq": np.array([0.25, 0.25, 0.25, 0.25]),
                 "series_norm": np.array([0.25, 0.25, 0.25, 0.25]),
                 "light_blur": np.array([0.25, 0.25, 0.25, 0.25])}
        _, _, abstained = single_pass_decision(probs)
        assert abstained is False


# =============================================================================
# Tests: entropy_weighted_decision
# =============================================================================

class TestEntropyWeightedDecision:
    def test_low_entropy_view_dominates(self):
        """A very confident view should dominate the weighted average."""
        probs = {
            "original": np.array([0.97, 0.01, 0.01, 0.01]),
            "histeq": np.array([0.25, 0.25, 0.25, 0.25]),
            "series_norm": np.array([0.25, 0.25, 0.25, 0.25]),
            "light_blur": np.array([0.25, 0.25, 0.25, 0.25]),
        }
        pred, conf, abstained = entropy_weighted_decision(probs)
        assert pred == 0  # class 0 dominates
        assert conf > 0.5
        assert abstained is False

    def test_never_abstains(self):
        probs = {
            "original": np.array([0.4, 0.3, 0.2, 0.1]),
            "histeq": np.array([0.1, 0.4, 0.3, 0.2]),
            "series_norm": np.array([0.2, 0.1, 0.4, 0.3]),
            "light_blur": np.array([0.3, 0.2, 0.1, 0.4]),
        }
        _, _, abstained = entropy_weighted_decision(probs)
        assert abstained is False

    def test_unanimous_views(self):
        """When all views agree, entropy-weighted should give same class."""
        probs = {
            "original": np.array([0.9, 0.05, 0.03, 0.02]),
            "histeq": np.array([0.85, 0.05, 0.05, 0.05]),
            "series_norm": np.array([0.88, 0.04, 0.04, 0.04]),
            "light_blur": np.array([0.92, 0.03, 0.03, 0.02]),
        }
        pred, _, _ = entropy_weighted_decision(probs)
        assert pred == 0


# =============================================================================
# Tests: agreement_decision
# =============================================================================

class TestAgreementDecision:
    def test_all_agree_accept(self):
        """4/4 agree → accept, no abstention."""
        probs = {
            "original": np.array([0.9, 0.05, 0.03, 0.02]),
            "histeq": np.array([0.85, 0.05, 0.05, 0.05]),
            "series_norm": np.array([0.88, 0.04, 0.04, 0.04]),
            "light_blur": np.array([0.80, 0.10, 0.05, 0.05]),
        }
        pred, conf, abstained = agreement_decision(probs, agree_threshold=3)
        assert pred == 0
        assert abstained is False
        assert conf > 0.0

    def test_three_agree_accept(self):
        """3/4 agree → accept with threshold=3."""
        probs = {
            "original": np.array([0.9, 0.05, 0.03, 0.02]),
            "histeq": np.array([0.85, 0.05, 0.05, 0.05]),
            "series_norm": np.array([0.88, 0.04, 0.04, 0.04]),
            "light_blur": np.array([0.05, 0.05, 0.05, 0.85]),  # disagrees
        }
        pred, conf, abstained = agreement_decision(probs, agree_threshold=3)
        assert pred == 0
        assert abstained is False

    def test_two_two_split_abstain(self):
        """2/2 split → abstain with threshold=3."""
        probs = {
            "original": np.array([0.9, 0.05, 0.03, 0.02]),
            "histeq": np.array([0.85, 0.05, 0.05, 0.05]),
            "series_norm": np.array([0.05, 0.85, 0.05, 0.05]),
            "light_blur": np.array([0.05, 0.80, 0.10, 0.05]),
        }
        pred, conf, abstained = agreement_decision(probs, agree_threshold=3)
        assert abstained is True
        assert conf == 0.0

    def test_all_disagree_abstain(self):
        """All different → abstain."""
        probs = {
            "original": np.array([0.9, 0.03, 0.04, 0.03]),
            "histeq": np.array([0.03, 0.9, 0.04, 0.03]),
            "series_norm": np.array([0.03, 0.04, 0.9, 0.03]),
            "light_blur": np.array([0.03, 0.03, 0.04, 0.9]),
        }
        _, _, abstained = agreement_decision(probs, agree_threshold=3)
        assert abstained is True

    def test_threshold_4_requires_unanimity(self):
        """threshold=4 requires all 4 to agree."""
        probs = {
            "original": np.array([0.9, 0.05, 0.03, 0.02]),
            "histeq": np.array([0.85, 0.05, 0.05, 0.05]),
            "series_norm": np.array([0.88, 0.04, 0.04, 0.04]),
            "light_blur": np.array([0.05, 0.85, 0.05, 0.05]),  # disagrees
        }
        _, _, abstained = agreement_decision(probs, agree_threshold=4)
        assert abstained is True

    def test_conf_is_best_among_agreeing(self):
        """Confidence should be the max among agreeing views."""
        probs = {
            "original": np.array([0.95, 0.02, 0.02, 0.01]),
            "histeq": np.array([0.80, 0.10, 0.05, 0.05]),
            "series_norm": np.array([0.70, 0.10, 0.10, 0.10]),
            "light_blur": np.array([0.05, 0.85, 0.05, 0.05]),
        }
        _, conf, _ = agreement_decision(probs, agree_threshold=3)
        assert conf == pytest.approx(0.95)  # max of 0.95, 0.80, 0.70


# =============================================================================
# Tests: get_four_views
# =============================================================================

class TestGetFourViews:
    def test_returns_four_views(self):
        img = np.random.randint(0, 256, (224, 224), dtype=np.uint8)
        views = get_four_views(img)
        assert len(views) == 4
        assert set(views.keys()) == {"original", "histeq", "series_norm",
                                      "light_blur"}

    def test_all_same_shape(self):
        img = np.random.randint(0, 256, (224, 224), dtype=np.uint8)
        views = get_four_views(img)
        for name, v in views.items():
            assert v.shape == (224, 224), f"{name} has wrong shape"
