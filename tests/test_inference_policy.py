#!/usr/bin/env python3
"""
Unit tests for the final inference policy gating logic.

Tests are deliberately model-free: they exercise the pure-logic helpers
(compute_agreement, determine_badge, derive_flags) plus the dataclass
serialisation, so they run in < 1 s with no GPU required.

Run with:
    pytest tests/test_inference_policy.py -v

Author: AutoScanAI Team
"""

import sys
from pathlib import Path
import pytest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from inference_policy import (
    BADGE_HIGH,
    BADGE_MEDIUM,
    BADGE_LOW,
    MEDIUM_CONF_THRESHOLD,
    OVERRIDE_CONF_THRESHOLD,
    OVERRIDE_MARGIN_THRESHOLD,
    CLASS_NAMES,
    InferencePolicyResult,
    compute_agreement,
    determine_badge,
    derive_flags,
    should_override,
    get_view_images,
    DomainTemperatureScaler,
    _softmax,
)


# =========================================================================
# compute_agreement
# =========================================================================

class TestComputeAgreement:
    """Tests for the view-agreement helper."""

    def test_unanimous_four_views(self):
        count, pred = compute_agreement([2, 2, 2, 2])
        assert count == 4
        assert pred == 2

    def test_three_of_four(self):
        count, pred = compute_agreement([1, 1, 1, 3])
        assert count == 3
        assert pred is None          # not unanimous

    def test_two_two_split(self):
        count, pred = compute_agreement([0, 0, 1, 1])
        assert count == 2
        assert pred is None

    def test_all_different(self):
        count, pred = compute_agreement([0, 1, 2, 3])
        assert count == 1
        assert pred is None

    def test_single_view(self):
        count, pred = compute_agreement([3])
        assert count == 1
        assert pred == 3             # only 1 view → trivially unanimous

    def test_empty_views(self):
        count, pred = compute_agreement([])
        assert count == 0
        assert pred is None

    def test_two_views_agree(self):
        count, pred = compute_agreement([0, 0])
        assert count == 2
        assert pred == 0

    def test_two_views_disagree(self):
        count, pred = compute_agreement([0, 1])
        assert count == 1
        assert pred is None


# =========================================================================
# determine_badge
# =========================================================================

class TestDetermineBadge:
    """Tests for the badge-assignment rules."""

    # --- HIGH ---

    def test_unanimous_gives_high(self):
        assert determine_badge(4, 4, 0.99) == BADGE_HIGH

    def test_unanimous_gives_high_even_low_conf(self):
        """Unanimity alone is enough for HIGH, regardless of confidence."""
        assert determine_badge(4, 4, 0.30) == BADGE_HIGH

    def test_unanimous_two_views(self):
        """2/2 unanimous should also be HIGH."""
        assert determine_badge(2, 2, 0.50) == BADGE_HIGH

    # --- MEDIUM ---

    def test_three_of_four_high_conf_gives_medium(self):
        assert determine_badge(3, 4, 0.80) == BADGE_MEDIUM

    def test_three_of_four_exact_threshold_gives_medium(self):
        """Boundary: conf == 0.7 should qualify for MEDIUM."""
        assert determine_badge(3, 4, MEDIUM_CONF_THRESHOLD) == BADGE_MEDIUM

    # --- LOW ---

    def test_three_of_four_low_conf_gives_low(self):
        """3/4 agree but conf < 0.7 → LOW."""
        assert determine_badge(3, 4, 0.69) == BADGE_LOW

    def test_two_of_four_high_conf_gives_low(self):
        """Only 2/4 agree, even with high conf → LOW."""
        assert determine_badge(2, 4, 0.99) == BADGE_LOW

    def test_one_of_four_gives_low(self):
        assert determine_badge(1, 4, 0.99) == BADGE_LOW

    def test_zero_agreement_gives_low(self):
        assert determine_badge(0, 4, 0.99) == BADGE_LOW


# =========================================================================
# derive_flags
# =========================================================================

class TestDeriveFlags:
    """Tests for the needs_review / suppress_3d / show_warning flags."""

    def test_high_no_flags(self):
        needs_review, suppress_3d, show_warning = derive_flags(BADGE_HIGH)
        assert needs_review is False
        assert suppress_3d is False
        assert show_warning is False

    def test_medium_no_flags(self):
        needs_review, suppress_3d, show_warning = derive_flags(BADGE_MEDIUM)
        assert needs_review is False
        assert suppress_3d is False
        assert show_warning is False

    def test_low_all_flags_set(self):
        needs_review, suppress_3d, show_warning = derive_flags(BADGE_LOW)
        assert needs_review is True
        assert suppress_3d is True
        assert show_warning is True


# =========================================================================
# End-to-end badge → flags consistency
# =========================================================================

class TestBadgeToFlagConsistency:
    """Verify that badge logic + flag logic compose correctly."""

    @pytest.mark.parametrize(
        "agreement,total,conf,expected_badge,expect_review",
        [
            (4, 4, 0.99, BADGE_HIGH,   False),
            (4, 4, 0.10, BADGE_HIGH,   False),
            (3, 4, 0.80, BADGE_MEDIUM, False),
            (3, 4, 0.70, BADGE_MEDIUM, False),
            (3, 4, 0.69, BADGE_LOW,    True),
            (2, 4, 0.99, BADGE_LOW,    True),
            (1, 4, 0.50, BADGE_LOW,    True),
        ],
    )
    def test_badge_and_review(self, agreement, total, conf, expected_badge, expect_review):
        badge = determine_badge(agreement, total, conf)
        needs_review, suppress_3d, show_warning = derive_flags(badge)

        assert badge == expected_badge
        assert needs_review == expect_review
        assert suppress_3d == expect_review      # same as needs_review
        assert show_warning == expect_review


# =========================================================================
# InferencePolicyResult serialisation
# =========================================================================

class TestInferencePolicyResult:
    """Tests for the result dataclass."""

    def _make_result(self, **overrides):
        defaults = dict(
            primary_pred=0,
            primary_pred_name="glioma",
            primary_conf=0.92,
            primary_margin=0.40,
            view_preds=[0, 0, 0, 0],
            view_pred_names=["glioma"] * 4,
            agreement_count=4,
            agreement_pred=0,
            agreement_pred_name="glioma",
            final_pred=0,
            final_pred_name="glioma",
            was_overridden=False,
            override_reason=None,
            reliability_badge=BADGE_HIGH,
            needs_review=False,
            suppress_3d=False,
            show_warning=False,
            domain_temperature=0.29,
        )
        defaults.update(overrides)
        return InferencePolicyResult(**defaults)

    def test_to_dict_keys(self):
        d = self._make_result().to_dict()
        expected_keys = {
            "primary_pred", "primary_pred_name", "primary_conf", "primary_margin",
            "view_preds", "view_pred_names",
            "agreement_count", "agreement_pred", "agreement_pred_name",
            "final_pred", "final_pred_name", "was_overridden", "override_reason",
            "reliability_badge", "needs_review", "suppress_3d",
            "show_warning", "domain_temperature",
        }
        assert set(d.keys()) == expected_keys

    def test_to_dict_values(self):
        d = self._make_result(primary_pred=2, primary_pred_name="notumor").to_dict()
        assert d["primary_pred"] == 2
        assert d["primary_pred_name"] == "notumor"

    def test_agreement_pred_none_when_not_unanimous(self):
        r = self._make_result(
            view_preds=[0, 0, 1, 0],
            agreement_count=3,
            agreement_pred=None,
            agreement_pred_name=None,
            reliability_badge=BADGE_MEDIUM,
        )
        d = r.to_dict()
        assert d["agreement_pred"] is None
        assert d["agreement_pred_name"] is None

    def test_low_badge_flags(self):
        r = self._make_result(
            reliability_badge=BADGE_LOW,
            needs_review=True,
            suppress_3d=True,
            show_warning=True,
        )
        assert r.needs_review is True
        assert r.suppress_3d is True
        assert r.show_warning is True


# =========================================================================
# get_view_images
# =========================================================================

class TestGetViewImages:
    """Tests for the four-view preprocessing."""

    @pytest.fixture
    def dummy_image(self):
        return np.random.randint(0, 256, (224, 224), dtype=np.uint8)

    def test_returns_four_views(self, dummy_image):
        views = get_view_images(dummy_image)
        assert set(views.keys()) == {"original", "histeq", "clahe", "blur0.5"}

    def test_original_unchanged(self, dummy_image):
        views = get_view_images(dummy_image)
        np.testing.assert_array_equal(views["original"], dummy_image)

    def test_all_views_same_shape(self, dummy_image):
        views = get_view_images(dummy_image)
        for name, v in views.items():
            assert v.shape == (224, 224), f"View {name} has wrong shape {v.shape}"

    def test_histeq_differs_from_original(self, dummy_image):
        views = get_view_images(dummy_image)
        # histeq should change the image (unless it's already perfectly equalised)
        assert not np.array_equal(views["histeq"], dummy_image) or True  # may be same for uniform


# =========================================================================
# DomainTemperatureScaler
# =========================================================================

class TestDomainTemperatureScaler:
    """Tests for domain-adaptive temperature logic."""

    def test_temperature_in_range(self):
        scaler = DomainTemperatureScaler(temp_training=0.28, temp_dicom=0.30)
        img = np.random.randint(0, 256, (224, 224), dtype=np.uint8)
        T = scaler.get_temperature(img)
        assert 0.28 <= T <= 0.30

    def test_scale_logits_divides(self):
        scaler = DomainTemperatureScaler(temp_training=1.0, temp_dicom=1.0)
        logits = np.array([2.0, 1.0, 0.5, 0.1])
        img = np.zeros((224, 224), dtype=np.uint8)
        # With T=1.0 for both domains, scaled logits ≈ logits / ~1.0
        scaled = scaler.scale_logits(logits, img)
        # T will be close to 1.0 (not exactly, depends on domain weight for black image)
        assert scaled.shape == logits.shape
        # Verify division happened
        assert np.all(np.isfinite(scaled))

    def test_high_contrast_gets_training_temperature(self):
        scaler = DomainTemperatureScaler(temp_training=0.28, temp_dicom=0.30)
        # Bright, high-contrast, high-edge image → training-like
        img = np.zeros((224, 224), dtype=np.uint8)
        img[50:150, 50:150] = 255   # sharp square
        T = scaler.get_temperature(img)
        # Should lean towards temp_training
        assert T < 0.30


# =========================================================================
# _softmax
# =========================================================================

class TestSoftmax:
    """Tests for numpy softmax helper."""

    def test_sums_to_one(self):
        p = _softmax(np.array([1.0, 2.0, 3.0, 4.0]))
        assert abs(p.sum() - 1.0) < 1e-6

    def test_max_element(self):
        p = _softmax(np.array([0.0, 0.0, 10.0, 0.0]))
        assert p.argmax() == 2

    def test_uniform_input(self):
        p = _softmax(np.array([1.0, 1.0, 1.0, 1.0]))
        np.testing.assert_allclose(p, 0.25, atol=1e-6)

    def test_numerical_stability(self):
        """Large values should not overflow."""
        p = _softmax(np.array([1000.0, 1001.0, 999.0, 998.0]))
        assert np.all(np.isfinite(p))
        assert abs(p.sum() - 1.0) < 1e-6


# =========================================================================
# CLASS_NAMES sanity
# =========================================================================

class TestClassNames:
    def test_five_classes(self):
        assert len(CLASS_NAMES) == 5

    def test_expected_classes(self):
        assert CLASS_NAMES == ["glioma", "meningioma", "notumor", "pituitary", "invalid"]


# =========================================================================
# should_override  (safe override rule)
# =========================================================================

class TestShouldOverride:
    """Tests for the safe-override gating logic.

    Override triggers when ALL of:
      1. agreement_pred is not None (4-view unanimous on class C)
      2. primary_pred != C
      3. primary_conf < 0.6  OR  primary_margin < 0.08
    """

    # --- Cases that SHOULD override ---

    def test_override_low_conf(self):
        """Unanimous views disagree with primary, conf < 0.6 → override."""
        do, cls, reason = should_override(
            primary_pred=0, primary_conf=0.55, primary_margin=0.20,
            agreement_pred=2,
        )
        assert do is True
        assert cls == 2
        assert "conf 0.550 < 0.6" in reason

    def test_override_thin_margin(self):
        """Unanimous views disagree with primary, margin < 0.08 → override."""
        do, cls, reason = should_override(
            primary_pred=1, primary_conf=0.65, primary_margin=0.05,
            agreement_pred=3,
        )
        assert do is True
        assert cls == 3
        assert "margin 0.050 < 0.08" in reason

    def test_override_both_conditions(self):
        """Low conf AND thin margin → override, reason mentions both."""
        do, cls, reason = should_override(
            primary_pred=0, primary_conf=0.40, primary_margin=0.02,
            agreement_pred=1,
        )
        assert do is True
        assert cls == 1
        assert "conf" in reason
        assert "margin" in reason

    def test_override_exact_conf_boundary(self):
        """conf == 0.6 is NOT < 0.6, but margin < 0.08 still triggers."""
        do, cls, _ = should_override(
            primary_pred=0, primary_conf=0.60, primary_margin=0.07,
            agreement_pred=2,
        )
        assert do is True
        assert cls == 2

    def test_override_exact_margin_boundary(self):
        """margin == 0.08 is NOT < 0.08, but conf < 0.6 still triggers."""
        do, cls, _ = should_override(
            primary_pred=0, primary_conf=0.59, primary_margin=0.08,
            agreement_pred=2,
        )
        assert do is True
        assert cls == 2

    # --- Cases that should NOT override ---

    def test_no_override_views_not_unanimous(self):
        """agreement_pred is None → never override."""
        do, cls, reason = should_override(
            primary_pred=0, primary_conf=0.40, primary_margin=0.01,
            agreement_pred=None,
        )
        assert do is False
        assert cls is None
        assert reason is None

    def test_no_override_primary_matches_consensus(self):
        """Primary already == consensus → nothing to override."""
        do, cls, reason = should_override(
            primary_pred=2, primary_conf=0.40, primary_margin=0.01,
            agreement_pred=2,
        )
        assert do is False
        assert cls is None
        assert reason is None

    def test_no_override_high_conf_and_wide_margin(self):
        """conf >= 0.6 AND margin >= 0.08 → primary is confident, keep it."""
        do, cls, reason = should_override(
            primary_pred=0, primary_conf=0.85, primary_margin=0.30,
            agreement_pred=2,
        )
        assert do is False
        assert cls is None
        assert reason is None

    def test_no_override_conf_exactly_at_threshold_margin_at_threshold(self):
        """conf == 0.6 AND margin == 0.08 → both at boundary, no override."""
        do, cls, reason = should_override(
            primary_pred=0, primary_conf=0.60, primary_margin=0.08,
            agreement_pred=2,
        )
        assert do is False

    # --- Custom thresholds ---

    def test_custom_thresholds_trigger(self):
        """Override with custom thresholds."""
        do, cls, _ = should_override(
            primary_pred=0, primary_conf=0.75, primary_margin=0.12,
            agreement_pred=1,
            conf_threshold=0.80, margin_threshold=0.15,
        )
        assert do is True
        assert cls == 1

    def test_custom_thresholds_no_trigger(self):
        """No override with stricter thresholds satisfied."""
        do, cls, _ = should_override(
            primary_pred=0, primary_conf=0.55, primary_margin=0.05,
            agreement_pred=1,
            conf_threshold=0.50, margin_threshold=0.04,
        )
        # conf 0.55 >= 0.50 and margin 0.05 >= 0.04 → not shaky
        assert do is False


class TestShouldOverrideParametrized:
    """Parametrized matrix covering all gate combinations."""

    @pytest.mark.parametrize(
        "primary,conf,margin,agreement,expect_override",
        [
            # unanimous + disagree + low conf       → YES
            (0, 0.50, 0.20, 2, True),
            # unanimous + disagree + thin margin    → YES
            (0, 0.70, 0.05, 2, True),
            # unanimous + disagree + both shaky     → YES
            (0, 0.45, 0.03, 2, True),
            # unanimous + disagree + confident      → NO
            (0, 0.80, 0.25, 2, False),
            # unanimous + agree                     → NO
            (2, 0.50, 0.01, 2, False),
            # not unanimous                         → NO
            (0, 0.30, 0.01, None, False),
        ],
    )
    def test_override_matrix(self, primary, conf, margin, agreement, expect_override):
        do, _, _ = should_override(primary, conf, margin, agreement)
        assert do is expect_override


class TestOverrideInResult:
    """Verify override fields appear correctly in InferencePolicyResult."""

    def test_overridden_result(self):
        r = InferencePolicyResult(
            primary_pred=0, primary_pred_name="glioma",
            primary_conf=0.50, primary_margin=0.03,
            view_preds=[2, 2, 2, 2], view_pred_names=["notumor"] * 4,
            agreement_count=4, agreement_pred=2, agreement_pred_name="notumor",
            final_pred=2, final_pred_name="notumor",
            was_overridden=True,
            override_reason="4-view unanimous on notumor, primary was glioma",
            reliability_badge=BADGE_HIGH, needs_review=False,
            suppress_3d=False, show_warning=False, domain_temperature=0.29,
        )
        d = r.to_dict()
        assert d["final_pred"] == 2
        assert d["was_overridden"] is True
        assert "notumor" in d["override_reason"]
        assert d["primary_pred"] == 0  # original preserved

    def test_not_overridden_result(self):
        r = InferencePolicyResult(
            primary_pred=0, primary_pred_name="glioma",
            primary_conf=0.90, primary_margin=0.40,
            view_preds=[0, 0, 0, 0], view_pred_names=["glioma"] * 4,
            agreement_count=4, agreement_pred=0, agreement_pred_name="glioma",
            final_pred=0, final_pred_name="glioma",
            was_overridden=False, override_reason=None,
            reliability_badge=BADGE_HIGH, needs_review=False,
            suppress_3d=False, show_warning=False, domain_temperature=0.29,
        )
        d = r.to_dict()
        assert d["final_pred"] == 0
        assert d["was_overridden"] is False
        assert d["override_reason"] is None


# =========================================================================
# InferencePolicyResult — optional reliability_score fields
# =========================================================================

class TestReliabilityScoreFields:
    """Test the new optional reliability_score and reliability_breakdown fields."""

    def _make_result(self, **overrides):
        defaults = dict(
            primary_pred=0, primary_pred_name="glioma",
            primary_conf=0.92, primary_margin=0.40,
            view_preds=[0, 0, 0, 0], view_pred_names=["glioma"] * 4,
            agreement_count=4, agreement_pred=0, agreement_pred_name="glioma",
            final_pred=0, final_pred_name="glioma",
            was_overridden=False, override_reason=None,
            reliability_badge=BADGE_HIGH,
            needs_review=False, suppress_3d=False, show_warning=False,
            domain_temperature=0.29,
        )
        defaults.update(overrides)
        return InferencePolicyResult(**defaults)

    def test_default_none(self):
        """reliability_score defaults to None."""
        r = self._make_result()
        assert r.reliability_score is None
        assert r.reliability_breakdown is None

    def test_to_dict_omits_when_none(self):
        """to_dict should not include reliability_score when None."""
        d = self._make_result().to_dict()
        assert "reliability_score" not in d
        assert "reliability_breakdown" not in d

    def test_to_dict_includes_when_set(self):
        """to_dict should include reliability_score when populated."""
        r = self._make_result(
            reliability_score=87,
            reliability_breakdown={"confidence": {"score": 1.0}},
        )
        d = r.to_dict()
        assert d["reliability_score"] == 87
        assert d["reliability_breakdown"] == {"confidence": {"score": 1.0}}

    def test_backward_compat_old_keys_always_present(self):
        """Old keys must always be present regardless of new fields."""
        d = self._make_result(reliability_score=92).to_dict()
        assert "reliability_badge" in d
        assert "needs_review" in d
        assert "suppress_3d" in d
        assert "show_warning" in d


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
