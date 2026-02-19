#!/usr/bin/env python3
"""
Tests for Anatomical Sanity Checks
====================================

Tests:
  - check_skull_edge_overlap
  - check_cam_center_in_brain
  - check_tumor_area_range
  - check_cam_fragmentation
  - run_anatomical_sanity_checks (aggregator)

Run with:
    pytest tests/test_anatomical_sanity.py -v

Author: AutoScanAI Team
"""

import sys
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from anatomical_sanity import (
    check_skull_edge_overlap,
    check_cam_center_in_brain,
    check_tumor_area_range,
    check_cam_fragmentation,
    run_anatomical_sanity_checks,
    AnatomicalCheckResult,
    AnatomicalSanityResult,
    AnatomicalThresholds,
    load_tuned_thresholds,
    NOTUMOR_CLASS_IDX,
)


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def brain_mask_224():
    """Elliptical brain mask on 224x224 image."""
    size = 224
    y, x = np.ogrid[:size, :size]
    c = size // 2
    mask = ((x - c) ** 2 / 80 ** 2 + (y - c) ** 2 / 90 ** 2) < 1.0
    return mask


@pytest.fixture
def center_cam(brain_mask_224):
    """Gaussian CAM blob centered well inside the brain."""
    size = 224
    c = size // 2
    y, x = np.ogrid[:size, :size]
    cam = np.exp(-((x - c) ** 2 + (y - c) ** 2) / (2 * 20 ** 2))
    return cam.astype(np.float32)


@pytest.fixture
def edge_cam(brain_mask_224):
    """CAM blob right at the skull boundary (mostly outside brain)."""
    size = 224
    y, x = np.ogrid[:size, :size]
    # Place center at the top edge of the brain mask (~row 22)
    cam = np.exp(-((x - 112) ** 2 + (y - 22) ** 2) / (2 * 25 ** 2))
    return cam.astype(np.float32)


@pytest.fixture
def corner_cam():
    """CAM blob in the corner, far outside brain."""
    size = 224
    y, x = np.ogrid[:size, :size]
    cam = np.exp(-((x - 10) ** 2 + (y - 10) ** 2) / (2 * 15 ** 2))
    return cam.astype(np.float32)


# =============================================================================
# Tests: check_skull_edge_overlap
# =============================================================================

class TestCheckSkullEdgeOverlap:
    def test_no_cam_activation_passes(self, brain_mask_224):
        cam = np.zeros((224, 224), dtype=np.float32)
        result = check_skull_edge_overlap(cam, brain_mask_224)
        assert result.passed is True
        assert result.severity == "pass"

    def test_center_cam_passes(self, brain_mask_224, center_cam):
        result = check_skull_edge_overlap(center_cam, brain_mask_224)
        assert result.passed is True
        assert result.severity == "pass"
        assert result.value < 0.15

    def test_edge_cam_flags(self, brain_mask_224, edge_cam):
        result = check_skull_edge_overlap(edge_cam, brain_mask_224)
        # Edge CAM should have significant skull zone overlap
        assert result.severity in ("warning", "fail")
        assert result.passed is False

    def test_far_corner_cam_passes_skull_check(self, brain_mask_224, corner_cam):
        """CAM far from brain doesn't overlap skull zone (caught by other checks)."""
        result = check_skull_edge_overlap(corner_cam, brain_mask_224)
        # Skull zone only surrounds the brain boundary — a far corner
        # CAM has negligible overlap.  The center-outside-brain check
        # catches this case instead.
        assert result.severity == "pass"

    def test_size_mismatch_handled(self, brain_mask_224, center_cam):
        """Brain mask and CAM with different sizes should work."""
        small_mask = brain_mask_224[::2, ::2]  # 112x112
        result = check_skull_edge_overlap(center_cam, small_mask)
        assert result.passed is True
        assert result.severity == "pass"

    def test_custom_thresholds(self, brain_mask_224, center_cam):
        result = check_skull_edge_overlap(
            center_cam, brain_mask_224,
            warning_threshold=0.001, critical_threshold=0.002,
        )
        # With extremely tight thresholds, even a small overlap warns
        assert result.name == "skull_edge_overlap"


# =============================================================================
# Tests: check_cam_center_in_brain
# =============================================================================

class TestCheckCamCenterInBrain:
    def test_center_inside_passes(self, brain_mask_224, center_cam):
        result = check_cam_center_in_brain(center_cam, brain_mask_224)
        assert result.passed is True
        assert result.severity == "pass"
        assert result.value == 1.0

    def test_center_outside_fails(self, brain_mask_224, corner_cam):
        result = check_cam_center_in_brain(corner_cam, brain_mask_224)
        assert result.passed is False
        assert result.severity == "fail"
        assert result.value == 0.0
        assert "OUTSIDE" in result.message

    def test_empty_cam_passes(self, brain_mask_224):
        cam = np.zeros((224, 224), dtype=np.float32)
        result = check_cam_center_in_brain(cam, brain_mask_224)
        assert result.passed is True
        assert result.severity == "pass"

    def test_size_mismatch_handled(self, brain_mask_224, center_cam):
        small_mask = brain_mask_224[::2, ::2]
        result = check_cam_center_in_brain(center_cam, small_mask)
        assert result.passed is True

    def test_threshold_affects_center(self, brain_mask_224):
        """With high threshold, only strong activation contributes."""
        cam = np.zeros((224, 224), dtype=np.float32)
        # Strong activation inside brain
        cam[112, 112] = 1.0
        # Weak activation outside brain
        cam[5, 5] = 0.1
        result = check_cam_center_in_brain(cam, brain_mask_224, threshold=0.5)
        # Only the strong activation counts → center inside brain
        assert result.passed is True


# =============================================================================
# Tests: check_tumor_area_range
# =============================================================================

class TestCheckTumorAreaRange:
    def test_normal_ratio_passes(self, brain_mask_224):
        """~5% tumor area should pass."""
        brain_area = brain_mask_224.sum()
        cam = np.zeros((224, 224), dtype=np.float32)
        # Fill ~5% of brain area with high activation
        ys, xs = np.where(brain_mask_224)
        n_fill = int(brain_area * 0.05)
        for i in range(min(n_fill, len(ys))):
            cam[ys[i], xs[i]] = 0.8
        result = check_tumor_area_range(cam, brain_mask_224)
        assert result.passed is True
        assert result.severity == "pass"

    def test_too_small_warns(self, brain_mask_224):
        """Tiny tumor area should warn."""
        cam = np.zeros((224, 224), dtype=np.float32)
        # Just a few pixels above threshold
        cam[112, 112] = 0.8
        cam[112, 113] = 0.8
        result = check_tumor_area_range(cam, brain_mask_224)
        assert result.severity == "warning"
        assert "too small" in result.message.lower()

    def test_too_large_fails(self, brain_mask_224):
        """Huge tumor area should fail."""
        # Fill 60% of brain with activation
        cam = np.zeros((224, 224), dtype=np.float32)
        cam[brain_mask_224] = 0.8
        # Keep only 60%
        ys, xs = np.where(brain_mask_224)
        keep = int(len(ys) * 0.60)
        mask_60 = np.zeros_like(cam)
        for i in range(keep):
            mask_60[ys[i], xs[i]] = 1.0
        cam = cam * mask_60
        result = check_tumor_area_range(cam, brain_mask_224)
        assert result.severity == "fail"
        assert "implausibly large" in result.message.lower()

    def test_large_warns(self, brain_mask_224):
        """35% should warn."""
        cam = np.zeros((224, 224), dtype=np.float32)
        ys, xs = np.where(brain_mask_224)
        brain_area = len(ys)
        keep = int(brain_area * 0.35)
        for i in range(keep):
            cam[ys[i], xs[i]] = 0.8
        result = check_tumor_area_range(cam, brain_mask_224)
        assert result.severity == "warning"

    def test_no_tumor_passes(self, brain_mask_224):
        """No pixels above threshold should pass (no tumor detected)."""
        cam = np.full((224, 224), 0.1, dtype=np.float32)
        result = check_tumor_area_range(cam, brain_mask_224)
        assert result.passed is True
        assert result.severity == "pass"

    def test_empty_brain_fails(self):
        """Empty brain mask should fail."""
        cam = np.ones((224, 224), dtype=np.float32) * 0.8
        empty_mask = np.zeros((224, 224), dtype=bool)
        result = check_tumor_area_range(cam, empty_mask)
        assert result.severity == "fail"
        assert "empty" in result.message.lower()


# =============================================================================
# Tests: check_cam_fragmentation
# =============================================================================

class TestCheckCamFragmentation:
    def test_single_component_passes(self, brain_mask_224, center_cam):
        result = check_cam_fragmentation(center_cam, brain_mask_224)
        assert result.passed is True
        assert result.severity == "pass"

    def test_many_components_fails(self, brain_mask_224):
        """10 scattered blobs should fail (>= 8)."""
        cam = np.zeros((224, 224), dtype=np.float32)
        ys, xs = np.where(brain_mask_224)
        # Place 10 blobs of size ~8x8 scattered inside brain
        np.random.seed(42)
        indices = np.random.choice(len(ys), 10, replace=False)
        for idx in indices:
            cy, cx = ys[idx], xs[idx]
            for dy in range(-4, 4):
                for dx in range(-4, 4):
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < 224 and 0 <= nx < 224:
                        cam[ny, nx] = 0.8
        result = check_cam_fragmentation(cam, brain_mask_224, min_area_px=10)
        assert result.severity in ("warning", "fail")
        assert result.passed is False

    def test_moderate_components_warns(self, brain_mask_224):
        """5-7 components should warn."""
        cam = np.zeros((224, 224), dtype=np.float32)
        # Place 6 well-separated blobs
        positions = [(60, 60), (60, 160), (112, 112),
                     (160, 60), (160, 160), (90, 130)]
        for cy, cx in positions:
            for dy in range(-5, 5):
                for dx in range(-5, 5):
                    ny, nx = cy + dy, cx + dx
                    if 0 <= ny < 224 and 0 <= nx < 224:
                        cam[ny, nx] = 0.8
        result = check_cam_fragmentation(cam, brain_mask_224, min_area_px=10)
        # Should have ~5-6 components → warning
        assert result.severity in ("warning", "fail")

    def test_tiny_components_filtered(self, brain_mask_224):
        """Many tiny (<50px) components should be filtered out."""
        cam = np.zeros((224, 224), dtype=np.float32)
        # Single large blob in center
        y, x = np.ogrid[:224, :224]
        cam += np.exp(-((x - 112) ** 2 + (y - 112) ** 2) / (2 * 20 ** 2))
        # Scatter tiny 1-pixel dots
        np.random.seed(42)
        for _ in range(20):
            r, c = np.random.randint(40, 180, 2)
            cam[r, c] = 0.8
        result = check_cam_fragmentation(cam, brain_mask_224, min_area_px=50)
        # Tiny dots should be filtered, leaving ~1 large component
        assert result.passed is True

    def test_no_tumor_components_passes(self, brain_mask_224):
        """No activation above threshold → pass."""
        cam = np.full((224, 224), 0.1, dtype=np.float32)
        result = check_cam_fragmentation(cam, brain_mask_224)
        assert result.passed is True


# =============================================================================
# Tests: run_anatomical_sanity_checks (aggregator)
# =============================================================================

class TestRunAnatomicalSanityChecks:
    def test_all_good_passes(self, brain_mask_224, center_cam):
        result = run_anatomical_sanity_checks(center_cam, brain_mask_224)
        assert result.num_failures == 0
        assert result.worst_severity in ("pass", "warning")

    def test_bad_cam_multiple_failures(self, brain_mask_224, corner_cam):
        """Corner CAM should fail multiple checks."""
        result = run_anatomical_sanity_checks(corner_cam, brain_mask_224)
        assert result.num_failures >= 1
        assert result.worst_severity == "fail"
        assert result.all_passed is False

    def test_skip_area_for_notumor(self, brain_mask_224, center_cam):
        """For notumor class, tumor area check should be skipped."""
        result = run_anatomical_sanity_checks(
            center_cam, brain_mask_224,
            predicted_class=NOTUMOR_CLASS_IDX,
        )
        check_names = [c.name for c in result.checks]
        assert "tumor_area_range" not in check_names
        # Should still have 3 checks
        assert len(result.checks) == 3

    def test_includes_all_four_checks(self, brain_mask_224, center_cam):
        """For tumor classes, all 4 checks should be present."""
        result = run_anatomical_sanity_checks(
            center_cam, brain_mask_224, predicted_class=0)
        check_names = [c.name for c in result.checks]
        assert "skull_edge_overlap" in check_names
        assert "cam_center_outside_brain" in check_names
        assert "tumor_area_range" in check_names
        assert "cam_fragmentation" in check_names

    def test_to_dict_serializable(self, brain_mask_224, center_cam):
        result = run_anatomical_sanity_checks(center_cam, brain_mask_224)
        d = result.to_dict()
        assert isinstance(d, dict)
        assert "all_passed" in d
        assert "checks" in d
        assert isinstance(d["checks"], list)
        # All values should be JSON-serializable
        import json
        json.dumps(d)  # Should not raise

    def test_failed_checks_property(self, brain_mask_224, corner_cam):
        result = run_anatomical_sanity_checks(corner_cam, brain_mask_224)
        for c in result.failed_checks:
            assert c.severity == "fail"

    def test_warning_checks_property(self, brain_mask_224):
        """Tiny tumor should produce a warning in area check."""
        cam = np.zeros((224, 224), dtype=np.float32)
        cam[112, 112] = 0.8
        cam[112, 113] = 0.8
        result = run_anatomical_sanity_checks(cam, brain_mask_224,
                                               predicted_class=0)
        # At least tumor_area_range should warn
        warning_names = [c.name for c in result.warning_checks]
        assert "tumor_area_range" in warning_names


# =============================================================================
# Tests: AnatomicalThresholds and load_tuned_thresholds
# =============================================================================

class TestAnatomicalThresholds:
    def test_defaults(self):
        t = AnatomicalThresholds()
        assert t.skull_overlap_warning == 0.15
        assert t.skull_overlap_critical == 0.30
        assert t.frag_warning == 5
        assert t.frag_critical == 8
        assert t.tumor_area_min_ratio == 0.005

    def test_custom_values(self):
        t = AnatomicalThresholds(
            skull_overlap_warning=0.27,
            frag_warning=3,
        )
        assert t.skull_overlap_warning == 0.27
        assert t.frag_warning == 3
        # Other fields should be defaults
        assert t.skull_overlap_critical == 0.30

    def test_to_dict(self):
        t = AnatomicalThresholds()
        d = t.to_dict()
        assert "skull_overlap_warning" in d
        assert "frag_critical" in d
        assert d["skull_overlap_warning"] == 0.15


class TestLoadTunedThresholds:
    def test_load_from_file(self, tmp_path):
        data = {
            "skull_edge_dilation_px": 10,
            "skull_overlap_warning": 0.27,
            "skull_overlap_critical": 0.54,
            "tumor_area_min_ratio": 0.035,
            "tumor_area_max_warning": 0.56,
            "tumor_area_max_critical": 0.71,
            "frag_warning": 3,
            "frag_critical": 6,
            "cam_threshold": 0.5,
        }
        import json
        path = tmp_path / "thresholds.json"
        path.write_text(json.dumps(data))

        t = load_tuned_thresholds(path)
        assert t.skull_overlap_warning == 0.27
        assert t.skull_overlap_critical == 0.54
        assert t.tumor_area_min_ratio == 0.035
        assert t.frag_warning == 3
        assert t.frag_critical == 6

    def test_missing_keys_use_defaults(self, tmp_path):
        data = {"skull_overlap_warning": 0.20}
        import json
        path = tmp_path / "thresholds.json"
        path.write_text(json.dumps(data))

        t = load_tuned_thresholds(path)
        assert t.skull_overlap_warning == 0.20
        # Missing keys should use defaults
        assert t.skull_overlap_critical == 0.30
        assert t.frag_warning == 5

    def test_file_not_found(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_tuned_thresholds(tmp_path / "nonexistent.json")

    def test_load_real_tuned_file(self):
        """Load actual tuned_thresholds.json if it exists."""
        real_path = ROOT / "baselines" / "v1" / "tuned_thresholds.json"
        if real_path.exists():
            t = load_tuned_thresholds(real_path)
            assert t.skull_overlap_warning > 0
            assert t.frag_warning >= 1
        else:
            pytest.skip("tuned_thresholds.json not generated yet")


class TestRunWithTunedThresholds:
    def test_tuned_thresholds_applied(self, brain_mask_224, center_cam):
        """Verify tuned thresholds are passed through to check functions."""
        t = AnatomicalThresholds(
            skull_overlap_warning=0.27,
            skull_overlap_critical=0.54,
            frag_warning=3,
            frag_critical=6,
        )
        result = run_anatomical_sanity_checks(
            center_cam, brain_mask_224,
            predicted_class=0, thresholds=t,
        )
        # Center cam should still pass with tuned thresholds (more lenient)
        assert result.worst_severity in ("pass", "warning")

    def test_strict_thresholds_catch_more(self, brain_mask_224, edge_cam):
        """Very strict thresholds should catch edge cam."""
        strict = AnatomicalThresholds(
            skull_overlap_warning=0.01,
            skull_overlap_critical=0.05,
            frag_warning=1,
            frag_critical=2,
        )
        result_strict = run_anatomical_sanity_checks(
            edge_cam, brain_mask_224,
            predicted_class=0, thresholds=strict,
        )
        # With strict thresholds, should catch more issues
        assert result_strict.num_failures + result_strict.num_warnings >= 1

    def test_none_thresholds_uses_defaults(self, brain_mask_224, center_cam):
        """None thresholds should behave like defaults."""
        result_default = run_anatomical_sanity_checks(
            center_cam, brain_mask_224, predicted_class=0,
        )
        result_none = run_anatomical_sanity_checks(
            center_cam, brain_mask_224, predicted_class=0,
            thresholds=None,
        )
        assert result_default.num_failures == result_none.num_failures
        assert result_default.num_warnings == result_none.num_warnings
