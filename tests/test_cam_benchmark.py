#!/usr/bin/env python3
"""
Tests for CAM Method Benchmark Utilities
==========================================

Tests:
  - score_compactness
  - score_center_alignment
  - score_brain_overlap
  - score_peakiness
  - score_cam_quality (composite)
  - CAMScores dataclass
  - BenchmarkResult dataclass

Run with:
    pytest tests/test_cam_benchmark.py -v

Author: AutoScanAI Team
"""

import sys
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cam_benchmark import (
    score_compactness,
    score_center_alignment,
    score_brain_overlap,
    score_peakiness,
    score_cam_quality,
    CAMScores,
    BenchmarkResult,
)


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def brain_mask():
    """Elliptical brain mask 224x224."""
    size = 224
    y, x = np.ogrid[:size, :size]
    c = size // 2
    mask = ((x - c) ** 2 / 80 ** 2 + (y - c) ** 2 / 90 ** 2) < 1.0
    return mask


@pytest.fixture
def center_blob():
    """Tight Gaussian blob at image center."""
    size = 224
    y, x = np.ogrid[:size, :size]
    c = size // 2
    cam = np.exp(-((x - c) ** 2 + (y - c) ** 2) / (2 * 12 ** 2))
    return (cam / cam.max()).astype(np.float32)


@pytest.fixture
def corner_blob():
    """Blob in the top-left corner."""
    size = 224
    y, x = np.ogrid[:size, :size]
    cam = np.exp(-((x - 15) ** 2 + (y - 15) ** 2) / (2 * 12 ** 2))
    return (cam / cam.max()).astype(np.float32)


@pytest.fixture
def uniform_cam():
    """Approximately uniform activation."""
    return np.ones((224, 224), dtype=np.float32) * 0.5


@pytest.fixture
def empty_cam():
    """All-zero CAM."""
    return np.zeros((224, 224), dtype=np.float32)


# =============================================================================
# Tests: score_compactness
# =============================================================================

class TestScoreCompactness:
    def test_compact_blob(self, center_blob):
        s = score_compactness(center_blob)
        assert s > 0.7  # tight blob → highly compact

    def test_uniform_low(self, uniform_cam):
        s = score_compactness(uniform_cam)
        assert s < 0.3  # uniform → not compact

    def test_compact_beats_uniform(self, center_blob, uniform_cam):
        assert score_compactness(center_blob) > score_compactness(uniform_cam)

    def test_empty_returns_zero(self, empty_cam):
        assert score_compactness(empty_cam) == 0.0

    def test_range_01(self, center_blob):
        s = score_compactness(center_blob)
        assert 0.0 <= s <= 1.0


# =============================================================================
# Tests: score_center_alignment
# =============================================================================

class TestScoreCenterAlignment:
    def test_center_blob_high(self, center_blob):
        s = score_center_alignment(center_blob)
        assert s > 0.9  # centered blob → high alignment

    def test_corner_blob_lower(self, corner_blob):
        s = score_center_alignment(corner_blob)
        assert s < 0.7  # corner → lower alignment

    def test_center_beats_corner(self, center_blob, corner_blob):
        assert (score_center_alignment(center_blob) >
                score_center_alignment(corner_blob))

    def test_with_brain_mask(self, center_blob, brain_mask):
        s = score_center_alignment(center_blob, brain_mask)
        assert s > 0.85  # center blob aligns with brain center

    def test_empty_returns_zero(self, empty_cam):
        assert score_center_alignment(empty_cam) == 0.0

    def test_range_01(self, center_blob, brain_mask):
        s = score_center_alignment(center_blob, brain_mask)
        assert 0.0 <= s <= 1.0


# =============================================================================
# Tests: score_brain_overlap
# =============================================================================

class TestScoreBrainOverlap:
    def test_center_blob_inside(self, center_blob, brain_mask):
        s = score_brain_overlap(center_blob, brain_mask)
        assert s > 0.85  # center blob is largely inside brain

    def test_corner_blob_outside(self, corner_blob, brain_mask):
        s = score_brain_overlap(corner_blob, brain_mask)
        assert s < 0.3  # corner blob is mostly outside brain

    def test_center_beats_corner(self, center_blob, corner_blob, brain_mask):
        assert (score_brain_overlap(center_blob, brain_mask) >
                score_brain_overlap(corner_blob, brain_mask))

    def test_full_mask_is_one(self, center_blob):
        full_mask = np.ones((224, 224), dtype=bool)
        s = score_brain_overlap(center_blob, full_mask)
        assert abs(s - 1.0) < 1e-4

    def test_empty_cam_returns_zero(self, empty_cam, brain_mask):
        assert score_brain_overlap(empty_cam, brain_mask) == 0.0

    def test_size_mismatch_resizes(self, center_blob):
        small_mask = np.ones((112, 112), dtype=bool)
        s = score_brain_overlap(center_blob, small_mask)
        assert abs(s - 1.0) < 1e-4  # full mask after resize


# =============================================================================
# Tests: score_peakiness
# =============================================================================

class TestScorePeakiness:
    def test_peaked_cam(self, center_blob):
        s = score_peakiness(center_blob)
        assert s > 0.3  # focused blob → peaky

    def test_uniform_low(self, uniform_cam):
        s = score_peakiness(uniform_cam)
        assert s < 0.2  # uniform → not peaky

    def test_peaked_beats_uniform(self, center_blob, uniform_cam):
        assert score_peakiness(center_blob) > score_peakiness(uniform_cam)

    def test_empty_returns_zero(self, empty_cam):
        assert score_peakiness(empty_cam) == 0.0

    def test_range_01(self, center_blob):
        s = score_peakiness(center_blob)
        assert 0.0 <= s <= 1.0


# =============================================================================
# Tests: score_cam_quality (composite)
# =============================================================================

class TestScoreCamQuality:
    def test_returns_cam_scores(self, center_blob, brain_mask):
        s = score_cam_quality(center_blob, "gradcam", brain_mask)
        assert isinstance(s, CAMScores)
        assert s.method == "gradcam"

    def test_center_good_composite(self, center_blob, brain_mask):
        s = score_cam_quality(center_blob, "gradcam", brain_mask)
        assert s.composite > 0.5

    def test_corner_worse_composite(self, center_blob, corner_blob, brain_mask):
        s_corner = score_cam_quality(corner_blob, "gradcam", brain_mask)
        s_center = score_cam_quality(center_blob, "gradcam", brain_mask)
        assert s_center.composite > s_corner.composite

    def test_no_brain_mask(self, center_blob):
        s = score_cam_quality(center_blob, "layercam")
        assert s.brain_overlap == 0.0
        assert s.composite >= 0.0

    def test_to_dict(self, center_blob, brain_mask):
        s = score_cam_quality(center_blob, "gradcam", brain_mask)
        d = s.to_dict()
        assert "method" in d
        assert "composite" in d
        assert d["method"] == "gradcam"


# =============================================================================
# Tests: BenchmarkResult
# =============================================================================

class TestBenchmarkResult:
    def test_to_dict(self):
        r = BenchmarkResult(prediction=1, true_label=1, confidence=0.95)
        d = r.to_dict()
        assert d["prediction"] == 1
        assert d["confidence"] == 0.95

    def test_ranking(self):
        s1 = CAMScores("gradcam", 0.8, 0.9, 0.7, 0.6)
        s2 = CAMScores("gradcampp", 0.9, 0.95, 0.85, 0.7)
        r = BenchmarkResult(scores={"gradcam": s1, "gradcampp": s2})
        ranking = r.ranking()
        assert ranking[0][0] == "gradcampp"  # higher composite
        assert ranking[0][1] > ranking[1][1]

    def test_empty_ranking(self):
        r = BenchmarkResult()
        assert r.ranking() == []
