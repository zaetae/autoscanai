#!/usr/bin/env python3
"""Tests for src/domain_normalization.py"""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.domain_normalization import compute_intensity_profile, match_to_reference


# ═══════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════

def _random_image(h=64, w=64, seed=42, low=0, high=255):
    rng = np.random.RandomState(seed)
    return rng.randint(low, high + 1, size=(h, w)).astype(np.uint8)


def _gradient_image(h=64, w=64):
    """Horizontal gradient: monotonically increasing left → right."""
    row = np.linspace(0, 255, w, dtype=np.float64)
    return np.tile(row, (h, 1)).astype(np.uint8)


# ═══════════════════════════════════════════════════════════════════════
# compute_intensity_profile
# ═══════════════════════════════════════════════════════════════════════

class TestComputeIntensityProfile:

    def test_returns_all_keys(self):
        img = _random_image()
        profile = compute_intensity_profile(img)
        for key in ("p2", "p10", "p50", "p90", "p98", "gradient_p95"):
            assert key in profile, f"Missing key: {key}"

    def test_percentiles_are_monotonic(self):
        img = _random_image()
        p = compute_intensity_profile(img)
        assert p["p2"] <= p["p10"] <= p["p50"] <= p["p90"] <= p["p98"]

    def test_percentiles_in_unit_range(self):
        img = _random_image()
        p = compute_intensity_profile(img)
        for key in ("p2", "p10", "p50", "p90", "p98"):
            assert 0.0 <= p[key] <= 1.0, f"{key}={p[key]} out of [0,1]"

    def test_gradient_p95_nonnegative(self):
        img = _random_image()
        p = compute_intensity_profile(img)
        assert p["gradient_p95"] >= 0.0

    def test_flat_image_zero_gradient(self):
        flat = np.full((64, 64), 128, dtype=np.uint8)
        p = compute_intensity_profile(flat)
        assert p["gradient_p95"] == pytest.approx(0.0, abs=1e-9)

    def test_bright_vs_dark(self):
        dark = np.full((64, 64), 30, dtype=np.uint8)
        bright = np.full((64, 64), 220, dtype=np.uint8)
        pd = compute_intensity_profile(dark)
        pb = compute_intensity_profile(bright)
        assert pd["p50"] < pb["p50"]

    def test_handles_hw1_shape(self):
        img = _random_image()[:, :, np.newaxis]  # (H, W, 1)
        p = compute_intensity_profile(img)
        assert "p50" in p

    def test_handles_rgb(self):
        img = np.stack([_random_image(seed=i) for i in range(3)], axis=-1)
        p = compute_intensity_profile(img)
        assert 0.0 <= p["p50"] <= 1.0

    def test_float_input(self):
        img = _random_image().astype(np.float32) / 255.0
        p = compute_intensity_profile(img)
        assert 0.0 <= p["p50"] <= 1.0

    def test_gradient_image_has_spread(self):
        """A gradient image should have widely separated percentiles."""
        img = _gradient_image()
        p = compute_intensity_profile(img)
        assert p["p98"] - p["p2"] > 0.8


# ═══════════════════════════════════════════════════════════════════════
# match_to_reference
# ═══════════════════════════════════════════════════════════════════════

class TestMatchToReference:

    def test_output_same_shape(self):
        src = _random_image(seed=0)
        ref = _random_image(seed=1)
        ref_prof = compute_intensity_profile(ref)
        out = match_to_reference(src, ref_prof)
        assert out.shape == src.shape

    def test_output_preserves_dtype_uint8(self):
        src = _random_image(seed=0)
        ref_prof = compute_intensity_profile(_random_image(seed=1))
        out = match_to_reference(src, ref_prof)
        assert out.dtype == np.uint8

    def test_output_preserves_dtype_float(self):
        src = _random_image(seed=0).astype(np.float64) / 255.0
        ref_prof = compute_intensity_profile(_random_image(seed=1))
        out = match_to_reference(src, ref_prof)
        assert out.dtype in (np.float32, np.float64)

    def test_range_preservation_uint8(self):
        src = _random_image(seed=0)
        ref_prof = compute_intensity_profile(_random_image(seed=1))
        out = match_to_reference(src, ref_prof)
        assert out.min() >= 0
        assert out.max() <= 255

    def test_range_preservation_float(self):
        src = _random_image(seed=0).astype(np.float64) / 255.0
        ref_prof = compute_intensity_profile(_random_image(seed=1))
        out = match_to_reference(src, ref_prof)
        assert out.min() >= 0.0
        assert out.max() <= 1.0

    def test_monotonicity_horizontal_gradient(self):
        """A monotonic gradient image should remain monotonic after matching."""
        src = _gradient_image(h=1, w=256)  # 1-row gradient
        ref_prof = compute_intensity_profile(_random_image(seed=99))
        out = match_to_reference(src, ref_prof).astype(np.float64).ravel()
        # Non-decreasing: out[i+1] >= out[i] for all i
        diffs = np.diff(out)
        assert np.all(diffs >= -1e-9), (
            f"Monotonicity violated: min diff = {diffs.min():.6f}"
        )

    def test_monotonicity_vertical_gradient(self):
        """Vertical gradient should stay monotonic along columns."""
        col = np.linspace(0, 255, 256).astype(np.uint8).reshape(-1, 1)
        src = np.tile(col, (1, 4))  # (256, 4) vertical gradient
        ref_prof = compute_intensity_profile(_random_image(seed=7))
        out = match_to_reference(src, ref_prof).astype(np.float64)
        for c in range(out.shape[1]):
            diffs = np.diff(out[:, c])
            assert np.all(diffs >= -1e-9), (
                f"Column {c}: monotonicity violated, min diff = {diffs.min():.6f}"
            )

    def test_identity_when_self_referenced(self):
        """Matching an image to its own profile should be near-identity."""
        src = _random_image(seed=5)
        own_prof = compute_intensity_profile(src)
        out = match_to_reference(src, own_prof)
        # Allow small rounding differences for uint8
        diff = np.abs(src.astype(np.float64) - out.astype(np.float64))
        assert diff.mean() < 2.0, f"Mean diff = {diff.mean():.2f}, expected < 2.0"

    def test_dark_matched_to_bright_shifts_up(self):
        dark = np.full((32, 32), 40, dtype=np.uint8)
        bright_prof = compute_intensity_profile(
            np.full((32, 32), 200, dtype=np.uint8)
        )
        out = match_to_reference(dark, bright_prof)
        assert out.mean() > dark.mean()

    def test_flat_image_maps_to_ref_median(self):
        """A constant image should map to approximately the ref median."""
        flat = np.full((32, 32), 100, dtype=np.uint8)
        ref = _gradient_image()
        ref_prof = compute_intensity_profile(ref)
        out = match_to_reference(flat, ref_prof)
        out_val = out.astype(np.float64).mean() / 255.0
        # Should be somewhere reasonable (not 0 or 1)
        assert 0.05 < out_val < 0.95

    def test_two_different_refs_produce_different_outputs(self):
        src = _random_image(seed=0)
        ref_a = compute_intensity_profile(np.full((32, 32), 50, dtype=np.uint8))
        ref_b = compute_intensity_profile(np.full((32, 32), 200, dtype=np.uint8))
        out_a = match_to_reference(src, ref_a)
        out_b = match_to_reference(src, ref_b)
        assert not np.array_equal(out_a, out_b)

    def test_large_image(self):
        """Smoke test on a larger image for performance/correctness."""
        src = _random_image(h=512, w=512, seed=10)
        ref_prof = compute_intensity_profile(_random_image(h=512, w=512, seed=11))
        out = match_to_reference(src, ref_prof)
        assert out.shape == (512, 512)
        assert out.min() >= 0 and out.max() <= 255
