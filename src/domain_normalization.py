#!/usr/bin/env python3
"""
Domain Normalization for AutoScanAI
=====================================

Intensity-profile-based normalization to reduce domain shift between
training JPEGs, external datasets, and clinical DICOM inputs.

Two core routines:

    compute_intensity_profile(image)
        → dict with p2, p10, p50, p90, p98 percentiles and gradient_p95
          (95th-percentile Sobel magnitude), capturing both brightness
          distribution and texture sharpness.

    match_to_reference(image, ref_profile)
        → intensity-rescaled image using piecewise-linear mapping that
          aligns source percentiles to reference percentiles.

Usage:
    from src.domain_normalization import compute_intensity_profile, match_to_reference

    ref = compute_intensity_profile(reference_image)
    normalized = match_to_reference(new_image, ref)

Author: AutoScanAI Team
Date: February 2026
"""

from __future__ import annotations

from typing import Dict, Union

import numpy as np

# Percentile keys in canonical order (low → high)
_PCTILE_KEYS = ("p2", "p10", "p50", "p90", "p98")
_PCTILE_VALUES = (2, 10, 50, 90, 98)


# ═══════════════════════════════════════════════════════════════════════
# PUBLIC API
# ═══════════════════════════════════════════════════════════════════════


def compute_intensity_profile(image: np.ndarray) -> Dict[str, float]:
    """Compute the intensity profile of a grayscale image.

    Parameters
    ----------
    image : np.ndarray
        2-D grayscale image (H, W) with dtype uint8 or float.
        If 3-D with shape (H, W, 1) or (H, W, 3), it is converted
        to single-channel grayscale first.

    Returns
    -------
    dict with keys:
        p2, p10, p50, p90, p98  – intensity percentiles (as float64)
        gradient_p95             – 95th-percentile of Sobel gradient magnitude
    """
    gray = _to_gray_float(image)

    # Intensity percentiles
    pctiles = np.percentile(gray, _PCTILE_VALUES)
    profile: Dict[str, float] = {
        k: float(v) for k, v in zip(_PCTILE_KEYS, pctiles)
    }

    # Gradient (Sobel) magnitude – 95th percentile captures texture sharpness
    grad_mag = _sobel_magnitude(gray)
    profile["gradient_p95"] = float(np.percentile(grad_mag, 95))

    return profile


def match_to_reference(
    image: np.ndarray,
    ref_profile: Dict[str, float],
) -> np.ndarray:
    """Rescale image intensities to match a reference profile.

    Uses piecewise-linear interpolation between percentile anchors so
    that the source image's p2→ref p2, p10→ref p10, … , p98→ref p98.
    Values below source p2 and above source p98 are linearly extrapolated
    and then clipped to [0, 1].

    Parameters
    ----------
    image : np.ndarray
        Input image (H, W), uint8 or float.  Returned dtype matches input.
    ref_profile : dict
        Reference profile produced by ``compute_intensity_profile``.

    Returns
    -------
    np.ndarray
        Intensity-matched image, same shape and dtype as input.
    """
    was_uint8 = image.dtype == np.uint8
    gray = _to_gray_float(image)

    src_profile = compute_intensity_profile(gray)

    # Build piecewise-linear mapping anchors
    src_anchors = np.array([src_profile[k] for k in _PCTILE_KEYS], dtype=np.float64)
    ref_anchors = np.array([ref_profile[k] for k in _PCTILE_KEYS], dtype=np.float64)

    out = _piecewise_linear_map(gray, src_anchors, ref_anchors)

    # Clip to valid range
    np.clip(out, 0.0, 1.0, out=out)

    if was_uint8:
        out = np.round(out * 255.0).astype(np.uint8)

    return out


# ═══════════════════════════════════════════════════════════════════════
# INTERNAL HELPERS
# ═══════════════════════════════════════════════════════════════════════


def _to_gray_float(image: np.ndarray) -> np.ndarray:
    """Convert arbitrary input to 2-D float64 in [0, 1]."""
    img = np.asarray(image, dtype=np.float64)

    # Squeeze (H, W, 1)
    if img.ndim == 3 and img.shape[2] == 1:
        img = img[:, :, 0]
    # Convert (H, W, 3) → grayscale via luminance weights
    elif img.ndim == 3 and img.shape[2] == 3:
        img = 0.2989 * img[:, :, 0] + 0.5870 * img[:, :, 1] + 0.1140 * img[:, :, 2]

    if img.ndim != 2:
        raise ValueError(
            f"Expected 2-D grayscale image, got shape {image.shape}"
        )

    # Normalize to [0, 1] if needed
    if img.max() > 1.0:
        img = img / 255.0

    return img


def _sobel_magnitude(gray: np.ndarray) -> np.ndarray:
    """Compute Sobel gradient magnitude without OpenCV dependency.

    Uses the standard 3x3 Sobel kernels with scipy-style convolution
    implemented via numpy (no external dependency beyond numpy).
    Images smaller than 3 pixels in either dimension are edge-padded first.
    """
    h, w = gray.shape
    img = gray
    # Pad if either dimension is too small for 3x3 kernel
    if h < 3 or w < 3:
        pad_h = max(0, 3 - h)
        pad_w = max(0, 3 - w)
        img = np.pad(img, ((0, pad_h), (0, pad_w)), mode="edge")

    kx = np.array([[-1, 0, 1],
                    [-2, 0, 2],
                    [-1, 0, 1]], dtype=np.float64)
    ky = kx.T

    gx = _convolve2d(img, kx)
    gy = _convolve2d(img, ky)

    return np.sqrt(gx ** 2 + gy ** 2)


def _convolve2d(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Simple 2-D convolution (valid padding) using numpy only."""
    kh, kw = kernel.shape
    ih, iw = image.shape
    oh, ow = ih - kh + 1, iw - kw + 1

    # Use stride tricks for efficient window extraction
    strides = image.strides
    windows = np.lib.stride_tricks.as_strided(
        image,
        shape=(oh, ow, kh, kw),
        strides=(strides[0], strides[1], strides[0], strides[1]),
    )
    return np.einsum("ijkl,kl->ij", windows, kernel)


def _piecewise_linear_map(
    image: np.ndarray,
    src_anchors: np.ndarray,
    ref_anchors: np.ndarray,
) -> np.ndarray:
    """Map intensities via piecewise-linear interpolation between anchors.

    Guarantees monotonicity: if src_anchors are non-decreasing and
    ref_anchors are non-decreasing, the mapping is non-decreasing.
    Flat segments in src_anchors (identical consecutive values) map
    all those pixels to the corresponding ref value.
    """
    out = np.empty_like(image, dtype=np.float64)
    flat = image.ravel()
    result = np.empty(flat.shape, dtype=np.float64)

    n = len(src_anchors)

    # Handle degenerate case: all source anchors identical
    if src_anchors[0] == src_anchors[-1]:
        result[:] = ref_anchors[n // 2]
        return result.reshape(image.shape)

    # Deduplicate anchors: collapse consecutive identical src values
    # keeping only the last occurrence (so the mapping stays monotone)
    unique_src = [src_anchors[0]]
    unique_ref = [ref_anchors[0]]
    for i in range(1, n):
        if src_anchors[i] != src_anchors[i - 1]:
            unique_src.append(src_anchors[i])
            unique_ref.append(ref_anchors[i])
        else:
            # Overwrite: use the later reference value for this plateau
            unique_ref[-1] = ref_anchors[i]

    sa = np.array(unique_src)
    ra = np.array(unique_ref)

    # np.interp does piecewise linear with extrapolation clamped to edges
    # We extend slightly to allow linear extrapolation beyond p2/p98
    if len(sa) >= 2:
        # Compute slopes at the boundaries for extrapolation
        slope_lo = (ra[1] - ra[0]) / (sa[1] - sa[0]) if sa[1] != sa[0] else 0.0
        slope_hi = (ra[-1] - ra[-2]) / (sa[-1] - sa[-2]) if sa[-1] != sa[-2] else 0.0

        # Extend anchors with extrapolation points
        ext_lo = 0.0
        ext_hi = 1.0
        ext_src = np.concatenate([[ext_lo], sa, [ext_hi]])
        ext_ref = np.concatenate([
            [ra[0] + slope_lo * (ext_lo - sa[0])],
            ra,
            [ra[-1] + slope_hi * (ext_hi - sa[-1])],
        ])
        result = np.interp(flat, ext_src, ext_ref)
    else:
        result[:] = ra[0]

    return result.reshape(image.shape)
