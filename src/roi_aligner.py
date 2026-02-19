"""
ROI Aligner Module

Computes affine transforms (translation, rotation, scale) to align
a followup ROI to a baseline ROI using phase correlation.

Phase correlation is fast and robust for translation estimation.
"""

import numpy as np
from typing import Dict, Optional, Tuple
from dataclasses import dataclass

try:
    from scipy.fft import fft2, ifft2, fftshift
    from scipy.ndimage import shift as ndimage_shift
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False


@dataclass
class AlignmentResult:
    """Result of ROI alignment."""
    translation_x: float  # pixels
    translation_y: float  # pixels
    rotation_deg: float   # degrees (0 if translation-only)
    scale: float          # scale factor (1.0 if translation-only)
    correlation_score: float  # peak correlation value
    method: str           # alignment method used


def phase_correlation(img1: np.ndarray, img2: np.ndarray) -> Tuple[float, float, float]:
    """
    Compute translation between two images using phase correlation.

    Returns (dx, dy, correlation_score) where dx, dy are the translation
    needed to align img2 to img1.
    """
    if not HAS_SCIPY:
        raise ImportError("scipy required for phase correlation")

    # Ensure same size
    if img1.shape != img2.shape:
        # Pad smaller image to match
        max_h = max(img1.shape[0], img2.shape[0])
        max_w = max(img1.shape[1], img2.shape[1])

        padded1 = np.zeros((max_h, max_w), dtype=np.float64)
        padded2 = np.zeros((max_h, max_w), dtype=np.float64)

        padded1[:img1.shape[0], :img1.shape[1]] = img1
        padded2[:img2.shape[0], :img2.shape[1]] = img2

        img1, img2 = padded1, padded2

    # Convert to float and normalize
    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)

    # Remove mean to reduce DC component
    img1 = img1 - img1.mean()
    img2 = img2 - img2.mean()

    # Compute FFTs
    f1 = fft2(img1)
    f2 = fft2(img2)

    # Cross-power spectrum
    cross_power = f1 * np.conj(f2)

    # Normalize (avoid division by zero)
    eps = 1e-10
    cross_power_normalized = cross_power / (np.abs(cross_power) + eps)

    # Inverse FFT to get correlation
    correlation = np.real(ifft2(cross_power_normalized))

    # Shift so that zero displacement is at center
    correlation = fftshift(correlation)

    # Find peak
    peak_idx = np.unravel_index(np.argmax(correlation), correlation.shape)
    peak_value = correlation[peak_idx]

    # Convert to displacement (center is zero displacement)
    center_y, center_x = correlation.shape[0] // 2, correlation.shape[1] // 2
    dy = peak_idx[0] - center_y
    dx = peak_idx[1] - center_x

    return float(dx), float(dy), float(peak_value)


def extract_roi(image: np.ndarray, roi: Dict[str, float]) -> np.ndarray:
    """Extract ROI from image using normalized coordinates."""
    h, w = image.shape[:2]

    x1 = int(roi['x'] * w)
    y1 = int(roi['y'] * h)
    x2 = int((roi['x'] + roi['width']) * w)
    y2 = int((roi['y'] + roi['height']) * h)

    # Clamp to bounds
    x1 = max(0, min(x1, w - 1))
    x2 = max(x1 + 1, min(x2, w))
    y1 = max(0, min(y1, h - 1))
    y2 = max(y1 + 1, min(y2, h))

    if len(image.shape) == 3:
        return image[y1:y2, x1:x2, :].mean(axis=-1)  # Convert to grayscale
    return image[y1:y2, x1:x2]


def align_roi(
    baseline_slice: np.ndarray,
    followup_slice: np.ndarray,
    roi: Dict[str, float],
    method: str = 'translation'
) -> AlignmentResult:
    """
    Compute alignment transform to align followup ROI to baseline ROI.

    Args:
        baseline_slice: 2D baseline image
        followup_slice: 2D followup image
        roi: Dict with 'x', 'y', 'width', 'height' (normalized 0-1)
        method: 'translation' (phase correlation) or 'affine' (future)

    Returns:
        AlignmentResult with transform parameters
    """
    # Extract ROIs
    baseline_roi = extract_roi(baseline_slice, roi)
    followup_roi = extract_roi(followup_slice, roi)

    if method == 'translation':
        dx, dy, score = phase_correlation(baseline_roi, followup_roi)

        return AlignmentResult(
            translation_x=dx,
            translation_y=dy,
            rotation_deg=0.0,
            scale=1.0,
            correlation_score=score,
            method='phase_correlation'
        )
    else:
        raise ValueError(f"Unknown alignment method: {method}")


def align_roi_from_volumes(
    baseline_volume: np.ndarray,
    followup_volume: np.ndarray,
    baseline_slice_idx: int,
    followup_slice_idx: int,
    roi: Dict[str, float],
    method: str = 'translation'
) -> AlignmentResult:
    """
    Align ROI between specific slices of two volumes.

    Args:
        baseline_volume: 3D baseline volume (slices, H, W)
        followup_volume: 3D followup volume (slices, H, W)
        baseline_slice_idx: Index of baseline slice
        followup_slice_idx: Index of followup slice
        roi: Normalized ROI coordinates
        method: Alignment method

    Returns:
        AlignmentResult
    """
    baseline_slice = baseline_volume[baseline_slice_idx]
    followup_slice = followup_volume[followup_slice_idx]

    # Handle multi-channel
    if len(baseline_slice.shape) == 3:
        baseline_slice = baseline_slice.mean(axis=-1)
    if len(followup_slice.shape) == 3:
        followup_slice = followup_slice.mean(axis=-1)

    return align_roi(baseline_slice, followup_slice, roi, method)


def apply_translation(image: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Apply translation to image (for verification/visualization)."""
    if not HAS_SCIPY:
        raise ImportError("scipy required")

    return ndimage_shift(image, (dy, dx), mode='constant', cval=0)


# Convenience function for API
def compute_alignment(
    baseline_path: str,
    followup_path: str,
    baseline_slice_idx: int,
    followup_slice_idx: int,
    roi: Dict[str, float],
    method: str = 'translation'
) -> AlignmentResult:
    """
    Compute alignment from file paths.

    Loads volumes from disk and computes alignment.
    """
    # Import here to avoid circular imports
    from slice_matcher import load_volume

    baseline_vol = load_volume(baseline_path)
    followup_vol = load_volume(followup_path)

    return align_roi_from_volumes(
        baseline_vol, followup_vol,
        baseline_slice_idx, followup_slice_idx,
        roi, method
    )
