#!/usr/bin/env python3
"""
Preprocessing Selector
======================

Selects the best preprocessing pipeline for a given MRI input by scoring
each variant on three criteria:
  1. Brain-mask confidence  — fraction of pixels in the brain mask
  2. Skull-edge activation  — mean CAM activation in skull-edge region (lower = better)
  3. CAM stability          — agreement of CAM centroid across slight perturbations

The selector runs all 4 pipelines, scores each, and returns the best-preprocessed
image for classification (NOT voting on predictions — selecting the best
normalized representation BEFORE classification).

Pipelines:
  1. none         — raw grayscale (identity)
  2. histEq       — cv2.equalizeHist
  3. CLAHE        — CLAHE with clipLimit=2.0, tileGridSize=(8,8)
  4. percentile   — p2-p98 normalization

Usage:
    from preprocess_selector import PreprocessSelector

    selector = PreprocessSelector()
    best_img, method, scores = selector.select(image_np)
    # best_img is the preprocessed 224x224 uint8 image ready for model input

Author: AutoScanAI Team
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Preprocessing pipelines
# ---------------------------------------------------------------------------

def _preprocess_none(img: np.ndarray) -> np.ndarray:
    """Identity — no preprocessing."""
    return img.copy()


def _preprocess_histeq(img: np.ndarray) -> np.ndarray:
    """Histogram equalization."""
    return cv2.equalizeHist(img.astype(np.uint8))


def _preprocess_clahe(img: np.ndarray) -> np.ndarray:
    """Contrast-Limited Adaptive Histogram Equalization."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(img.astype(np.uint8))


def _preprocess_percentile(img: np.ndarray, p_low: float = 2, p_high: float = 98) -> np.ndarray:
    """Percentile normalization (p2-p98) → [0, 255]."""
    lo = np.percentile(img, p_low)
    hi = np.percentile(img, p_high)
    if hi - lo < 1e-6:
        return img.copy()
    normalized = (img.astype(np.float64) - lo) / (hi - lo)
    normalized = np.clip(normalized * 255, 0, 255).astype(np.uint8)
    return normalized


PIPELINES = {
    "none": _preprocess_none,
    "histEq": _preprocess_histeq,
    "CLAHE": _preprocess_clahe,
    "percentile": _preprocess_percentile,
}


# ---------------------------------------------------------------------------
# Scoring criteria
# ---------------------------------------------------------------------------

def score_brain_mask_confidence(img: np.ndarray) -> float:
    """Score how clearly the brain mask can be extracted.

    Higher = better (clearer brain boundary = more reliable mask).
    Returns the brain fraction in [0, 1].
    """
    from brain_mask import extract_brain_mask
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mask = extract_brain_mask(img, method="otsu")
        brain_frac = mask.sum() / mask.size
        # Penalize both extremes (too small or too large mask)
        # Ideal brain fraction is roughly 0.3–0.7
        if brain_frac < 0.05 or brain_frac > 0.95:
            return 0.0
        # Score peaks around 0.5
        return 1.0 - abs(brain_frac - 0.5) * 2.0
    except Exception:
        return 0.0


def score_skull_edge_activation(img: np.ndarray) -> float:
    """Score how little edge energy is at the skull boundary (lower = better).

    Returns 1 - normalized_edge_energy in [0, 1], so higher = better.
    """
    from brain_mask import extract_brain_mask
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mask = extract_brain_mask(img, method="otsu")

        # Dilate and erode to get skull-edge band
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        dilated = cv2.dilate(mask.astype(np.uint8), kernel, iterations=1)
        eroded = cv2.erode(mask.astype(np.uint8), kernel, iterations=1)
        edge_band = dilated.astype(bool) & ~eroded.astype(bool)

        if edge_band.sum() == 0:
            return 0.5

        # Compute edge energy (Sobel) in the edge band
        sx = cv2.Sobel(img.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
        sy = cv2.Sobel(img.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
        edge_mag = np.sqrt(sx ** 2 + sy ** 2)

        skull_edge_energy = edge_mag[edge_band].mean()
        total_edge_energy = edge_mag.mean() + 1e-8

        # Ratio of skull-edge energy to total (lower ratio = better)
        ratio = skull_edge_energy / total_edge_energy
        # Invert so higher = better, clamp to [0, 1]
        return float(np.clip(1.0 - ratio / 3.0, 0, 1))
    except Exception:
        return 0.5


def score_cam_stability(img: np.ndarray, n_perturbations: int = 3) -> float:
    """Score CAM stability across slight perturbations.

    Applies small noise/blur perturbations and checks if the CAM centroid
    stays consistent. Returns mean pairwise agreement in [0, 1].

    Note: This is a lightweight proxy — uses edge-based saliency
    instead of actual GradCAM (no model needed, much faster).
    """
    perturbations = [img.copy()]

    rng = np.random.RandomState(42)
    for _ in range(n_perturbations):
        # Small additive noise
        noisy = img.astype(np.float32) + rng.normal(0, 3, img.shape)
        noisy = np.clip(noisy, 0, 255).astype(np.uint8)
        perturbations.append(noisy)

    # Compute saliency centroid for each
    centroids = []
    for p in perturbations:
        sx = cv2.Sobel(p.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
        sy = cv2.Sobel(p.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
        saliency = np.sqrt(sx ** 2 + sy ** 2)
        if saliency.sum() < 1e-8:
            centroids.append((112, 112))
            continue
        ys, xs = np.mgrid[:saliency.shape[0], :saliency.shape[1]]
        total = saliency.sum()
        cy = float((ys * saliency).sum() / total)
        cx = float((xs * saliency).sum() / total)
        centroids.append((cy, cx))

    # Pairwise distances
    if len(centroids) < 2:
        return 1.0

    dists = []
    for i in range(len(centroids)):
        for j in range(i + 1, len(centroids)):
            dy = centroids[i][0] - centroids[j][0]
            dx = centroids[i][1] - centroids[j][1]
            dists.append(np.sqrt(dy ** 2 + dx ** 2))

    mean_dist = np.mean(dists)
    # Normalize: 0 distance → 1.0 score, 50+ pixels → 0.0
    return float(np.clip(1.0 - mean_dist / 50.0, 0, 1))


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class PreprocessResult:
    """Result of preprocessing selection."""
    selected_method: str
    selected_image: np.ndarray
    scores: Dict[str, Dict[str, float]]  # method → {criterion: score}
    composite_scores: Dict[str, float]    # method → weighted total
    all_images: Dict[str, np.ndarray]     # method → preprocessed image

    def to_dict(self) -> dict:
        return {
            "selected_method": self.selected_method,
            "scores": self.scores,
            "composite_scores": self.composite_scores,
        }


# ---------------------------------------------------------------------------
# Selector
# ---------------------------------------------------------------------------

class PreprocessSelector:
    """Selects the best preprocessing pipeline for a given input.

    Weights control the relative importance of each criterion:
      - w_brain_mask: Brain-mask confidence (clearer boundary = better)
      - w_skull_edge: Low skull-edge activation (less skull = better)
      - w_stability:  CAM stability across perturbations
    """

    def __init__(
        self,
        w_brain_mask: float = 0.4,
        w_skull_edge: float = 0.35,
        w_stability: float = 0.25,
    ):
        self.w_brain_mask = w_brain_mask
        self.w_skull_edge = w_skull_edge
        self.w_stability = w_stability

    def select(self, image_np: np.ndarray) -> PreprocessResult:
        """Select the best preprocessing for the input image.

        Args:
            image_np: (224, 224) uint8 grayscale image.

        Returns:
            PreprocessResult with the best method and all scores.
        """
        all_images = {}
        scores = {}
        composite_scores = {}

        for name, fn in PIPELINES.items():
            processed = fn(image_np)
            all_images[name] = processed

            s_mask = score_brain_mask_confidence(processed)
            s_skull = score_skull_edge_activation(processed)
            s_stab = score_cam_stability(processed)

            scores[name] = {
                "brain_mask_confidence": s_mask,
                "skull_edge_activation": s_skull,
                "cam_stability": s_stab,
            }

            composite = (
                self.w_brain_mask * s_mask
                + self.w_skull_edge * s_skull
                + self.w_stability * s_stab
            )
            composite_scores[name] = composite

        best_method = max(composite_scores, key=composite_scores.get)

        return PreprocessResult(
            selected_method=best_method,
            selected_image=all_images[best_method],
            scores=scores,
            composite_scores=composite_scores,
            all_images=all_images,
        )
