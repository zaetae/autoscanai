#!/usr/bin/env python3
"""
CAM Method Benchmark Utilities
=================================

Scoring functions for comparing CAM methods on the same inputs:
  1. Compactness      — spatial concentration of activation
  2. Center alignment — distance of CAM centroid from brain center
  3. Brain mask overlap — fraction of activation inside brain mask
  4. Peakiness        — max/mean ratio (focused vs diffuse)

Also implements ScoreCAM (gradient-free) and a unified multi-method
runner that generates all CAMs for a single input.

Author: AutoScanAI Team
"""

import numpy as np
import cv2
from typing import Dict, Any, Optional, Tuple, List
from dataclasses import dataclass, field


# =============================================================================
# Quality Metrics
# =============================================================================

def score_compactness(cam: np.ndarray, threshold: float = 0.5) -> float:
    """Spatial compactness: inverse of normalized spatial spread.

    Computes weighted variance of CAM coordinates, normalized to [0, 1].
    1.0 = perfectly compact (single point), 0.0 = maximally spread.

    Args:
        cam: Normalized CAM (H, W) in [0, 1].
        threshold: Not used for weighting, but kept for API consistency.

    Returns:
        Compactness score in [0, 1].
    """
    H, W = cam.shape
    total = cam.sum()
    if total < 1e-8:
        return 0.0

    p = cam / total
    ys, xs = np.mgrid[:H, :W]
    ys_norm = ys.astype(np.float64) / H
    xs_norm = xs.astype(np.float64) / W

    mean_y = (p * ys_norm).sum()
    mean_x = (p * xs_norm).sum()

    var_y = (p * (ys_norm - mean_y) ** 2).sum()
    var_x = (p * (xs_norm - mean_x) ** 2).sum()

    spread = float(np.sqrt(var_y + var_x))
    # Max spread for uniform distribution is ~0.41
    compactness = max(0.0, 1.0 - spread / 0.41)
    return compactness


def score_center_alignment(
    cam: np.ndarray,
    brain_mask: Optional[np.ndarray] = None,
) -> float:
    """How well CAM centroid aligns with brain center.

    If brain_mask is given, uses brain centroid.  Otherwise, image center.
    Returns 1.0 = perfect alignment, 0.0 = at corner.

    Args:
        cam: Normalized CAM (H, W) in [0, 1].
        brain_mask: Binary brain mask (H, W).  Optional.

    Returns:
        Alignment score in [0, 1].
    """
    from scipy import ndimage

    H, W = cam.shape
    if cam.sum() < 1e-8:
        return 0.0

    cam_cy, cam_cx = ndimage.center_of_mass(cam)

    if brain_mask is not None and brain_mask.sum() > 0:
        ref_cy, ref_cx = ndimage.center_of_mass(brain_mask.astype(float))
    else:
        ref_cy, ref_cx = H / 2.0, W / 2.0

    dist = np.sqrt((cam_cy - ref_cy) ** 2 + (cam_cx - ref_cx) ** 2)
    max_dist = np.sqrt((H / 2.0) ** 2 + (W / 2.0) ** 2)

    alignment = max(0.0, 1.0 - dist / max_dist)
    return float(alignment)


def score_brain_overlap(
    cam: np.ndarray,
    brain_mask: np.ndarray,
    threshold: float = 0.3,
) -> float:
    """Fraction of CAM activation that falls within the brain mask.

    Uses soft weighting (cam values) rather than binary thresholding.
    1.0 = all activation inside brain, 0.0 = all outside.

    Args:
        cam: Normalized CAM (H, W) in [0, 1].
        brain_mask: Binary brain mask (H, W).
        threshold: Min activation to count (soft floor).

    Returns:
        Overlap score in [0, 1].
    """
    if brain_mask.shape != cam.shape:
        brain_mask = cv2.resize(
            brain_mask.astype(np.uint8), (cam.shape[1], cam.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)

    total = cam.sum()
    if total < 1e-8:
        return 0.0

    inside = (cam * brain_mask.astype(np.float32)).sum()
    return float(inside / total)


def score_peakiness(cam: np.ndarray) -> float:
    """Peakiness: max / mean ratio, normalized to [0, 1].

    Higher = more focused activation.  We normalize by log-scaling
    because raw peakiness for sharp CAMs can be very high.

    Args:
        cam: Normalized CAM (H, W) in [0, 1].

    Returns:
        Peakiness score in [0, 1].
    """
    mean_val = cam.mean()
    if mean_val < 1e-8:
        return 0.0

    raw = cam.max() / mean_val
    # Normalize: peakiness of 1 → 0, peakiness of 100+ → ~1
    normalized = float(np.clip(np.log(raw) / np.log(100), 0, 1))
    return normalized


@dataclass
class CAMScores:
    """Quality scores for a single CAM heatmap."""
    method: str
    compactness: float
    center_alignment: float
    brain_overlap: float
    peakiness: float

    @property
    def composite(self) -> float:
        """Weighted composite score (higher = better).

        Weights:
          brain_overlap   0.35  — most important for medical imaging
          compactness     0.25
          center_alignment 0.25
          peakiness       0.15
        """
        return (0.35 * self.brain_overlap +
                0.25 * self.compactness +
                0.25 * self.center_alignment +
                0.15 * self.peakiness)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "method": self.method,
            "compactness": round(self.compactness, 4),
            "center_alignment": round(self.center_alignment, 4),
            "brain_overlap": round(self.brain_overlap, 4),
            "peakiness": round(self.peakiness, 4),
            "composite": round(self.composite, 4),
        }


def score_cam_quality(
    cam: np.ndarray,
    method: str,
    brain_mask: Optional[np.ndarray] = None,
) -> CAMScores:
    """Compute all quality scores for a CAM heatmap.

    Args:
        cam: Normalized CAM (H, W) in [0, 1].
        method: CAM method name (for labeling).
        brain_mask: Binary brain mask (H, W).  Optional.

    Returns:
        CAMScores dataclass with all metrics + composite.
    """
    compact = score_compactness(cam)
    alignment = score_center_alignment(cam, brain_mask)
    overlap = (score_brain_overlap(cam, brain_mask)
               if brain_mask is not None else 0.0)
    peak = score_peakiness(cam)

    return CAMScores(
        method=method,
        compactness=compact,
        center_alignment=alignment,
        brain_overlap=overlap,
        peakiness=peak,
    )


# =============================================================================
# ScoreCAM (gradient-free)
# =============================================================================

def compute_scorecam(
    model_fn,
    input_tensor,
    activations: np.ndarray,
    target_class: int,
    input_size: Tuple[int, int] = (224, 224),
    batch_size: int = 32,
    top_k: int = 0,
) -> np.ndarray:
    """ScoreCAM: gradient-free CAM using channel-wise masking.

    For each activation channel:
      1. Upsample to input size
      2. Normalize to [0, 1]
      3. Mask input with upsampled activation
      4. Forward pass → get score for target class
      5. Use score as weight for that channel

    ScoreCAM is slower than GradCAM but avoids gradient noise.

    Args:
        model_fn: Callable that takes input tensor → logits (numpy array).
        input_tensor: Original input (1, C_in, H, W) as numpy.
        activations: Layer activations (C, h, w) from forward hook.
        target_class: Target class index.
        input_size: Spatial size of input.
        batch_size: Batch size for forward passes.
        top_k: If > 0, only use top-K channels by activation norm.

    Returns:
        ScoreCAM heatmap (H, W) in [0, 1].
    """
    import torch

    C, h, w = activations.shape
    H, W = input_size

    # Upsample each channel activation to input size
    upsampled = np.zeros((C, H, W), dtype=np.float32)
    for c in range(C):
        upsampled[c] = cv2.resize(activations[c], (W, H),
                                   interpolation=cv2.INTER_LINEAR)
        # Normalize each channel to [0, 1]
        cmin, cmax = upsampled[c].min(), upsampled[c].max()
        if cmax - cmin > 1e-8:
            upsampled[c] = (upsampled[c] - cmin) / (cmax - cmin)
        else:
            upsampled[c] = 0.0

    # Optional: select top-K channels by activation norm
    if top_k > 0 and top_k < C:
        norms = np.linalg.norm(activations.reshape(C, -1), axis=1)
        top_indices = np.argsort(norms)[-top_k:]
        channel_indices = top_indices
    else:
        channel_indices = np.arange(C)

    # Forward pass each masked input in batches
    scores = np.zeros(len(channel_indices), dtype=np.float32)

    for batch_start in range(0, len(channel_indices), batch_size):
        batch_end = min(batch_start + batch_size, len(channel_indices))
        batch_indices = channel_indices[batch_start:batch_end]

        # Create masked inputs
        masked_batch = []
        for idx in batch_indices:
            mask = upsampled[idx]  # (H, W)
            # Broadcast mask to input channels
            masked = input_tensor[0].copy()  # (C_in, H, W)
            for cin in range(masked.shape[0]):
                masked[cin] *= mask
            masked_batch.append(masked)

        masked_np = np.stack(masked_batch, axis=0)  # (B, C_in, H, W)
        masked_t = torch.from_numpy(masked_np).float()

        with torch.no_grad():
            logits = model_fn(masked_t)
            if isinstance(logits, torch.Tensor):
                logits = logits.cpu().numpy()

        # Score = softmax probability for target class
        for i, idx in enumerate(batch_indices):
            exp_logits = np.exp(logits[i] - logits[i].max())
            softmax = exp_logits / exp_logits.sum()
            scores[batch_start + i] = softmax[target_class]

    # ReLU scores (only positive contributions)
    scores = np.maximum(scores, 0)

    # Weighted combination
    cam = np.zeros((H, W), dtype=np.float32)
    for i, idx in enumerate(channel_indices):
        cam += scores[i] * upsampled[idx]

    cam = np.maximum(cam, 0)
    if cam.max() > 0:
        cam = cam / cam.max()

    return cam.astype(np.float32)


# =============================================================================
# Unified Multi-Method Runner
# =============================================================================

@dataclass
class BenchmarkResult:
    """Results from benchmarking multiple CAM methods on one input."""
    cam_maps: Dict[str, np.ndarray] = field(default_factory=dict)
    scores: Dict[str, CAMScores] = field(default_factory=dict)
    prediction: int = -1
    true_label: int = -1
    confidence: float = 0.0
    best_method: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "prediction": self.prediction,
            "true_label": self.true_label,
            "confidence": self.confidence,
            "best_method": self.best_method,
            "scores": {k: v.to_dict() for k, v in self.scores.items()},
        }

    def ranking(self) -> List[Tuple[str, float]]:
        """Return methods ranked by composite score (descending)."""
        return sorted(
            [(name, s.composite) for name, s in self.scores.items()],
            key=lambda x: x[1],
            reverse=True,
        )
