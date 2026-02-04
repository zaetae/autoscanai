#!/usr/bin/env python3
"""
CAM Methods Module
==================

Implementations of various Class Activation Mapping methods:
- GradCAM: Gradient-weighted Class Activation Mapping
- GradCAM++: Improved GradCAM with pixel-wise weighting
- LayerCAM: Layer-wise relevance mapping

All methods produce normalized heatmaps in [0, 1] range.

References:
    GradCAM: Selvaraju et al. "Grad-CAM: Visual Explanations from Deep Networks"
    GradCAM++: Chattopadhay et al. "Grad-CAM++: Generalized Gradient-based Visual Explanations"
    LayerCAM: Jiang et al. "LayerCAM: Exploring Hierarchical Class Activation Maps"

Author: AutoScanAI Team
"""

import numpy as np
from typing import Literal, Tuple, Dict, Any
import logging

logger = logging.getLogger(__name__)

# Supported CAM methods
CAM_METHODS = ('gradcam', 'gradcampp', 'layercam')
CAMMethod = Literal['gradcam', 'gradcampp', 'layercam']


def compute_cam(
    activation: np.ndarray,
    gradient: np.ndarray,
    method: CAMMethod = 'gradcam',
    debug: bool = False
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Compute Class Activation Map using specified method.

    All methods use the same inputs but differ in how they compute weights
    and combine activation maps.

    Args:
        activation: Feature map activations (C, H, W) from forward hook
        gradient: Gradients w.r.t. activations (C, H, W) from backward hook
        method: CAM method - 'gradcam', 'gradcampp', or 'layercam'
        debug: Enable debug logging

    Returns:
        (cam, info) where:
            - cam: Normalized CAM heatmap (H, W) in [0, 1]
            - info: Dict with method-specific stats for debugging
    """
    if method == 'gradcam':
        return _compute_gradcam(activation, gradient, debug)
    elif method == 'gradcampp':
        return _compute_gradcampp(activation, gradient, debug)
    elif method == 'layercam':
        return _compute_layercam(activation, gradient, debug)
    else:
        raise ValueError(f"Unknown CAM method: {method}. Supported: {CAM_METHODS}")


def _compute_gradcam(
    activation: np.ndarray,
    gradient: np.ndarray,
    debug: bool = False
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Standard GradCAM: Global Average Pooling of gradients as weights.

    CAM = ReLU(sum_k(w_k * A_k))
    where w_k = GAP(dY/dA_k) = (1/Z) * sum_{i,j} (dY/dA_k)_{i,j}

    This is the original GradCAM formulation.
    """
    info = {'method': 'gradcam'}

    # Global average pooling of gradients -> channel weights
    # Shape: (C,)
    weights = np.mean(gradient, axis=(1, 2))

    if debug:
        logger.info(f"[GradCAM] Weights shape: {weights.shape}")
        logger.info(f"[GradCAM] Weights stats - min: {weights.min():.6f}, "
                   f"max: {weights.max():.6f}, mean: {weights.mean():.6f}")

    info['weights_stats'] = {
        'min': float(weights.min()),
        'max': float(weights.max()),
        'mean': float(weights.mean()),
        'std': float(weights.std()),
    }

    # Weighted combination of activation maps
    # Shape: (H, W)
    cam = np.zeros(activation.shape[1:], dtype=np.float32)
    for k, w in enumerate(weights):
        cam += w * activation[k]

    # Apply ReLU (we only want positive contributions)
    cam = np.maximum(cam, 0)

    # Normalize to [0, 1]
    cam = _normalize_cam(cam)

    info['cam_raw_stats'] = {
        'shape': list(cam.shape),
        'min': float(cam.min()),
        'max': float(cam.max()),
        'mean': float(cam.mean()),
    }

    return cam, info


def _compute_gradcampp(
    activation: np.ndarray,
    gradient: np.ndarray,
    debug: bool = False
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    GradCAM++: Uses pixel-wise weighting of gradients.

    Improves on GradCAM by using second and third-order gradients to
    compute pixel-wise weights alpha_{k,i,j}, which better captures
    multi-instance localization.

    CAM = ReLU(sum_k(w_k * A_k))
    where w_k = sum_{i,j}(alpha_{k,i,j} * ReLU(dY/dA_k)_{i,j})

    alpha_{k,i,j} = (dY/dA_k)^2 / (2*(dY/dA_k)^2 + sum_ab(A_k)*(dY/dA_k)^3 + eps)

    This gives better localization when multiple objects are present.
    """
    info = {'method': 'gradcampp'}

    C, H, W = activation.shape
    eps = 1e-7

    # Compute alpha weights (pixel-wise importance)
    # grad_squared = (dY/dA)^2
    grad_squared = gradient ** 2

    # grad_cubed = (dY/dA)^3
    grad_cubed = gradient ** 3

    # Sum of activations per channel (for normalization)
    # Shape: (C, 1, 1)
    activation_sum = np.sum(activation, axis=(1, 2), keepdims=True)

    # Alpha computation (Eq. 8 in GradCAM++ paper)
    # alpha = grad^2 / (2*grad^2 + activation_sum * grad^3 + eps)
    numerator = grad_squared
    denominator = 2.0 * grad_squared + activation_sum * grad_cubed + eps
    alpha = numerator / denominator

    # Only consider positive gradients (class-specific)
    # w_k = sum_{i,j}(alpha * ReLU(grad))
    positive_grad = np.maximum(gradient, 0)
    weights = np.sum(alpha * positive_grad, axis=(1, 2))

    if debug:
        logger.info(f"[GradCAM++] Alpha shape: {alpha.shape}")
        logger.info(f"[GradCAM++] Weights stats - min: {weights.min():.6f}, "
                   f"max: {weights.max():.6f}, mean: {weights.mean():.6f}")

    info['weights_stats'] = {
        'min': float(weights.min()),
        'max': float(weights.max()),
        'mean': float(weights.mean()),
        'std': float(weights.std()),
    }
    info['alpha_stats'] = {
        'min': float(alpha.min()),
        'max': float(alpha.max()),
        'mean': float(alpha.mean()),
    }

    # Weighted combination
    cam = np.zeros((H, W), dtype=np.float32)
    for k, w in enumerate(weights):
        cam += w * activation[k]

    # ReLU
    cam = np.maximum(cam, 0)

    # Normalize
    cam = _normalize_cam(cam)

    info['cam_raw_stats'] = {
        'shape': list(cam.shape),
        'min': float(cam.min()),
        'max': float(cam.max()),
        'mean': float(cam.mean()),
    }

    return cam, info


def _compute_layercam(
    activation: np.ndarray,
    gradient: np.ndarray,
    debug: bool = False
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    LayerCAM: Element-wise gradient * activation with ReLU.

    Unlike GradCAM which uses global weights, LayerCAM preserves spatial
    information by computing element-wise products and summing.

    CAM = ReLU(sum_k(ReLU(dY/dA_k) * A_k))

    This produces sharper, more localized heatmaps because spatial
    gradients are preserved rather than averaged.
    """
    info = {'method': 'layercam'}

    C, H, W = activation.shape

    # Element-wise: ReLU(gradient) * activation
    # Only positive gradients contribute (class-specific)
    positive_grad = np.maximum(gradient, 0)

    # Element-wise product for each channel
    weighted_activation = positive_grad * activation

    if debug:
        logger.info(f"[LayerCAM] Weighted activation shape: {weighted_activation.shape}")
        logger.info(f"[LayerCAM] Positive grad ratio: "
                   f"{(gradient > 0).sum() / gradient.size:.4f}")

    info['positive_grad_ratio'] = float((gradient > 0).sum() / gradient.size)

    # Sum across channels
    cam = np.sum(weighted_activation, axis=0)

    # ReLU on final CAM
    cam = np.maximum(cam, 0)

    # Normalize
    cam = _normalize_cam(cam)

    info['cam_raw_stats'] = {
        'shape': list(cam.shape),
        'min': float(cam.min()),
        'max': float(cam.max()),
        'mean': float(cam.mean()),
    }

    return cam, info


def _normalize_cam(cam: np.ndarray) -> np.ndarray:
    """
    Normalize CAM to [0, 1] range.

    Consistent normalization across all methods:
    1. Clip negative values to 0 (should already be done by ReLU)
    2. Divide by max if max > 0
    3. Ensure float32 output
    """
    cam = np.clip(cam, 0, None)

    cam_max = cam.max()
    if cam_max > 0:
        cam = cam / cam_max

    return cam.astype(np.float32)


def compute_cam_metrics(cam: np.ndarray, threshold: float = 0.3) -> Dict[str, float]:
    """
    Compute metrics for CAM comparison.

    Args:
        cam: Normalized CAM heatmap (H, W) in [0, 1]
        threshold: Threshold for binary mask (for coverage)

    Returns:
        Dict with metrics:
            - coverage: Percentage of pixels above threshold
            - peakiness: max / mean ratio (higher = more focused)
            - entropy: Spatial entropy (lower = more focused)
            - center_mass: Distance of intensity centroid from center
    """
    from scipy import ndimage

    h, w = cam.shape

    # Coverage: fraction of pixels above threshold
    binary = cam >= threshold
    coverage = float(binary.sum() / binary.size) * 100

    # Peakiness: max / mean (how focused is the activation)
    mean_val = cam.mean()
    peakiness = float(cam.max() / mean_val) if mean_val > 1e-8 else 0.0

    # Entropy: spatial entropy of normalized distribution
    flat = cam.flatten()
    flat_pos = flat[flat > 1e-8]
    if len(flat_pos) > 0:
        probs = flat_pos / flat_pos.sum()
        entropy = float(-np.sum(probs * np.log2(probs + 1e-10)))
    else:
        entropy = 0.0

    # Center of mass: distance from image center (normalized)
    if cam.sum() > 0:
        cy, cx = ndimage.center_of_mass(cam)
        # Normalize to [0, 1] where 0 = center, 1 = corner
        center_y, center_x = h / 2, w / 2
        dist = np.sqrt((cy - center_y)**2 + (cx - center_x)**2)
        max_dist = np.sqrt(center_y**2 + center_x**2)
        center_mass = float(dist / max_dist)
    else:
        center_mass = 0.5

    return {
        'coverage': coverage,
        'peakiness': peakiness,
        'entropy': entropy,
        'center_mass': center_mass,
    }


# =============================================================================
# MODULE EXPORTS
# =============================================================================

__all__ = [
    'CAM_METHODS',
    'CAMMethod',
    'compute_cam',
    'compute_cam_metrics',
]


if __name__ == '__main__':
    # Quick test with random data
    print("Testing CAM methods with random activations/gradients...")

    # Simulate feature maps (512 channels, 7x7 spatial)
    C, H, W = 512, 7, 7
    activation = np.random.randn(C, H, W).astype(np.float32)
    gradient = np.random.randn(C, H, W).astype(np.float32)

    for method in CAM_METHODS:
        cam, info = compute_cam(activation, gradient, method=method, debug=True)
        metrics = compute_cam_metrics(cam)
        print(f"\n{method.upper()}:")
        print(f"  CAM shape: {cam.shape}")
        print(f"  CAM range: [{cam.min():.4f}, {cam.max():.4f}]")
        print(f"  Coverage: {metrics['coverage']:.2f}%")
        print(f"  Peakiness: {metrics['peakiness']:.2f}")
        print(f"  Entropy: {metrics['entropy']:.2f}")
