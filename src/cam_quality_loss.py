#!/usr/bin/env python3
"""
CAM Quality Regularization Loss
=================================

Differentiable loss terms that encourage anatomically plausible CAM heatmaps:
  1. Entropy penalty       — penalizes diffuse, unfocused CAM activations
  2. Edge activation penalty — penalizes CAM activation at skull/image edges
  3. Compactness reward    — rewards concentrated CAM within brain mask

These losses operate on differentiable CAMs (FC weights × layer activations)
and can be backpropagated through the model during training.

Usage:
    cam = differentiable_cam(activations, fc_weights, target_classes)
    cam_loss, components = compute_cam_quality_loss(cam, brain_mask)
    total_loss = ce_loss + lambda_cam * cam_loss

Author: AutoScanAI Team
"""

import torch
import torch.nn.functional as F
from typing import Optional, Tuple, Dict


# =============================================================================
# Differentiable CAM
# =============================================================================

def differentiable_cam(
    activations: torch.Tensor,
    fc_weights: torch.Tensor,
    target_classes: torch.Tensor,
    input_size: Tuple[int, int] = (224, 224),
) -> torch.Tensor:
    """Compute differentiable Class Activation Maps.

    Uses FC layer weights + last-conv activations (original CAM method,
    Zhou et al. 2016).  Fully differentiable for backpropagation.

    Args:
        activations: Feature maps from last conv layer (B, C, h, w).
        fc_weights: FC layer weight matrix (num_classes, C).
        target_classes: Target class indices (B,).
        input_size: Output CAM spatial size.

    Returns:
        CAM heatmaps (B, H, W) in [0, 1], differentiable.
    """
    B = activations.shape[0]

    # Class-specific weights: (B, C)
    weights = fc_weights[target_classes]

    # Weighted combination: sum over channels
    cam = (activations * weights[:, :, None, None]).sum(dim=1)  # (B, h, w)
    cam = F.relu(cam)

    # Upsample to input size
    cam = F.interpolate(
        cam.unsqueeze(1), size=input_size, mode="bilinear", align_corners=False
    ).squeeze(1)  # (B, H, W)

    # Per-sample normalize to [0, 1]
    flat = cam.view(B, -1)
    cam_min = flat.min(dim=1)[0].view(B, 1, 1)
    cam_max = flat.max(dim=1)[0].view(B, 1, 1)
    cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)

    return cam


# =============================================================================
# Loss 1: CAM Entropy Penalty
# =============================================================================

def cam_entropy_loss(cam: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Penalize high spatial entropy of CAM (encourages focused activation).

    Treats each CAM as a spatial probability distribution and computes
    normalized Shannon entropy.  High entropy = diffuse = penalized.

    Args:
        cam: CAM heatmaps (B, H, W) in [0, 1].
        eps: Numerical stability constant.

    Returns:
        Scalar loss (mean normalized entropy), in ~[0, 1].
    """
    B = cam.shape[0]
    flat = cam.view(B, -1)

    # Normalize to probability distribution
    total = flat.sum(dim=1, keepdim=True) + eps
    p = flat / total

    # Shannon entropy
    log_p = torch.log(p + eps)
    entropy = -(p * log_p).sum(dim=1)  # (B,)

    # Normalize by max possible entropy
    max_entropy = torch.log(torch.tensor(float(flat.shape[1]), device=cam.device))
    normalized = entropy / (max_entropy + eps)

    return normalized.mean()


# =============================================================================
# Loss 2: Edge Activation Penalty
# =============================================================================

def cam_edge_activation_loss(
    cam: torch.Tensor,
    brain_mask: Optional[torch.Tensor] = None,
    edge_width: int = 15,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Penalize CAM activation at edges (skull boundary or image border).

    If brain_mask is provided, the edge zone is the dilated boundary of the
    brain mask (approximating the skull region).  Otherwise, uses image border.

    Args:
        cam: CAM heatmaps (B, H, W) in [0, 1].
        brain_mask: Binary brain masks (B, H, W) as float tensor.
        edge_width: Width of edge zone in pixels.
        eps: Numerical stability constant.

    Returns:
        Scalar loss: mean fraction of CAM activation in edge zone.
    """
    B, H, W = cam.shape

    if brain_mask is not None:
        # Skull zone = dilated brain mask − brain mask
        kernel_size = 2 * edge_width + 1
        padding = edge_width
        brain_float = brain_mask.float().unsqueeze(1)  # (B, 1, H, W)
        dilated = F.max_pool2d(
            brain_float, kernel_size=kernel_size, stride=1, padding=padding,
        ).squeeze(1)  # (B, H, W)
        edge_zone = (dilated - brain_mask.float()).clamp(0, 1)
    else:
        # Image border
        edge_zone = torch.zeros(B, H, W, device=cam.device)
        edge_zone[:, :edge_width, :] = 1.0
        edge_zone[:, -edge_width:, :] = 1.0
        edge_zone[:, :, :edge_width] = 1.0
        edge_zone[:, :, -edge_width:] = 1.0

    edge_activation = (cam * edge_zone).sum(dim=(1, 2))
    total_activation = cam.sum(dim=(1, 2)) + eps
    edge_ratio = edge_activation / total_activation

    return edge_ratio.mean()


# =============================================================================
# Loss 3: Compactness Reward
# =============================================================================

def cam_compactness_loss(
    cam: torch.Tensor,
    brain_mask: Optional[torch.Tensor] = None,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Reward compact CAM activation within brain mask.

    Two sub-components:
      1. Brain containment — penalize activation outside brain mask
      2. Spatial compactness — penalize high spatial variance of activation

    Args:
        cam: CAM heatmaps (B, H, W) in [0, 1].
        brain_mask: Binary brain masks (B, H, W) as float tensor.
        eps: Numerical stability constant.

    Returns:
        Scalar loss combining containment and compactness penalties.
    """
    B, H, W = cam.shape

    loss = torch.tensor(0.0, device=cam.device, dtype=cam.dtype)

    # Sub-component 1: brain containment
    if brain_mask is not None:
        outside = (cam * (1.0 - brain_mask.float())).sum(dim=(1, 2))
        total = cam.sum(dim=(1, 2)) + eps
        loss = loss + (outside / total).mean()

    # Sub-component 2: spatial compactness (penalize spread)
    y_coords = torch.arange(H, device=cam.device, dtype=cam.dtype).view(1, H, 1) / H
    x_coords = torch.arange(W, device=cam.device, dtype=cam.dtype).view(1, 1, W) / W

    flat = cam.view(B, -1)
    total = flat.sum(dim=1, keepdim=True) + eps
    p = (flat / total).view(B, H, W)

    # Weighted mean coordinates
    mean_y = (p * y_coords).sum(dim=(1, 2))
    mean_x = (p * x_coords).sum(dim=(1, 2))

    # Weighted variance
    var_y = (p * (y_coords - mean_y.view(B, 1, 1)) ** 2).sum(dim=(1, 2))
    var_x = (p * (x_coords - mean_x.view(B, 1, 1)) ** 2).sum(dim=(1, 2))

    spatial_spread = torch.sqrt(var_y + var_x + eps)
    loss = loss + spatial_spread.mean() * 2.0  # scale to ~[0,1]

    return loss


# =============================================================================
# Combined Loss
# =============================================================================

def compute_cam_quality_loss(
    cam: torch.Tensor,
    brain_mask: Optional[torch.Tensor] = None,
    w_entropy: float = 1.0,
    w_edge: float = 1.0,
    w_compactness: float = 1.0,
    edge_width: int = 15,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute combined CAM quality regularization loss.

    total = w_entropy * entropy + w_edge * edge + w_compactness * compactness

    Args:
        cam: Differentiable CAM heatmaps (B, H, W).
        brain_mask: Binary brain masks (B, H, W).  Optional.
        w_entropy: Weight for entropy penalty.
        w_edge: Weight for edge activation penalty.
        w_compactness: Weight for compactness penalty.
        edge_width: Pixel width for edge zone computation.

    Returns:
        (total_loss, component_dict) where component_dict has individual
        loss values for logging.
    """
    l_entropy = cam_entropy_loss(cam)
    l_edge = cam_edge_activation_loss(cam, brain_mask, edge_width=edge_width)
    l_compact = cam_compactness_loss(cam, brain_mask)

    total = w_entropy * l_entropy + w_edge * l_edge + w_compactness * l_compact

    components = {
        "entropy": float(l_entropy.detach()),
        "edge": float(l_edge.detach()),
        "compactness": float(l_compact.detach()),
        "total": float(total.detach()),
    }

    return total, components
