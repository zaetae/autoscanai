#!/usr/bin/env python3
"""
Prompt Utilities for Segmentation

Helper functions for generating bounding boxes and prompts from heatmaps and masks.

Author: AutoScanAI Team
"""

import numpy as np
from typing import Tuple, Optional


def bbox_from_heatmap(
    heatmap: np.ndarray,
    thresh: float = 0.5,
    padding: int = 10
) -> Tuple[int, int, int, int]:
    """
    Extract bounding box from heatmap (e.g., GradCAM output).
    
    Args:
        heatmap: 2D heatmap array (H, W) with values in [0, 1]
        thresh: Threshold for binarizing heatmap (default: 0.5)
        padding: Padding to add around bbox in pixels (default: 10)
        
    Returns:
        bbox: (x0, y0, x1, y1) in pixel coordinates
        
    Raises:
        ValueError: If no pixels above threshold
    """
    # Threshold heatmap
    binary = heatmap > thresh
    
    if not binary.any():
        raise ValueError(
            f"No pixels above threshold {thresh} in heatmap. "
            f"Try lowering --bbox_thresh"
        )
    
    # Find bounding box
    rows = np.any(binary, axis=1)
    cols = np.any(binary, axis=0)
    
    y_min, y_max = np.where(rows)[0][[0, -1]]
    x_min, x_max = np.where(cols)[0][[0, -1]]
    
    # Add padding
    H, W = heatmap.shape
    x0 = max(0, x_min - padding)
    y0 = max(0, y_min - padding)
    x1 = min(W - 1, x_max + padding)
    y1 = min(H - 1, y_max + padding)
    
    return (x0, y0, x1, y1)


def bbox_from_mask(
    mask: np.ndarray,
    padding: int = 10
) -> Tuple[int, int, int, int]:
    """
    Extract bounding box from binary mask.
    
    Args:
        mask: Binary mask (H, W) with True/False or 0/1 values
        padding: Padding to add around bbox in pixels (default: 10)
        
    Returns:
        bbox: (x0, y0, x1, y1) in pixel coordinates
        
    Raises:
        ValueError: If mask is empty
    """
    mask = mask.astype(bool)
    
    if not mask.any():
        raise ValueError("Empty mask - cannot extract bounding box")
    
    # Find bounding box
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    
    y_min, y_max = np.where(rows)[0][[0, -1]]
    x_min, x_max = np.where(cols)[0][[0, -1]]
    
    # Add padding
    H, W = mask.shape
    x0 = max(0, x_min - padding)
    y0 = max(0, y_min - padding)
    x1 = min(W - 1, x_max + padding)
    y1 = min(H - 1, y_max + padding)
    
    return (x0, y0, x1, y1)


def bbox_from_image_threshold(
    image: np.ndarray,
    percentile: float = 90.0,
    padding: int = 10
) -> Tuple[int, int, int, int]:
    """
    Extract bounding box from image using intensity thresholding.
    
    Fallback method when no heatmap is available.
    
    Args:
        image: Grayscale image (H, W) with values in [0, 1]
        percentile: Intensity percentile for thresholding (default: 90)
        padding: Padding to add around bbox in pixels (default: 10)
        
    Returns:
        bbox: (x0, y0, x1, y1) in pixel coordinates
    """
    # Threshold at high percentile (bright regions)
    thresh = np.percentile(image, percentile)
    binary = image > thresh
    
    if not binary.any():
        # Fallback: return center region
        H, W = image.shape
        margin = min(H, W) // 4
        return (margin, margin, W - margin, H - margin)
    
    return bbox_from_mask(binary, padding=padding)


def visualize_bbox(
    image: np.ndarray,
    bbox: Tuple[int, int, int, int],
    color: Tuple[int, int, int] = (255, 0, 0),
    thickness: int = 2
) -> np.ndarray:
    """
    Draw bounding box on image for visualization.
    
    Args:
        image: Image array (H, W) or (H, W, 3)
        bbox: (x0, y0, x1, y1) in pixel coordinates
        color: RGB color tuple (default: red)
        thickness: Line thickness in pixels (default: 2)
        
    Returns:
        image_with_bbox: Image with bbox drawn
    """
    import cv2
    
    # Convert grayscale to RGB if needed
    if image.ndim == 2:
        image = np.stack([image] * 3, axis=-1)
    
    # Ensure uint8
    if image.dtype == np.float32 or image.dtype == np.float64:
        image = (image * 255).astype(np.uint8)
    
    image_with_bbox = image.copy()
    x0, y0, x1, y1 = bbox
    
    cv2.rectangle(image_with_bbox, (x0, y0), (x1, y1), color, thickness)
    
    return image_with_bbox
