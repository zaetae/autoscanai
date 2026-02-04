#!/usr/bin/env python3
"""
Safe Resize Utilities for AutoScanAI
=====================================

Provides wrapper functions for resize operations that enforce correct W/H ordering
and include runtime assertions to catch dimension swaps.

Library conventions reminder:
- PIL Image.resize((W, H)) - WIDTH first
- cv2.resize(image, (W, H)) - WIDTH first
- skimage.transform.resize(image, (H, W)) - HEIGHT first
- torch.nn.functional.interpolate(size=(H, W)) - HEIGHT first
- torchvision.transforms.Resize((H, W)) - HEIGHT first

Usage:
    from resize_utils import (
        safe_pil_resize,
        safe_skimage_resize,
        safe_cam_to_original,
        assert_dimensions_match,
    )

Author: AutoScanAI Team
Date: January 2025
"""

import numpy as np
from PIL import Image
from skimage.transform import resize as sk_resize
import torch
import torch.nn.functional as F
from typing import Tuple, Union, Optional
import warnings


# =============================================================================
# DIMENSION ASSERTIONS
# =============================================================================

def assert_dimensions_match(
    array1: np.ndarray,
    array2: np.ndarray,
    context: str = "",
) -> None:
    """
    Assert two arrays have matching spatial dimensions.

    Args:
        array1: First array (H, W) or (H, W, C)
        array2: Second array (H, W) or (H, W, C)
        context: Description for error message
    """
    shape1 = array1.shape[:2]
    shape2 = array2.shape[:2]

    if shape1 != shape2:
        raise ValueError(
            f"Dimension mismatch {context}: "
            f"array1 shape {array1.shape} vs array2 shape {array2.shape}. "
            f"Spatial dims: {shape1} vs {shape2}"
        )


def assert_no_wh_swap(
    result_shape: Tuple[int, ...],
    expected_h: int,
    expected_w: int,
    operation: str = "resize",
) -> None:
    """
    Assert the resize operation produced expected dimensions.

    Args:
        result_shape: Shape of the result array
        expected_h: Expected height
        expected_w: Expected width
        operation: Description of the operation
    """
    actual_h, actual_w = result_shape[:2]

    if (actual_h, actual_w) != (expected_h, expected_w):
        # Check if it looks like a W/H swap
        if (actual_h, actual_w) == (expected_w, expected_h):
            raise ValueError(
                f"W/H SWAP DETECTED in {operation}! "
                f"Expected (H={expected_h}, W={expected_w}), "
                f"got (H={actual_h}, W={actual_w}). "
                f"Check the argument order for the resize function."
            )
        else:
            raise ValueError(
                f"Unexpected dimensions in {operation}: "
                f"expected (H={expected_h}, W={expected_w}), "
                f"got (H={actual_h}, W={actual_w})"
            )


def warn_aspect_ratio_change(
    original_shape: Tuple[int, int],
    target_shape: Tuple[int, int],
    threshold: float = 0.1,
    context: str = "",
) -> None:
    """
    Warn if aspect ratio changes significantly.

    Args:
        original_shape: (H, W) of original
        target_shape: (H, W) of target
        threshold: Maximum allowed aspect ratio change (0.1 = 10%)
        context: Description for warning message
    """
    orig_aspect = original_shape[1] / original_shape[0]  # W/H
    target_aspect = target_shape[1] / target_shape[0]

    change = abs(orig_aspect - target_aspect) / orig_aspect

    if change > threshold:
        warnings.warn(
            f"Significant aspect ratio change {context}: "
            f"original {orig_aspect:.3f} → target {target_aspect:.3f} "
            f"({change*100:.1f}% change)"
        )


# =============================================================================
# SAFE PIL RESIZE
# =============================================================================

def safe_pil_resize(
    image: Union[Image.Image, np.ndarray],
    target_width: int,
    target_height: int,
    resample: int = Image.BILINEAR,
    check_swap: bool = True,
) -> np.ndarray:
    """
    Safely resize using PIL with explicit W/H parameters.

    PIL uses (W, H) order. This function makes it explicit to avoid confusion.

    Args:
        image: PIL Image or numpy array
        target_width: Target width (explicit)
        target_height: Target height (explicit)
        resample: PIL resampling filter
        check_swap: Whether to assert no W/H swap occurred

    Returns:
        Resized numpy array with shape (target_height, target_width)
    """
    if isinstance(image, np.ndarray):
        if image.ndim == 3 and image.shape[2] == 1:
            image = image[:, :, 0]
        pil_image = Image.fromarray(image)
    else:
        pil_image = image

    # PIL resize takes (W, H)
    resized_pil = pil_image.resize((target_width, target_height), resample)
    result = np.array(resized_pil)

    if check_swap:
        assert_no_wh_swap(
            result.shape,
            expected_h=target_height,
            expected_w=target_width,
            operation="safe_pil_resize"
        )

    return result


# =============================================================================
# SAFE SKIMAGE RESIZE
# =============================================================================

def safe_skimage_resize(
    image: np.ndarray,
    target_height: int,
    target_width: int,
    order: int = 1,
    preserve_range: bool = True,
    anti_aliasing: bool = True,
    check_swap: bool = True,
) -> np.ndarray:
    """
    Safely resize using skimage with explicit H/W parameters.

    skimage uses (H, W) order. This function makes it explicit.

    Args:
        image: Input numpy array
        target_height: Target height (explicit)
        target_width: Target width (explicit)
        order: Interpolation order (0=nearest, 1=bilinear, 3=cubic)
        preserve_range: Keep original value range
        anti_aliasing: Apply anti-aliasing filter
        check_swap: Whether to assert no W/H swap occurred

    Returns:
        Resized numpy array with shape (target_height, target_width)
    """
    # skimage resize takes (H, W)
    result = sk_resize(
        image,
        (target_height, target_width),
        order=order,
        preserve_range=preserve_range,
        anti_aliasing=anti_aliasing,
    )

    if check_swap:
        assert_no_wh_swap(
            result.shape,
            expected_h=target_height,
            expected_w=target_width,
            operation="safe_skimage_resize"
        )

    return result


# =============================================================================
# SAFE CAM RESIZE
# =============================================================================

def safe_cam_to_original(
    cam: np.ndarray,
    original_size: Tuple[int, int],
    original_size_format: str = "hw",
    order: int = 1,
) -> np.ndarray:
    """
    Safely resize CAM heatmap to original image dimensions.

    This is the most common source of W/H bugs. The function explicitly
    handles the size format to avoid confusion.

    Args:
        cam: CAM heatmap, typically (7, 7) or (IMG_SIZE, IMG_SIZE)
        original_size: Target size tuple
        original_size_format: How original_size is formatted:
            - "hw": (height, width) - numpy/skimage convention
            - "wh": (width, height) - PIL convention
        order: Interpolation order

    Returns:
        Resized CAM with shape (original_height, original_width)
    """
    if original_size_format == "hw":
        target_h, target_w = original_size
    elif original_size_format == "wh":
        target_w, target_h = original_size
    else:
        raise ValueError(f"Unknown original_size_format: {original_size_format}")

    # Use skimage which takes (H, W)
    result = sk_resize(
        cam,
        (target_h, target_w),
        order=order,
        preserve_range=True,
        anti_aliasing=(order > 0),
    )

    assert_no_wh_swap(
        result.shape,
        expected_h=target_h,
        expected_w=target_w,
        operation=f"safe_cam_to_original(format={original_size_format})"
    )

    return result.astype(np.float32)


def safe_cam_from_pil_size(
    cam: np.ndarray,
    pil_image_size: Tuple[int, int],
    order: int = 1,
) -> np.ndarray:
    """
    Resize CAM to match PIL Image.size (which is W, H).

    This is a convenience wrapper for the common pattern where original_size
    comes from PIL Image.size property.

    Args:
        cam: CAM heatmap
        pil_image_size: Result of Image.size, which is (W, H)
        order: Interpolation order

    Returns:
        Resized CAM matching the PIL image dimensions
    """
    # PIL size is (W, H), we need to swap for skimage
    target_w, target_h = pil_image_size
    return safe_cam_to_original(cam, (target_h, target_w), original_size_format="hw", order=order)


# =============================================================================
# SAFE TORCH INTERPOLATE
# =============================================================================

def safe_torch_interpolate(
    tensor: torch.Tensor,
    target_height: int,
    target_width: int,
    mode: str = 'bilinear',
    align_corners: Optional[bool] = None,
    check_swap: bool = True,
) -> torch.Tensor:
    """
    Safely resize tensor with explicit H/W parameters.

    torch.nn.functional.interpolate uses (H, W) order.

    Args:
        tensor: Input tensor (B, C, H, W) or (C, H, W)
        target_height: Target height (explicit)
        target_width: Target width (explicit)
        mode: Interpolation mode
        align_corners: Align corners parameter
        check_swap: Whether to assert no W/H swap occurred

    Returns:
        Resized tensor
    """
    was_3d = tensor.dim() == 3
    if was_3d:
        tensor = tensor.unsqueeze(0)

    kwargs = {'size': (target_height, target_width), 'mode': mode}
    if align_corners is not None and mode in ('linear', 'bilinear', 'bicubic', 'trilinear'):
        kwargs['align_corners'] = align_corners

    result = F.interpolate(tensor, **kwargs)

    if was_3d:
        result = result.squeeze(0)

    if check_swap:
        actual_h = result.shape[-2]
        actual_w = result.shape[-1]
        if (actual_h, actual_w) != (target_height, target_width):
            raise ValueError(
                f"torch interpolate W/H issue: "
                f"expected (H={target_height}, W={target_width}), "
                f"got (H={actual_h}, W={actual_w})"
            )

    return result


# =============================================================================
# DEBUG UTILITIES
# =============================================================================

def print_resize_debug_info(
    source_array: np.ndarray,
    target_array: np.ndarray,
    operation: str = "resize",
) -> None:
    """Print debug info about a resize operation."""
    print(f"\n{'='*50}")
    print(f"RESIZE DEBUG: {operation}")
    print(f"{'='*50}")
    print(f"Source shape: {source_array.shape}")
    print(f"  → Height (H): {source_array.shape[0]}")
    print(f"  → Width (W): {source_array.shape[1]}")
    print(f"Target shape: {target_array.shape}")
    print(f"  → Height (H): {target_array.shape[0]}")
    print(f"  → Width (W): {target_array.shape[1]}")

    # Check aspect ratio
    src_aspect = source_array.shape[1] / source_array.shape[0]
    tgt_aspect = target_array.shape[1] / target_array.shape[0]
    print(f"Aspect ratios: {src_aspect:.3f} → {tgt_aspect:.3f}")

    # Value range
    print(f"Value range: [{source_array.min():.3f}, {source_array.max():.3f}] → "
          f"[{target_array.min():.3f}, {target_array.max():.3f}]")
    print(f"{'='*50}\n")


# =============================================================================
# LIBRARY CONVENTION REFERENCE
# =============================================================================

RESIZE_CONVENTIONS = """
RESIZE LIBRARY CONVENTIONS - QUICK REFERENCE
=============================================

Library                    | Size Order  | Example
---------------------------|-------------|---------------------------
PIL Image.resize()         | (W, H)      | img.resize((640, 480))
cv2.resize()               | (W, H)      | cv2.resize(img, (640, 480))
skimage.transform.resize() | (H, W)      | resize(img, (480, 640))
torch.nn.functional.interpolate() | (H, W)| F.interpolate(t, size=(480, 640))
torchvision.transforms.Resize() | (H, W) | Resize((480, 640))
numpy array shape          | (H, W, C)   | arr.shape = (480, 640, 3)

COMMON PATTERNS:
----------------
# From PIL to skimage: swap the order!
pil_size = img.size  # (W, H) = (640, 480)
sk_resize(arr, (pil_size[1], pil_size[0]))  # (H, W) = (480, 640)

# From numpy shape to PIL: swap the order!
np_shape = arr.shape  # (H, W) = (480, 640)
img.resize((np_shape[1], np_shape[0]))  # (W, H) = (640, 480)
"""


def print_resize_conventions():
    """Print resize library conventions reference."""
    print(RESIZE_CONVENTIONS)


# =============================================================================
# MODULE EXPORTS
# =============================================================================

__all__ = [
    # Assertions
    'assert_dimensions_match',
    'assert_no_wh_swap',
    'warn_aspect_ratio_change',
    # Safe resize functions
    'safe_pil_resize',
    'safe_skimage_resize',
    'safe_cam_to_original',
    'safe_cam_from_pil_size',
    'safe_torch_interpolate',
    # Debug utilities
    'print_resize_debug_info',
    'print_resize_conventions',
    'RESIZE_CONVENTIONS',
]


if __name__ == "__main__":
    print_resize_conventions()
