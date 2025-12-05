# src/motion_utils.py

import cv2
import numpy as np
from PIL import Image, ImageFilter


def detect_motion_variance(img_gray: np.ndarray) -> float:
    """
    Computes the Laplacian variance of a grayscale image.
    Input must be uint8.
    Lower values → more blur/motion.
    Typical threshold ~20–35.
    """
    # Ensure uint8
    if img_gray.dtype != np.uint8:
        img_gray = img_gray.astype(np.uint8)

    lap = cv2.Laplacian(img_gray, cv2.CV_64F)
    var = lap.var()
    return float(var)


def correct_motion_unsharp(img_pil: Image.Image, amount=1.5, radius=2):
    """
    Simple unsharp masking (demo-friendly motion correction).
    It sharpens edges and reduces blur.
    """
    return img_pil.filter(
        ImageFilter.UnsharpMask(radius=radius, percent=int(amount * 100), threshold=3)
    )


def detect_and_correct_motion(
    img_pil: Image.Image,
    detect_threshold: float = 25.0,
    strength: float = 1.0,
    kernel_size: int = 5,  # kept for signature compatibility, not used now
):
    """
    1) Detects motion based on Laplacian variance.
    2) Applies mild unsharp correction if motion is detected.
    3) Returns:
       - is_motion (bool)
       - score (float)
       - corrected_image (PIL.Image)
    """

    # Convert to grayscale uint8 array
    img_gray = np.array(img_pil.convert("L"))
    if img_gray.dtype != np.uint8:
        img_gray = img_gray.astype(np.uint8)

    # ---- 1) Detect motion
    score = detect_motion_variance(img_gray)
    is_motion = score < detect_threshold

    # ---- 2) Correct if needed
    if is_motion:
        corrected = correct_motion_unsharp(img_pil, amount=strength, radius=2)
    else:
        corrected = img_pil

    return is_motion, score, corrected
