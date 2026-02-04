#!/usr/bin/env python3
"""
Preprocessing Enhancement Module

Provides optional ACEA-style preprocessing enhancements applied BEFORE
localization/segmentation:
1. CLAHE (Contrast-Limited Adaptive Histogram Equalization)
2. Median filtering for noise reduction
3. Intensity normalization

All features are OFF by default and controlled via config flags.

Author: AutoScanAI Team
"""

import numpy as np
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, Tuple, Dict, Any
import cv2
from PIL import Image


@dataclass
class PreprocessingConfig:
    """
    Configuration for preprocessing enhancement.

    All features are OFF by default to maintain backward compatibility.
    """
    # Master switch
    enable_enhancement: bool = False

    # CLAHE parameters
    clahe_clip_limit: float = 2.0
    clahe_tile_grid: Tuple[int, int] = (8, 8)

    # Median filter parameters
    median_kernel: int = 0  # 0 = disabled, odd values only (3, 5, 7)

    # Intensity normalization
    normalize_output: bool = True  # Ensure output is in [0, 255] uint8

    # Debug output
    save_debug_images: bool = True

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'PreprocessingConfig':
        """Create config from dictionary."""
        config = cls()
        for key, value in d.items():
            if hasattr(config, key):
                if key == 'clahe_tile_grid' and isinstance(value, (list, tuple)):
                    setattr(config, key, tuple(value))
                else:
                    setattr(config, key, value)
        return config

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return {
            'enable_enhancement': self.enable_enhancement,
            'clahe_clip_limit': self.clahe_clip_limit,
            'clahe_tile_grid': list(self.clahe_tile_grid),
            'median_kernel': self.median_kernel,
            'normalize_output': self.normalize_output,
            'save_debug_images': self.save_debug_images
        }


@dataclass
class EnhancementResult:
    """Container for preprocessing enhancement outputs."""

    # Enhanced image
    enhanced_image: np.ndarray

    # Original image (for reference)
    original_image: np.ndarray

    # What was applied
    enhancement_applied: bool
    clahe_applied: bool
    median_applied: bool

    # Parameters used
    clahe_clip_limit: Optional[float] = None
    clahe_tile_grid: Optional[Tuple[int, int]] = None
    median_kernel: Optional[int] = None

    # Quality metrics
    contrast_ratio_before: float = 0.0
    contrast_ratio_after: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Convert to JSON-serializable dictionary."""
        return {
            'enhancement_applied': self.enhancement_applied,
            'clahe_applied': self.clahe_applied,
            'median_applied': self.median_applied,
            'clahe_clip_limit': self.clahe_clip_limit,
            'clahe_tile_grid': list(self.clahe_tile_grid) if self.clahe_tile_grid else None,
            'median_kernel': self.median_kernel,
            'contrast_ratio_before': float(self.contrast_ratio_before),
            'contrast_ratio_after': float(self.contrast_ratio_after)
        }


class PreprocessingEnhancer:
    """
    ACEA-style preprocessing enhancement for brain MRI images.

    Applies optional CLAHE and median filtering to improve
    subsequent localization and segmentation quality.
    """

    def __init__(
        self,
        config: Optional[PreprocessingConfig] = None,
        verbose: bool = False
    ):
        """
        Initialize enhancer.

        Args:
            config: Preprocessing configuration (default: all OFF)
            verbose: Print debug info
        """
        self.config = config or PreprocessingConfig()
        self.verbose = verbose

    def enhance(
        self,
        image: np.ndarray,
        output_dir: Optional[Path] = None
    ) -> EnhancementResult:
        """
        Apply preprocessing enhancement to image.

        Args:
            image: Input image (H, W) grayscale or (H, W, 3) RGB
            output_dir: Optional directory to save debug images

        Returns:
            EnhancementResult with enhanced image and metadata
        """
        # Store original
        original = image.copy()

        # Ensure uint8
        if image.dtype != np.uint8:
            if image.max() <= 1.0:
                image = (image * 255).astype(np.uint8)
            else:
                image = image.astype(np.uint8)

        # Convert to grayscale if needed
        if len(image.shape) == 3 and image.shape[2] == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image

        # Compute contrast ratio before
        contrast_before = self._compute_contrast_ratio(gray)

        # Check if enhancement is enabled
        if not self.config.enable_enhancement:
            if self.verbose:
                print("[PREPROCESS] Enhancement disabled, returning original image")

            return EnhancementResult(
                enhanced_image=original,
                original_image=original,
                enhancement_applied=False,
                clahe_applied=False,
                median_applied=False,
                contrast_ratio_before=contrast_before,
                contrast_ratio_after=contrast_before
            )

        enhanced = gray.copy()
        clahe_applied = False
        median_applied = False

        # Step 1: Apply CLAHE
        if self.config.clahe_clip_limit > 0:
            enhanced = self._apply_clahe(
                enhanced,
                self.config.clahe_clip_limit,
                self.config.clahe_tile_grid
            )
            clahe_applied = True
            if self.verbose:
                print(f"[PREPROCESS] CLAHE applied: clip={self.config.clahe_clip_limit}, "
                      f"grid={self.config.clahe_tile_grid}")

        # Step 2: Apply median filter
        if self.config.median_kernel > 0:
            kernel = self.config.median_kernel
            # Ensure odd kernel
            if kernel % 2 == 0:
                kernel += 1
            enhanced = cv2.medianBlur(enhanced, kernel)
            median_applied = True
            if self.verbose:
                print(f"[PREPROCESS] Median filter applied: kernel={kernel}")

        # Step 3: Normalize output if requested
        if self.config.normalize_output:
            enhanced = self._normalize_intensity(enhanced)

        # Compute contrast ratio after
        contrast_after = self._compute_contrast_ratio(enhanced)

        if self.verbose:
            print(f"[PREPROCESS] Contrast ratio: {contrast_before:.3f} -> {contrast_after:.3f}")

        # Convert back to 3-channel if original was RGB
        if len(original.shape) == 3 and original.shape[2] == 3:
            enhanced = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)

        # Save debug images
        if output_dir and self.config.save_debug_images:
            self._save_debug_images(original, enhanced, output_dir)

        return EnhancementResult(
            enhanced_image=enhanced,
            original_image=original,
            enhancement_applied=True,
            clahe_applied=clahe_applied,
            median_applied=median_applied,
            clahe_clip_limit=self.config.clahe_clip_limit if clahe_applied else None,
            clahe_tile_grid=self.config.clahe_tile_grid if clahe_applied else None,
            median_kernel=self.config.median_kernel if median_applied else None,
            contrast_ratio_before=contrast_before,
            contrast_ratio_after=contrast_after
        )

    def _apply_clahe(
        self,
        image: np.ndarray,
        clip_limit: float,
        tile_grid: Tuple[int, int]
    ) -> np.ndarray:
        """
        Apply Contrast-Limited Adaptive Histogram Equalization.

        CLAHE divides the image into tiles and applies histogram
        equalization locally, with contrast limiting to avoid
        over-amplification of noise.
        """
        clahe = cv2.createCLAHE(
            clipLimit=clip_limit,
            tileGridSize=tile_grid
        )
        return clahe.apply(image)

    def _normalize_intensity(self, image: np.ndarray) -> np.ndarray:
        """Normalize image intensity to [0, 255]."""
        img_min, img_max = image.min(), image.max()
        if img_max - img_min > 0:
            normalized = (image - img_min) / (img_max - img_min) * 255
            return normalized.astype(np.uint8)
        return image

    def _compute_contrast_ratio(self, image: np.ndarray) -> float:
        """
        Compute Michelson contrast ratio.

        C = (I_max - I_min) / (I_max + I_min)
        Returns value in [0, 1]
        """
        i_max = float(image.max())
        i_min = float(image.min())
        if i_max + i_min > 0:
            return (i_max - i_min) / (i_max + i_min)
        return 0.0

    def _save_debug_images(
        self,
        original: np.ndarray,
        enhanced: np.ndarray,
        output_dir: Path
    ):
        """Save debug images for comparison."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save enhanced image
        enhanced_path = output_dir / "enhanced_input.png"
        if len(enhanced.shape) == 3:
            Image.fromarray(enhanced).save(enhanced_path)
        else:
            Image.fromarray(enhanced, mode='L').save(enhanced_path)

        # Save original for comparison
        original_path = output_dir / "original_input.png"
        if len(original.shape) == 3:
            Image.fromarray(original).save(original_path)
        else:
            Image.fromarray(original.astype(np.uint8), mode='L').save(original_path)

        if self.verbose:
            print(f"[PREPROCESS] Saved debug images to {output_dir}")


def enhance_for_localization(
    image: np.ndarray,
    enable_enhancement: bool = False,
    clahe_clip_limit: float = 2.0,
    clahe_tile_grid: Tuple[int, int] = (8, 8),
    median_kernel: int = 0,
    output_dir: Optional[Path] = None,
    verbose: bool = False
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Convenience function for preprocessing enhancement.

    Args:
        image: Input image
        enable_enhancement: Master switch (default: False)
        clahe_clip_limit: CLAHE clip limit
        clahe_tile_grid: CLAHE tile grid size
        median_kernel: Median filter kernel size (0 = disabled)
        output_dir: Optional output directory for debug images
        verbose: Print debug info

    Returns:
        Tuple of (enhanced_image, metadata_dict)
    """
    config = PreprocessingConfig(
        enable_enhancement=enable_enhancement,
        clahe_clip_limit=clahe_clip_limit,
        clahe_tile_grid=clahe_tile_grid,
        median_kernel=median_kernel
    )

    enhancer = PreprocessingEnhancer(config, verbose)
    result = enhancer.enhance(image, output_dir)

    return result.enhanced_image, result.to_dict()


if __name__ == "__main__":
    print("Preprocessing Enhancement Module - Self Test")
    print("=" * 50)

    # Create synthetic brain MRI-like image
    np.random.seed(42)

    # Base brain shape
    h, w = 224, 224
    y, x = np.ogrid[:h, :w]
    center = (h // 2, w // 2)

    # Brain ellipse
    brain_mask = ((x - center[1])**2 / 90**2 + (y - center[0])**2 / 70**2) < 1

    # Add noise and intensity variation
    image = np.zeros((h, w), dtype=np.float32)
    image[brain_mask] = 0.5 + 0.3 * np.random.randn(brain_mask.sum())

    # Add a "tumor" blob with different intensity
    tumor_center = (100, 120)
    tumor_mask = ((x - tumor_center[1])**2 + (y - tumor_center[0])**2) < 20**2
    image[tumor_mask] = 0.8 + 0.1 * np.random.randn(tumor_mask.sum())

    # Normalize to uint8
    image = np.clip(image, 0, 1)
    image = (image * 255).astype(np.uint8)

    print(f"\nInput image: shape={image.shape}, dtype={image.dtype}")
    print(f"Input range: [{image.min()}, {image.max()}]")

    # Test 1: Enhancement disabled (default)
    print("\nTest 1: Enhancement disabled")
    config_disabled = PreprocessingConfig(enable_enhancement=False)
    enhancer = PreprocessingEnhancer(config_disabled, verbose=True)
    result = enhancer.enhance(image)

    assert result.enhanced_image.shape == image.shape
    assert not result.enhancement_applied
    print("  PASS: Enhancement disabled correctly")

    # Test 2: CLAHE only
    print("\nTest 2: CLAHE only")
    config_clahe = PreprocessingConfig(
        enable_enhancement=True,
        clahe_clip_limit=2.0,
        clahe_tile_grid=(8, 8),
        median_kernel=0
    )
    enhancer = PreprocessingEnhancer(config_clahe, verbose=True)
    result = enhancer.enhance(image)

    assert result.enhanced_image.shape == image.shape
    assert result.enhancement_applied
    assert result.clahe_applied
    assert not result.median_applied
    print("  PASS: CLAHE applied correctly")

    # Test 3: CLAHE + Median
    print("\nTest 3: CLAHE + Median")
    config_full = PreprocessingConfig(
        enable_enhancement=True,
        clahe_clip_limit=3.0,
        clahe_tile_grid=(4, 4),
        median_kernel=3
    )
    enhancer = PreprocessingEnhancer(config_full, verbose=True)
    result = enhancer.enhance(image)

    assert result.enhanced_image.shape == image.shape
    assert result.enhancement_applied
    assert result.clahe_applied
    assert result.median_applied
    assert result.enhanced_image.dtype == np.uint8
    print("  PASS: Full enhancement applied correctly")

    # Test 4: RGB input
    print("\nTest 4: RGB input")
    rgb_image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    result = enhancer.enhance(rgb_image)

    assert result.enhanced_image.shape == rgb_image.shape
    assert len(result.enhanced_image.shape) == 3
    print("  PASS: RGB input handled correctly")

    # Test 5: Convenience function
    print("\nTest 5: Convenience function")
    enhanced, metadata = enhance_for_localization(
        image,
        enable_enhancement=True,
        clahe_clip_limit=2.0,
        verbose=True
    )

    assert enhanced.shape == image.shape
    assert metadata['enhancement_applied'] == True
    print("  PASS: Convenience function works correctly")

    print("\n" + "=" * 50)
    print("All self-tests passed!")
