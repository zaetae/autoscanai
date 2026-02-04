#!/usr/bin/env python3
"""
Fallback Segmentation Module

Provides fallback tumor localization when CAM-based methods fail:
1. Triggers when CAM mask is empty OR reliability < threshold
2. Uses lightweight clustering/thresholding methods
3. Returns mask + bbox + reliability score
4. Integrates with Stage-2 tumor ROI

All features are OFF by default and only triggered when needed.

Author: AutoScanAI Team
"""

import numpy as np
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, Tuple, Dict, Any, List, Literal
import cv2
from scipy import ndimage
from scipy.ndimage import binary_fill_holes, binary_opening, binary_closing
from skimage.filters import threshold_otsu
from skimage.measure import label, regionprops
from skimage.morphology import remove_small_objects, disk, erosion, dilation


@dataclass
class FallbackConfig:
    """
    Configuration for fallback segmentation.

    Controls when fallback triggers and what method to use.
    """
    # When to trigger fallback
    enable_fallback: bool = True  # Master switch
    min_reliability_threshold: float = 0.3  # Trigger if CAM reliability < this
    min_area_threshold: int = 50  # Trigger if CAM mask area < this pixels

    # Fallback method: 'intensity', 'fcm', 'otsu_morph'
    # - intensity: Simple intensity thresholding with morphology
    # - fcm: Fuzzy C-Means clustering (more sophisticated)
    # - otsu_morph: Otsu + morphological cleanup + connected components
    fallback_method: str = 'otsu_morph'

    # FCM parameters (if using fcm method)
    fcm_n_clusters: int = 3  # Number of clusters (background, brain, tumor)
    fcm_max_iter: int = 100
    fcm_error: float = 1e-5
    fcm_fuzziness: float = 2.0

    # Otsu-morph parameters
    otsu_percentile_adjustment: float = 1.1  # Multiply Otsu threshold by this
    morphology_kernel_size: int = 5

    # Post-processing
    min_blob_area: int = 100
    max_blob_area_ratio: float = 0.4  # Max tumor as fraction of image

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'FallbackConfig':
        """Create config from dictionary."""
        config = cls()
        for key, value in d.items():
            if hasattr(config, key):
                setattr(config, key, value)
        return config

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return {
            'enable_fallback': self.enable_fallback,
            'min_reliability_threshold': self.min_reliability_threshold,
            'min_area_threshold': self.min_area_threshold,
            'fallback_method': self.fallback_method,
            'fcm_n_clusters': self.fcm_n_clusters,
            'fcm_max_iter': self.fcm_max_iter,
            'fcm_error': self.fcm_error,
            'fcm_fuzziness': self.fcm_fuzziness,
            'otsu_percentile_adjustment': self.otsu_percentile_adjustment,
            'morphology_kernel_size': self.morphology_kernel_size,
            'min_blob_area': self.min_blob_area,
            'max_blob_area_ratio': self.max_blob_area_ratio
        }


@dataclass
class FallbackResult:
    """Container for fallback segmentation outputs."""

    # Did fallback trigger?
    fallback_used: bool

    # What triggered fallback
    trigger_reason: str  # 'empty_mask', 'low_reliability', 'none'

    # Method used
    fallback_method: Optional[str] = None

    # Segmentation outputs
    mask: np.ndarray = field(default_factory=lambda: np.array([]))
    bbox: Tuple[int, int, int, int] = (0, 0, 0, 0)  # x1, y1, x2, y2
    centroid: Tuple[float, float] = (0.0, 0.0)
    area_px: int = 0

    # Quality metrics
    reliability: float = 0.0
    n_components: int = 0

    # Original CAM reliability (for comparison)
    original_cam_reliability: Optional[float] = None
    original_cam_area: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to JSON-serializable dictionary."""
        return {
            'fallback_used': self.fallback_used,
            'trigger_reason': self.trigger_reason,
            'fallback_method': self.fallback_method,
            'bbox': list(self.bbox),
            'centroid': list(self.centroid),
            'area_px': int(self.area_px),
            'reliability': float(self.reliability),
            'n_components': int(self.n_components),
            'original_cam_reliability': float(self.original_cam_reliability) if self.original_cam_reliability is not None else None,
            'original_cam_area': int(self.original_cam_area) if self.original_cam_area is not None else None
        }


class FallbackSegmenter:
    """
    Fallback tumor segmentation when CAM-based localization fails.

    Uses lightweight methods (Otsu + morphology, or FCM clustering)
    to detect potential tumor regions based on intensity patterns.
    """

    def __init__(
        self,
        config: Optional[FallbackConfig] = None,
        verbose: bool = False
    ):
        """
        Initialize fallback segmenter.

        Args:
            config: Fallback configuration
            verbose: Print debug info
        """
        self.config = config or FallbackConfig()
        self.verbose = verbose

    def should_trigger(
        self,
        cam_mask: np.ndarray,
        cam_reliability: float
    ) -> Tuple[bool, str]:
        """
        Check if fallback segmentation should be triggered.

        Args:
            cam_mask: Binary mask from CAM localization
            cam_reliability: Reliability score from CAM (0-1)

        Returns:
            (should_trigger, reason)
        """
        if not self.config.enable_fallback:
            return False, 'disabled'

        cam_area = cam_mask.sum() if cam_mask is not None else 0

        # Check for empty mask
        if cam_area < self.config.min_area_threshold:
            if self.verbose:
                print(f"[FALLBACK] Triggered: empty/small mask ({cam_area} px < {self.config.min_area_threshold})")
            return True, 'empty_mask'

        # Check for low reliability
        if cam_reliability < self.config.min_reliability_threshold:
            if self.verbose:
                print(f"[FALLBACK] Triggered: low reliability ({cam_reliability:.3f} < {self.config.min_reliability_threshold})")
            return True, 'low_reliability'

        return False, 'none'

    def segment(
        self,
        image: np.ndarray,
        cam_mask: Optional[np.ndarray] = None,
        cam_reliability: Optional[float] = None,
        brain_mask: Optional[np.ndarray] = None
    ) -> FallbackResult:
        """
        Perform fallback segmentation.

        Args:
            image: Input image (H, W) grayscale or (H, W, 3) RGB
            cam_mask: Original CAM mask (for comparison)
            cam_reliability: Original CAM reliability
            brain_mask: Optional brain region mask to constrain search

        Returns:
            FallbackResult with segmentation outputs
        """
        # Check if we should trigger
        should_trigger, reason = self.should_trigger(
            cam_mask if cam_mask is not None else np.array([]),
            cam_reliability if cam_reliability is not None else 0.0
        )

        if not should_trigger:
            # Return empty result indicating no fallback was used
            h, w = image.shape[:2]
            return FallbackResult(
                fallback_used=False,
                trigger_reason=reason,
                mask=cam_mask if cam_mask is not None else np.zeros((h, w), dtype=bool),
                original_cam_reliability=cam_reliability,
                original_cam_area=cam_mask.sum() if cam_mask is not None else 0
            )

        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()

        # Ensure uint8
        if gray.dtype != np.uint8:
            if gray.max() <= 1.0:
                gray = (gray * 255).astype(np.uint8)
            else:
                gray = gray.astype(np.uint8)

        h, w = gray.shape

        # Apply brain mask if provided
        if brain_mask is not None:
            gray = gray * brain_mask.astype(np.uint8)

        # Select and run fallback method
        method = self.config.fallback_method

        if method == 'fcm':
            mask = self._fcm_segmentation(gray)
        elif method == 'intensity':
            mask = self._intensity_segmentation(gray)
        else:  # Default: otsu_morph
            mask = self._otsu_morph_segmentation(gray)

        # Post-process mask
        mask = self._postprocess_mask(mask)

        # Compute metrics
        if mask.sum() > 0:
            bbox, centroid, area_px, n_components = self._compute_metrics(mask)
            reliability = self._compute_fallback_reliability(mask, gray, n_components)
        else:
            bbox = (w // 4, h // 4, 3 * w // 4, 3 * h // 4)
            centroid = (w / 2.0, h / 2.0)
            area_px = 0
            n_components = 0
            reliability = 0.0

        if self.verbose:
            print(f"[FALLBACK] Method: {method}")
            print(f"[FALLBACK] Result: {area_px} px, reliability={reliability:.3f}")

        return FallbackResult(
            fallback_used=True,
            trigger_reason=reason,
            fallback_method=method,
            mask=mask,
            bbox=bbox,
            centroid=centroid,
            area_px=area_px,
            reliability=reliability,
            n_components=n_components,
            original_cam_reliability=cam_reliability,
            original_cam_area=cam_mask.sum() if cam_mask is not None else 0
        )

    def _otsu_morph_segmentation(self, gray: np.ndarray) -> np.ndarray:
        """
        Otsu thresholding + morphological cleanup + connected components.

        This is the default fallback method - fast and reliable.
        """
        h, w = gray.shape

        # Focus on non-zero region
        nonzero = gray[gray > 10]
        if len(nonzero) < 100:
            return np.zeros((h, w), dtype=bool)

        try:
            # Compute Otsu threshold
            threshold = threshold_otsu(nonzero)

            # Adjust threshold (slightly higher to catch bright tumors)
            threshold = threshold * self.config.otsu_percentile_adjustment

            # Create initial mask (bright regions)
            mask = gray > threshold

            # Morphological cleanup
            kernel_size = self.config.morphology_kernel_size
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
            )

            # Opening to remove noise
            mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, kernel)

            # Closing to fill small holes
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

            # Fill holes
            mask = binary_fill_holes(mask)

            return mask.astype(bool)

        except Exception as e:
            if self.verbose:
                print(f"[FALLBACK] Otsu-morph failed: {e}")
            return np.zeros((h, w), dtype=bool)

    def _intensity_segmentation(self, gray: np.ndarray) -> np.ndarray:
        """
        Simple percentile-based intensity segmentation.

        Finds bright regions using adaptive percentile threshold.
        """
        h, w = gray.shape

        nonzero = gray[gray > 10]
        if len(nonzero) < 100:
            return np.zeros((h, w), dtype=bool)

        # Use high percentile to find bright regions (potential tumors)
        for percentile in [90, 85, 80, 75]:
            threshold = np.percentile(nonzero, percentile)
            mask = gray > threshold

            area_ratio = mask.sum() / (h * w)
            if 0.001 < area_ratio < self.config.max_blob_area_ratio:
                # Apply light morphology
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
                mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
                return mask.astype(bool)

        return np.zeros((h, w), dtype=bool)

    def _fcm_segmentation(self, gray: np.ndarray) -> np.ndarray:
        """
        Fuzzy C-Means clustering for tumor segmentation.

        Clusters image into background, brain tissue, and tumor.
        Returns the brightest cluster as potential tumor.
        """
        h, w = gray.shape

        # Flatten image for clustering
        pixels = gray.flatten().astype(np.float64)

        # Filter out zero/near-zero pixels
        valid_mask = pixels > 10
        if valid_mask.sum() < 100:
            return np.zeros((h, w), dtype=bool)

        valid_pixels = pixels[valid_mask]
        n_samples = len(valid_pixels)

        # FCM parameters
        n_clusters = self.config.fcm_n_clusters
        m = self.config.fcm_fuzziness  # Fuzziness parameter
        max_iter = self.config.fcm_max_iter
        error = self.config.fcm_error

        # Initialize membership matrix randomly
        np.random.seed(42)  # For reproducibility
        U = np.random.rand(n_clusters, n_samples)
        U = U / U.sum(axis=0, keepdims=True)  # Normalize

        # FCM iteration
        for iteration in range(max_iter):
            # Compute cluster centers
            Um = U ** m
            centers = (Um @ valid_pixels) / Um.sum(axis=1)

            # Compute distances
            distances = np.zeros((n_clusters, n_samples))
            for c in range(n_clusters):
                distances[c] = np.abs(valid_pixels - centers[c])

            # Update membership
            distances = np.maximum(distances, 1e-10)  # Avoid division by zero
            U_new = np.zeros_like(U)
            for c in range(n_clusters):
                denominator = np.sum(
                    (distances[c:c+1] / distances) ** (2 / (m - 1)),
                    axis=0
                )
                U_new[c] = 1.0 / denominator

            # Check convergence
            if np.max(np.abs(U_new - U)) < error:
                break
            U = U_new

        # Assign each pixel to cluster with highest membership
        labels_valid = np.argmax(U, axis=0)

        # Reconstruct full label image
        labels_full = np.zeros(pixels.shape, dtype=int)
        labels_full[valid_mask] = labels_valid

        # Find the brightest cluster (highest center value)
        brightest_cluster = np.argmax(centers)

        # Create mask for brightest cluster
        mask = (labels_full == brightest_cluster).reshape(h, w)

        # Apply morphological cleanup
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        return mask.astype(bool)

    def _postprocess_mask(self, mask: np.ndarray) -> np.ndarray:
        """Post-process mask: remove small blobs, select largest component."""
        if mask.sum() == 0:
            return mask

        h, w = mask.shape
        total_area = h * w

        # Remove small objects
        try:
            # Use area threshold instead of deprecated min_size
            labeled = label(mask)
            regions = regionprops(labeled)

            if not regions:
                return mask

            # Filter by size
            valid_labels = []
            for region in regions:
                if region.area >= self.config.min_blob_area:
                    area_ratio = region.area / total_area
                    if area_ratio <= self.config.max_blob_area_ratio:
                        valid_labels.append(region.label)

            if not valid_labels:
                return np.zeros_like(mask)

            # Select largest valid component
            max_area = 0
            largest_label = None
            for region in regions:
                if region.label in valid_labels and region.area > max_area:
                    max_area = region.area
                    largest_label = region.label

            if largest_label is not None:
                mask = (labeled == largest_label)

            return mask.astype(bool)

        except Exception as e:
            if self.verbose:
                print(f"[FALLBACK] Post-processing failed: {e}")
            return mask

    def _compute_metrics(
        self,
        mask: np.ndarray
    ) -> Tuple[Tuple[int, int, int, int], Tuple[float, float], int, int]:
        """Compute bbox, centroid, area, and component count from mask."""
        labeled = label(mask)
        regions = regionprops(labeled)

        if not regions:
            h, w = mask.shape
            return (w//4, h//4, 3*w//4, 3*h//4), (w/2, h/2), 0, 0

        # Find largest region
        largest = max(regions, key=lambda r: r.area)

        # BBox (min_row, min_col, max_row, max_col) -> (x1, y1, x2, y2)
        min_row, min_col, max_row, max_col = largest.bbox
        bbox = (min_col, min_row, max_col, max_row)

        # Centroid (row, col) -> (x, y)
        centroid = (largest.centroid[1], largest.centroid[0])

        area_px = int(mask.sum())
        n_components = len(regions)

        return bbox, centroid, area_px, n_components

    def _compute_fallback_reliability(
        self,
        mask: np.ndarray,
        gray: np.ndarray,
        n_components: int
    ) -> float:
        """
        Compute reliability score for fallback segmentation.

        Considers:
        - Contrast between tumor and surrounding tissue
        - Compactness of the mask
        - Number of components
        """
        if mask.sum() == 0:
            return 0.0

        h, w = mask.shape
        area_ratio = mask.sum() / (h * w)

        # Factor 1: Intensity contrast (tumor vs. non-tumor)
        tumor_mean = gray[mask].mean() if mask.sum() > 0 else 0
        nontumor_mean = gray[~mask & (gray > 10)].mean() if (~mask & (gray > 10)).sum() > 0 else 0

        if tumor_mean + nontumor_mean > 0:
            contrast = (tumor_mean - nontumor_mean) / (tumor_mean + nontumor_mean)
            contrast_score = min(max(contrast, 0), 1)
        else:
            contrast_score = 0.0

        # Factor 2: Area ratio penalty (too large or too small is suspicious)
        if 0.01 < area_ratio < 0.2:
            area_score = 1.0
        elif 0.005 < area_ratio < 0.3:
            area_score = 0.7
        else:
            area_score = 0.3

        # Factor 3: Component count penalty
        if n_components == 1:
            component_score = 1.0
        elif n_components <= 3:
            component_score = 0.7
        else:
            component_score = 0.3

        # Combined reliability
        reliability = (contrast_score * 0.4 + area_score * 0.3 + component_score * 0.3)

        # Cap at 0.7 since fallback is inherently less reliable than CAM
        return min(reliability, 0.7)


def try_fallback_segmentation(
    image: np.ndarray,
    cam_mask: Optional[np.ndarray] = None,
    cam_reliability: Optional[float] = None,
    enable_fallback: bool = True,
    min_reliability_threshold: float = 0.3,
    fallback_method: str = 'otsu_morph',
    verbose: bool = False
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Convenience function for fallback segmentation.

    Args:
        image: Input image
        cam_mask: Original CAM mask
        cam_reliability: Original CAM reliability
        enable_fallback: Master switch
        min_reliability_threshold: Threshold to trigger fallback
        fallback_method: 'otsu_morph', 'intensity', or 'fcm'
        verbose: Print debug info

    Returns:
        Tuple of (mask, metadata_dict)
    """
    config = FallbackConfig(
        enable_fallback=enable_fallback,
        min_reliability_threshold=min_reliability_threshold,
        fallback_method=fallback_method
    )

    segmenter = FallbackSegmenter(config, verbose)
    result = segmenter.segment(image, cam_mask, cam_reliability)

    # Return the appropriate mask
    if result.fallback_used:
        return result.mask, result.to_dict()
    else:
        return cam_mask if cam_mask is not None else result.mask, result.to_dict()


if __name__ == "__main__":
    print("Fallback Segmentation Module - Self Test")
    print("=" * 50)

    # Create synthetic brain MRI-like image with tumor
    np.random.seed(42)

    h, w = 224, 224
    y, x = np.ogrid[:h, :w]
    center = (h // 2, w // 2)

    # Brain ellipse (dark background, brighter brain)
    brain_mask = ((x - center[1])**2 / 90**2 + (y - center[0])**2 / 70**2) < 1

    # Create image
    image = np.zeros((h, w), dtype=np.float32)
    image[brain_mask] = 0.4 + 0.1 * np.random.randn(brain_mask.sum())

    # Add bright "tumor" blob
    tumor_center = (100, 120)
    tumor_mask_true = ((x - tumor_center[1])**2 + (y - tumor_center[0])**2) < 25**2
    image[tumor_mask_true] = 0.85 + 0.05 * np.random.randn(tumor_mask_true.sum())

    # Normalize to uint8
    image = np.clip(image, 0, 1)
    image = (image * 255).astype(np.uint8)

    print(f"\nInput image: shape={image.shape}, dtype={image.dtype}")
    print(f"True tumor area: {tumor_mask_true.sum()} pixels")

    # Test 1: Fallback should NOT trigger if CAM is good
    print("\nTest 1: Good CAM - no fallback")
    config = FallbackConfig(enable_fallback=True, min_reliability_threshold=0.3)
    segmenter = FallbackSegmenter(config, verbose=True)

    good_cam_mask = tumor_mask_true.copy()
    result = segmenter.segment(image, cam_mask=good_cam_mask, cam_reliability=0.8)

    assert not result.fallback_used
    assert result.trigger_reason == 'none'
    print("  PASS: Fallback not triggered for good CAM")

    # Test 2: Fallback should trigger for empty CAM
    print("\nTest 2: Empty CAM - fallback should trigger")
    empty_cam_mask = np.zeros((h, w), dtype=bool)
    result = segmenter.segment(image, cam_mask=empty_cam_mask, cam_reliability=0.5)

    assert result.fallback_used
    assert result.trigger_reason == 'empty_mask'
    assert result.area_px > 0
    print(f"  Fallback area: {result.area_px} pixels")
    print("  PASS: Fallback triggered for empty CAM")

    # Test 3: Fallback should trigger for low reliability
    print("\nTest 3: Low reliability - fallback should trigger")
    result = segmenter.segment(image, cam_mask=good_cam_mask, cam_reliability=0.1)

    assert result.fallback_used
    assert result.trigger_reason == 'low_reliability'
    print("  PASS: Fallback triggered for low reliability")

    # Test 4: Otsu-morph method produces non-empty mask
    print("\nTest 4: Otsu-morph on bright tumor blob")
    config_otsu = FallbackConfig(enable_fallback=True, fallback_method='otsu_morph')
    segmenter = FallbackSegmenter(config_otsu, verbose=True)

    result = segmenter.segment(image, cam_mask=empty_cam_mask, cam_reliability=0.0)

    assert result.fallback_used
    assert result.area_px > 0
    print(f"  Otsu-morph area: {result.area_px} pixels")
    print(f"  Reliability: {result.reliability:.3f}")

    # Check overlap with true tumor
    overlap = (result.mask & tumor_mask_true).sum()
    overlap_ratio = overlap / tumor_mask_true.sum()
    print(f"  Overlap with true tumor: {overlap_ratio*100:.1f}%")
    assert overlap_ratio > 0.3, "Fallback should overlap with true tumor"
    print("  PASS: Otsu-morph found tumor region")

    # Test 5: FCM method
    print("\nTest 5: FCM clustering method")
    config_fcm = FallbackConfig(enable_fallback=True, fallback_method='fcm')
    segmenter = FallbackSegmenter(config_fcm, verbose=True)

    result = segmenter.segment(image, cam_mask=empty_cam_mask, cam_reliability=0.0)

    assert result.fallback_used
    print(f"  FCM area: {result.area_px} pixels")
    print(f"  Reliability: {result.reliability:.3f}")
    print("  PASS: FCM segmentation completed")

    # Test 6: Convenience function
    print("\nTest 6: Convenience function")
    mask, metadata = try_fallback_segmentation(
        image,
        cam_mask=empty_cam_mask,
        cam_reliability=0.1,
        enable_fallback=True,
        verbose=True
    )

    assert metadata['fallback_used']
    assert mask.sum() > 0
    print("  PASS: Convenience function works correctly")

    print("\n" + "=" * 50)
    print("All self-tests passed!")
