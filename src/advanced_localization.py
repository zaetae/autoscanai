#!/usr/bin/env python3
"""
Advanced Tumor Localization Module

Provides enhanced localization beyond basic GradCAM:
1. GradCAM++ (improved gradient weighting)
2. Deterministic CAM → Mask → BBox pipeline
3. Reliability scoring
4. Visualization overlays

Author: AutoScanAI Team
"""

import sys
from pathlib import Path
from dataclasses import dataclass, field
from typing import Tuple, Optional, Dict, Any, List, Literal
import json
import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import cv2

# Morphology and image processing
from scipy import ndimage
from scipy.ndimage import binary_fill_holes, binary_opening, binary_closing
from skimage.measure import label, regionprops
from skimage.morphology import remove_small_objects, disk
from skimage.filters import threshold_otsu
from skimage.transform import resize


@dataclass
class LocalizationResult:
    """Container for localization outputs."""

    # Method info
    method: str  # 'gradcam', 'gradcam++', 'scorecam'
    threshold_method: str  # 'otsu', 'percentile', 'adaptive'
    threshold_value: float

    # Bounding box (x1, y1, x2, y2)
    bbox: Tuple[int, int, int, int]

    # Centroid (x, y)
    centroid: Tuple[float, float]

    # Area metrics
    area_px: int
    area_ratio: float  # area / total image area

    # Quality metrics
    reliability: float  # 0.0 - 1.0
    peak_activation: float
    mean_activation: float

    # Raw outputs
    heatmap: np.ndarray = field(repr=False)
    mask: np.ndarray = field(repr=False)

    # Optional metadata
    predicted_class: Optional[str] = None
    confidence: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to JSON-serializable dictionary."""
        return {
            'method': self.method,
            'threshold_method': self.threshold_method,
            'threshold_value': float(self.threshold_value),
            'bbox': list(self.bbox),
            'centroid': list(self.centroid),
            'area_px': int(self.area_px),
            'area_ratio': float(self.area_ratio),
            'reliability': float(self.reliability),
            'peak_activation': float(self.peak_activation),
            'mean_activation': float(self.mean_activation),
            'predicted_class': self.predicted_class,
            'confidence': float(self.confidence) if self.confidence else None,
        }

    def save_json(self, path: Path):
        """Save localization results to JSON."""
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)


class AdvancedCAM:
    """
    Advanced Class Activation Mapping with multiple methods.

    Supports:
    - GradCAM (original)
    - GradCAM++ (improved gradient weighting)
    - ScoreCAM (gradient-free, slower but more accurate)
    """

    def __init__(
        self,
        model: nn.Module,
        target_layer: Optional[nn.Module] = None,
        device: str = 'cpu'
    ):
        """
        Initialize CAM generator.

        Args:
            model: PyTorch model (should be ResNet-like)
            target_layer: Layer to extract activations from (default: layer4[-1])
            device: 'cpu' or 'cuda'
        """
        self.model = model
        self.device = device
        self.model.eval()

        # Auto-detect target layer for ResNet
        if target_layer is None:
            if hasattr(model, 'layer4'):
                self.target_layer = model.layer4[-1]
            else:
                raise ValueError("Could not auto-detect target layer. Please specify target_layer.")
        else:
            self.target_layer = target_layer

        # Storage for hooks
        self.activations = None
        self.gradients = None

        # Register hooks
        self._register_hooks()

    def _register_hooks(self):
        """Register forward and backward hooks."""
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
        method: Literal['gradcam', 'gradcam++', 'scorecam'] = 'gradcam++'
    ) -> Tuple[np.ndarray, int, float]:
        """
        Generate CAM heatmap.

        Args:
            input_tensor: (1, C, H, W) input image tensor
            target_class: Class index to generate CAM for (default: predicted class)
            method: CAM method to use

        Returns:
            heatmap: (H, W) normalized heatmap [0, 1]
            predicted_class: Index of predicted class
            confidence: Prediction confidence
        """
        input_tensor = input_tensor.to(self.device)

        # Forward pass
        output = self.model(input_tensor)

        # Get prediction
        probs = F.softmax(output, dim=1)
        if target_class is None:
            target_class = output.argmax(dim=1).item()
        confidence = probs[0, target_class].item()

        if method == 'gradcam':
            heatmap = self._gradcam(input_tensor, output, target_class)
        elif method == 'gradcam++':
            heatmap = self._gradcam_pp(input_tensor, output, target_class)
        elif method == 'scorecam':
            heatmap = self._scorecam(input_tensor, target_class)
        else:
            raise ValueError(f"Unknown method: {method}")

        return heatmap, target_class, confidence

    def _gradcam(
        self,
        input_tensor: torch.Tensor,
        output: torch.Tensor,
        target_class: int
    ) -> np.ndarray:
        """Standard GradCAM."""
        # Backward pass
        self.model.zero_grad()
        target = output[0, target_class]
        target.backward(retain_graph=True)

        # Get activations and gradients
        activations = self.activations[0]  # (C, H', W')
        gradients = self.gradients[0]  # (C, H', W')

        # Global average pool gradients
        weights = gradients.mean(dim=(1, 2))  # (C,)

        # Weighted sum
        cam = torch.zeros(activations.shape[1:], device=self.device)
        for i, w in enumerate(weights):
            cam += w * activations[i]

        # ReLU and normalize
        cam = F.relu(cam)
        cam = cam.cpu().numpy()

        # Resize to input size
        input_h, input_w = input_tensor.shape[2:]
        cam = resize(cam, (input_h, input_w), preserve_range=True)

        # Normalize to [0, 1]
        if cam.max() > 0:
            cam = cam / cam.max()

        return cam.astype(np.float32)

    def _gradcam_pp(
        self,
        input_tensor: torch.Tensor,
        output: torch.Tensor,
        target_class: int
    ) -> np.ndarray:
        """
        GradCAM++ with improved gradient weighting.

        GradCAM++ uses second and third order gradients to better weight
        the contribution of each activation, leading to more accurate
        localization especially for multiple instances.
        """
        # Backward pass
        self.model.zero_grad()
        target = output[0, target_class]
        target.backward(retain_graph=True)

        # Get activations and gradients
        activations = self.activations[0]  # (C, H', W')
        gradients = self.gradients[0]  # (C, H', W')

        # Compute alpha (GradCAM++ weighting)
        # alpha^c_k = (grad^2) / (2*grad^2 + sum(A*grad^3) + eps)
        grad_2 = gradients.pow(2)
        grad_3 = gradients.pow(3)

        # Sum over spatial dimensions
        sum_activations = activations.sum(dim=(1, 2), keepdim=True)

        # Compute alpha numerator and denominator
        alpha_num = grad_2
        alpha_denom = 2 * grad_2 + sum_activations * grad_3 + 1e-8

        alpha = alpha_num / alpha_denom

        # Apply ReLU to gradients (only positive influence)
        weights = (alpha * F.relu(gradients)).sum(dim=(1, 2))  # (C,)

        # Weighted sum of activations
        cam = torch.zeros(activations.shape[1:], device=self.device)
        for i, w in enumerate(weights):
            cam += w * activations[i]

        # ReLU and normalize
        cam = F.relu(cam)
        cam = cam.cpu().numpy()

        # Resize to input size
        input_h, input_w = input_tensor.shape[2:]
        cam = resize(cam, (input_h, input_w), preserve_range=True)

        # Normalize to [0, 1]
        if cam.max() > 0:
            cam = cam / cam.max()

        return cam.astype(np.float32)

    def _scorecam(
        self,
        input_tensor: torch.Tensor,
        target_class: int,
        batch_size: int = 16
    ) -> np.ndarray:
        """
        ScoreCAM (gradient-free).

        Uses activation map importance via score-based weighting.
        Slower but doesn't rely on potentially noisy gradients.
        """
        # Get activations
        with torch.no_grad():
            _ = self.model(input_tensor)

        activations = self.activations[0]  # (C, H', W')
        n_channels = activations.shape[0]
        input_h, input_w = input_tensor.shape[2:]

        # Upsample activations to input size
        upsampled = F.interpolate(
            activations.unsqueeze(0),
            size=(input_h, input_w),
            mode='bilinear',
            align_corners=False
        )[0]  # (C, H, W)

        # Normalize each channel to [0, 1]
        upsampled_norm = torch.zeros_like(upsampled)
        for c in range(n_channels):
            channel = upsampled[c]
            c_min, c_max = channel.min(), channel.max()
            if c_max - c_min > 0:
                upsampled_norm[c] = (channel - c_min) / (c_max - c_min)

        # Compute scores for each channel mask
        scores = torch.zeros(n_channels, device=self.device)

        for batch_start in range(0, n_channels, batch_size):
            batch_end = min(batch_start + batch_size, n_channels)
            batch_masks = upsampled_norm[batch_start:batch_end]  # (B, H, W)

            # Apply each mask to input
            masked_inputs = input_tensor * batch_masks.unsqueeze(1)  # (B, C, H, W)

            with torch.no_grad():
                outputs = self.model(masked_inputs)
                batch_scores = F.softmax(outputs, dim=1)[:, target_class]

            scores[batch_start:batch_end] = batch_scores

        # Weighted combination
        weights = F.relu(scores)
        weights = weights / (weights.sum() + 1e-8)

        cam = torch.zeros(input_h, input_w, device=self.device)
        for c in range(n_channels):
            cam += weights[c] * upsampled_norm[c]

        cam = cam.cpu().numpy()

        # Normalize
        if cam.max() > 0:
            cam = cam / cam.max()

        return cam.astype(np.float32)


class CAMToMaskPipeline:
    """
    Deterministic CAM → Mask → BBox pipeline.

    Features:
    - Multi-stage thresholding (Otsu → percentile fallback)
    - Morphological cleanup
    - Connected component analysis
    - Reliability scoring
    """

    def __init__(
        self,
        min_area_px: int = 100,
        max_area_ratio: float = 0.5,
        percentile_fallback: float = 90.0,
        morphology_kernel_size: int = 5,
        verbose: bool = False
    ):
        """
        Initialize pipeline.

        Args:
            min_area_px: Minimum blob area in pixels
            max_area_ratio: Maximum allowed area ratio (to reject full-image masks)
            percentile_fallback: Percentile threshold if Otsu fails
            morphology_kernel_size: Kernel size for morphological operations
            verbose: Print debug info
        """
        self.min_area_px = min_area_px
        self.max_area_ratio = max_area_ratio
        self.percentile_fallback = percentile_fallback
        self.morphology_kernel_size = morphology_kernel_size
        self.verbose = verbose

    def process(
        self,
        heatmap: np.ndarray,
        method_name: str = 'gradcam++',
        predicted_class: Optional[str] = None,
        confidence: Optional[float] = None
    ) -> LocalizationResult:
        """
        Convert CAM heatmap to mask and extract localization info.

        Args:
            heatmap: (H, W) CAM heatmap, values in [0, 1]
            method_name: Name of CAM method used
            predicted_class: Optional predicted class name
            confidence: Optional prediction confidence

        Returns:
            LocalizationResult with all localization info
        """
        h, w = heatmap.shape
        total_area = h * w

        # Step 1: Normalize heatmap
        heatmap = self._normalize(heatmap)

        # Step 2: Threshold
        mask, threshold_method, threshold_value = self._threshold(heatmap)

        # Step 3: Morphological cleanup
        mask = self._morphological_cleanup(mask)

        # Step 4: Connected components - select largest
        mask, n_components = self._select_largest_component(mask)

        # Step 5: Compute metrics
        if mask.sum() > 0:
            bbox, centroid, area_px = self._compute_metrics(mask)
        else:
            # Empty mask fallback
            bbox = (w // 4, h // 4, 3 * w // 4, 3 * h // 4)  # Center region
            centroid = (w / 2, h / 2)
            area_px = 0

        area_ratio = area_px / total_area

        # Step 6: Compute reliability score
        reliability = self._compute_reliability(
            heatmap, mask, area_ratio, n_components, confidence
        )

        # Compute activation statistics
        peak_activation = float(heatmap.max())
        mean_activation = float(heatmap[mask].mean()) if mask.sum() > 0 else 0.0

        return LocalizationResult(
            method=method_name,
            threshold_method=threshold_method,
            threshold_value=threshold_value,
            bbox=bbox,
            centroid=centroid,
            area_px=area_px,
            area_ratio=area_ratio,
            reliability=reliability,
            peak_activation=peak_activation,
            mean_activation=mean_activation,
            heatmap=heatmap,
            mask=mask,
            predicted_class=predicted_class,
            confidence=confidence
        )

    def _normalize(self, heatmap: np.ndarray) -> np.ndarray:
        """Normalize heatmap to [0, 1]."""
        h_min, h_max = heatmap.min(), heatmap.max()
        if h_max - h_min > 0:
            return (heatmap - h_min) / (h_max - h_min)
        return np.zeros_like(heatmap)

    def _threshold(
        self,
        heatmap: np.ndarray
    ) -> Tuple[np.ndarray, str, float]:
        """
        Apply thresholding with Otsu + percentile fallback.

        Returns:
            mask: Binary mask
            method: 'otsu' or 'percentile'
            threshold: Threshold value used
        """
        # Try Otsu first
        try:
            nonzero = heatmap[heatmap > 0.01]  # Ignore near-zero values
            if len(nonzero) > 100:
                threshold = threshold_otsu(nonzero)
                mask = heatmap > threshold

                # Check if Otsu produced reasonable result
                area_ratio = mask.sum() / mask.size
                if 0.001 < area_ratio < self.max_area_ratio:
                    if self.verbose:
                        print(f"[THRESHOLD] Otsu: {threshold:.4f}, area_ratio: {area_ratio:.4f}")
                    return mask, 'otsu', float(threshold)
        except Exception as e:
            if self.verbose:
                print(f"[THRESHOLD] Otsu failed: {e}")

        # Fallback to percentile
        threshold = np.percentile(heatmap, self.percentile_fallback)
        mask = heatmap > threshold

        # If still empty, try lower percentile
        if mask.sum() == 0:
            for pct in [85, 80, 75, 70]:
                threshold = np.percentile(heatmap, pct)
                mask = heatmap > threshold
                if mask.sum() > 0:
                    break

        if self.verbose:
            print(f"[THRESHOLD] Percentile: {threshold:.4f}, area_ratio: {mask.sum() / mask.size:.4f}")

        return mask, 'percentile', float(threshold)

    def _morphological_cleanup(self, mask: np.ndarray) -> np.ndarray:
        """Apply morphological operations to clean up mask."""
        if mask.sum() == 0:
            return mask

        mask = mask.astype(np.uint8)
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (self.morphology_kernel_size, self.morphology_kernel_size)
        )

        # Opening (remove small bright spots)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        # Closing (fill small holes)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        # Fill holes
        mask = binary_fill_holes(mask).astype(np.uint8)

        return mask.astype(bool)

    def _select_largest_component(
        self,
        mask: np.ndarray
    ) -> Tuple[np.ndarray, int]:
        """Select largest connected component."""
        if mask.sum() == 0:
            return mask, 0

        # Label connected components
        labeled, n_components = label(mask, return_num=True)

        if n_components == 0:
            return mask, 0

        # Find largest component
        regions = regionprops(labeled)
        if not regions:
            return mask, 0

        largest = max(regions, key=lambda r: r.area)

        # Create mask with only largest component
        mask_largest = (labeled == largest.label)

        # Remove small objects (additional cleanup)
        if mask_largest.sum() >= self.min_area_px:
            mask_largest = remove_small_objects(mask_largest, min_size=self.min_area_px)

        return mask_largest, n_components

    def _compute_metrics(
        self,
        mask: np.ndarray
    ) -> Tuple[Tuple[int, int, int, int], Tuple[float, float], int]:
        """Compute bbox, centroid, and area."""
        # Find contours
        mask_uint8 = mask.astype(np.uint8) * 255
        contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            # Fallback to regionprops
            labeled = label(mask)
            regions = regionprops(labeled)
            if regions:
                r = regions[0]
                y1, x1, y2, x2 = r.bbox
                centroid = (r.centroid[1], r.centroid[0])  # (x, y)
                area = r.area
                return (x1, y1, x2, y2), centroid, area
            return (0, 0, 1, 1), (0.5, 0.5), 0

        # Get bounding box
        all_points = np.vstack(contours)
        x, y, w, h = cv2.boundingRect(all_points)
        bbox = (x, y, x + w, y + h)

        # Get centroid via moments
        M = cv2.moments(mask_uint8)
        if M['m00'] > 0:
            cx = M['m10'] / M['m00']
            cy = M['m01'] / M['m00']
        else:
            cx, cy = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2

        centroid = (float(cx), float(cy))
        area = int(mask.sum())

        return bbox, centroid, area

    def _compute_reliability(
        self,
        heatmap: np.ndarray,
        mask: np.ndarray,
        area_ratio: float,
        n_components: int,
        confidence: Optional[float]
    ) -> float:
        """
        Compute reliability score based on multiple factors.

        Factors:
        - Peak activation (higher is better)
        - Area ratio (not too small, not too large)
        - Number of components (fewer is better)
        - Model confidence (if available)
        """
        scores = []

        # Factor 1: Peak activation (0-1)
        peak = heatmap.max()
        scores.append(min(peak, 1.0))

        # Factor 2: Area ratio penalty
        # Optimal range: 0.01 - 0.15
        if 0.01 <= area_ratio <= 0.15:
            area_score = 1.0
        elif area_ratio < 0.01:
            area_score = area_ratio / 0.01  # Linear penalty for too small
        else:
            area_score = max(0, 1 - (area_ratio - 0.15) / 0.35)  # Penalty for too large
        scores.append(area_score)

        # Factor 3: Component count penalty
        if n_components == 1:
            component_score = 1.0
        elif n_components <= 3:
            component_score = 0.8
        else:
            component_score = max(0.3, 1 - n_components * 0.1)
        scores.append(component_score)

        # Factor 4: Model confidence (if available)
        if confidence is not None:
            scores.append(confidence)

        # Weighted average
        reliability = np.mean(scores)

        return float(np.clip(reliability, 0.0, 1.0))


class LocalizationVisualizer:
    """Generate visualization overlays for localization results."""

    @staticmethod
    def create_bbox_overlay(
        image: np.ndarray,
        result: LocalizationResult,
        color: Tuple[int, int, int] = (0, 255, 0),
        thickness: int = 2
    ) -> np.ndarray:
        """Create image with bbox overlay."""
        # Convert to RGB if grayscale
        if len(image.shape) == 2:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        else:
            image_rgb = image.copy()

        # Ensure uint8
        if image_rgb.dtype != np.uint8:
            image_rgb = (image_rgb * 255).astype(np.uint8)

        # Draw bbox
        x1, y1, x2, y2 = result.bbox
        cv2.rectangle(image_rgb, (x1, y1), (x2, y2), color, thickness)

        # Draw centroid
        cx, cy = int(result.centroid[0]), int(result.centroid[1])
        cv2.circle(image_rgb, (cx, cy), 5, (255, 0, 0), -1)

        # Add text
        text = f"{result.method} | R:{result.reliability:.2f}"
        cv2.putText(image_rgb, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        return image_rgb

    @staticmethod
    def create_contour_overlay(
        image: np.ndarray,
        result: LocalizationResult,
        color: Tuple[int, int, int] = (0, 255, 0),
        thickness: int = 2
    ) -> np.ndarray:
        """Create image with mask contour overlay."""
        # Convert to RGB if grayscale
        if len(image.shape) == 2:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        else:
            image_rgb = image.copy()

        # Ensure uint8
        if image_rgb.dtype != np.uint8:
            image_rgb = (image_rgb * 255).astype(np.uint8)

        # Find and draw contours
        mask_uint8 = result.mask.astype(np.uint8) * 255
        contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(image_rgb, contours, -1, color, thickness)

        return image_rgb

    @staticmethod
    def create_side_by_side(
        image: np.ndarray,
        result: LocalizationResult,
        cmap: str = 'jet'
    ) -> np.ndarray:
        """Create side-by-side comparison: original | heatmap | mask."""
        import matplotlib.pyplot as plt
        import matplotlib
        matplotlib.use('Agg')

        fig, axes = plt.subplots(1, 4, figsize=(16, 4))

        # Original
        axes[0].imshow(image, cmap='gray')
        axes[0].set_title('Original')
        axes[0].axis('off')

        # Heatmap
        axes[1].imshow(image, cmap='gray')
        axes[1].imshow(result.heatmap, cmap=cmap, alpha=0.6)
        axes[1].set_title(f'CAM ({result.method})')
        axes[1].axis('off')

        # Mask
        axes[2].imshow(image, cmap='gray')
        axes[2].imshow(result.mask, cmap='Reds', alpha=0.5)
        axes[2].set_title(f'Mask (thresh={result.threshold_value:.2f})')
        axes[2].axis('off')

        # Overlay with bbox
        if len(image.shape) == 2:
            img_rgb = cv2.cvtColor(
                (image * 255).astype(np.uint8) if image.max() <= 1 else image.astype(np.uint8),
                cv2.COLOR_GRAY2RGB
            )
        else:
            img_rgb = image.copy()

        x1, y1, x2, y2 = result.bbox
        cv2.rectangle(img_rgb, (x1, y1), (x2, y2), (0, 255, 0), 2)

        axes[3].imshow(img_rgb)
        axes[3].set_title(f'BBox | R={result.reliability:.2f}')
        axes[3].axis('off')

        plt.suptitle(
            f"Class: {result.predicted_class or 'N/A'} | "
            f"Conf: {(result.confidence if result.confidence else 0):.2f} | "
            f"Area: {result.area_ratio*100:.1f}%"
        )
        plt.tight_layout()

        # Convert to array (use buffer_rgba for matplotlib >= 3.8 compatibility)
        fig.canvas.draw()
        img_array = np.asarray(fig.canvas.buffer_rgba())
        img_array = img_array[..., :3]  # RGBA to RGB
        plt.close(fig)

        return img_array

    @staticmethod
    def save_all_overlays(
        image: np.ndarray,
        result: LocalizationResult,
        output_dir: Path
    ):
        """Save all visualization overlays."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # BBox overlay
        bbox_img = LocalizationVisualizer.create_bbox_overlay(image, result)
        cv2.imwrite(str(output_dir / "overlay_bbox.png"), cv2.cvtColor(bbox_img, cv2.COLOR_RGB2BGR))

        # Contour overlay
        contour_img = LocalizationVisualizer.create_contour_overlay(image, result)
        cv2.imwrite(str(output_dir / "overlay_contours.png"), cv2.cvtColor(contour_img, cv2.COLOR_RGB2BGR))

        # Side by side
        side_by_side = LocalizationVisualizer.create_side_by_side(image, result)
        cv2.imwrite(str(output_dir / "side_by_side_gradcam_vs_mask.png"), cv2.cvtColor(side_by_side, cv2.COLOR_RGB2BGR))

        # Save JSON
        result.save_json(output_dir / "localization.json")


class TumorLocalizer:
    """
    High-level tumor localization interface.

    Combines CAM generation with mask extraction pipeline.
    """

    def __init__(
        self,
        model: nn.Module,
        class_names: List[str],
        device: str = 'cpu',
        target_layer: Optional[nn.Module] = None,
        verbose: bool = False
    ):
        """
        Initialize localizer.

        Args:
            model: PyTorch classification model
            class_names: List of class names
            device: 'cpu' or 'cuda'
            target_layer: Target layer for CAM (default: auto-detect)
            verbose: Print debug info
        """
        self.model = model
        self.class_names = class_names
        self.device = device
        self.verbose = verbose

        # Initialize CAM generator
        self.cam_generator = AdvancedCAM(model, target_layer, device)

        # Initialize mask pipeline
        self.mask_pipeline = CAMToMaskPipeline(verbose=verbose)

        # Initialize visualizer
        self.visualizer = LocalizationVisualizer()

    def localize(
        self,
        input_tensor: torch.Tensor,
        original_image: np.ndarray,
        method: Literal['gradcam', 'gradcam++', 'scorecam'] = 'gradcam++',
        target_class: Optional[int] = None,
        output_dir: Optional[Path] = None
    ) -> LocalizationResult:
        """
        Perform tumor localization.

        Args:
            input_tensor: (1, C, H, W) preprocessed tensor
            original_image: Original image for visualization
            method: CAM method to use
            target_class: Target class (default: predicted)
            output_dir: Optional directory to save outputs

        Returns:
            LocalizationResult with all localization info
        """
        # Generate CAM
        heatmap, pred_class_idx, confidence = self.cam_generator.generate(
            input_tensor, target_class, method
        )

        # Resize heatmap to match original image
        if heatmap.shape != original_image.shape[:2]:
            heatmap = resize(heatmap, original_image.shape[:2], preserve_range=True)

        # Get class name
        pred_class_name = self.class_names[pred_class_idx] if pred_class_idx < len(self.class_names) else str(pred_class_idx)

        # Process through mask pipeline
        result = self.mask_pipeline.process(
            heatmap,
            method_name=method,
            predicted_class=pred_class_name,
            confidence=confidence
        )

        # Save outputs if directory specified
        if output_dir is not None:
            self.visualizer.save_all_overlays(original_image, result, output_dir)

        return result


# Convenience function for integration
def localize_tumor(
    model: nn.Module,
    input_tensor: torch.Tensor,
    original_image: np.ndarray,
    class_names: List[str],
    device: str = 'cpu',
    method: str = 'gradcam++',
    output_dir: Optional[Path] = None,
    verbose: bool = False
) -> LocalizationResult:
    """
    Convenience function for tumor localization.

    Args:
        model: PyTorch classification model
        input_tensor: (1, C, H, W) preprocessed tensor
        original_image: Original image for visualization
        class_names: List of class names
        device: 'cpu' or 'cuda'
        method: 'gradcam', 'gradcam++', or 'scorecam'
        output_dir: Optional directory to save outputs
        verbose: Print debug info

    Returns:
        LocalizationResult with all localization info
    """
    localizer = TumorLocalizer(model, class_names, device, verbose=verbose)
    return localizer.localize(
        input_tensor, original_image, method, output_dir=output_dir
    )


if __name__ == "__main__":
    # Quick test with synthetic data
    print("Advanced Localization Module - Self Test")
    print("=" * 50)

    # Create synthetic heatmap with known blob
    heatmap = np.zeros((224, 224), dtype=np.float32)
    cv2.circle(heatmap, (100, 120), 30, 1.0, -1)  # Blob at (100, 120)
    heatmap = cv2.GaussianBlur(heatmap, (21, 21), 5)
    heatmap = heatmap / heatmap.max()

    # Process
    pipeline = CAMToMaskPipeline(verbose=True)
    result = pipeline.process(heatmap, method_name='synthetic')

    print(f"\nResults:")
    print(f"  BBox: {result.bbox}")
    print(f"  Centroid: {result.centroid}")
    print(f"  Area: {result.area_px} px ({result.area_ratio*100:.2f}%)")
    print(f"  Reliability: {result.reliability:.3f}")

    # Verify
    cx, cy = result.centroid
    expected_cx, expected_cy = 100, 120
    tolerance = 15

    if abs(cx - expected_cx) < tolerance and abs(cy - expected_cy) < tolerance:
        print("\n✅ PASS: Centroid within tolerance")
    else:
        print(f"\n❌ FAIL: Centroid {(cx, cy)} not near expected {(expected_cx, expected_cy)}")
