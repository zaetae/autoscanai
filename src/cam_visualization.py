#!/usr/bin/env python3
"""
CAM Visualization Module with UI Controls
==========================================

Provides configurable CAM visualization with controls for:
- Opacity: CAM overlay transparency
- Threshold: Binary mask cutoff
- Blur sigma: CAM smoothing

Renders multiple views:
- MRI alone
- MRI + CAM overlay
- Binary mask
- Bounding box overlay

Usage:
    from cam_visualization import CAMVisualizer, VisualizationConfig

    config = VisualizationConfig(opacity=0.5, threshold=0.5, blur_sigma=2.0)
    viz = CAMVisualizer(config)
    results = viz.render_all(mri_image, cam_heatmap, output_dir="./output")

Author: AutoScanAI Team
Date: January 2025
"""

import numpy as np
from pathlib import Path
from typing import Optional, Tuple, Dict, Any, List, Union
from dataclasses import dataclass, field
from scipy.ndimage import gaussian_filter
from skimage.transform import resize as sk_resize
from skimage.measure import label, regionprops

# Centralized metrics module
try:
    from metrics import compute_2d_metrics, Metrics2D
    HAS_METRICS_MODULE = True
except ImportError:
    HAS_METRICS_MODULE = False
from PIL import Image
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import LinearSegmentedColormap


# =============================================================================
# CONFIGURATION
# =============================================================================

@dataclass
class VisualizationConfig:
    """Configuration for CAM visualization controls."""

    # Opacity control (0.0 = transparent, 1.0 = opaque)
    opacity: float = 0.5

    # Threshold for binary mask (0.0-1.0)
    threshold: float = 0.5

    # Gaussian blur sigma for CAM smoothing (0 = no blur)
    blur_sigma: float = 1.0

    # Colormap for CAM heatmap
    colormap: str = "jet"

    # Whether to normalize CAM to 0-1 range
    normalize_cam: bool = True

    # Minimum area for bounding boxes (in pixels)
    min_bbox_area: int = 100

    # Bounding box color (RGB tuple or color name)
    bbox_color: str = "lime"

    # Bounding box line width
    bbox_linewidth: int = 2

    # Output image DPI
    output_dpi: int = 150

    # Output format
    output_format: str = "png"

    # Whether to include brain mask constraint
    use_brain_mask: bool = True

    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return {
            'opacity': self.opacity,
            'threshold': self.threshold,
            'blur_sigma': self.blur_sigma,
            'colormap': self.colormap,
            'normalize_cam': self.normalize_cam,
            'min_bbox_area': self.min_bbox_area,
            'bbox_color': self.bbox_color,
            'bbox_linewidth': self.bbox_linewidth,
            'output_dpi': self.output_dpi,
            'output_format': self.output_format,
            'use_brain_mask': self.use_brain_mask,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'VisualizationConfig':
        """Create config from dictionary."""
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class BoundingBox:
    """Bounding box for a detected region."""
    x: int  # Left
    y: int  # Top
    width: int
    height: int
    area: int
    centroid: Tuple[float, float]  # (y, x)
    confidence: float  # Mean CAM value in region

    def to_dict(self) -> Dict[str, Any]:
        return {
            'x': self.x, 'y': self.y,
            'width': self.width, 'height': self.height,
            'area': self.area,
            'centroid': self.centroid,
            'confidence': self.confidence,
        }


@dataclass
class VisualizationResult:
    """Result of CAM visualization."""
    mri_path: Optional[Path] = None
    mri_cam_path: Optional[Path] = None
    binary_mask_path: Optional[Path] = None
    bbox_overlay_path: Optional[Path] = None
    combined_path: Optional[Path] = None

    # Arrays (optional, if keep_arrays=True)
    mri_array: Optional[np.ndarray] = None
    cam_array: Optional[np.ndarray] = None
    overlay_array: Optional[np.ndarray] = None
    mask_array: Optional[np.ndarray] = None

    # Bounding boxes
    bounding_boxes: List[BoundingBox] = field(default_factory=list)

    # Config used
    config: Optional[VisualizationConfig] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            'mri_path': str(self.mri_path) if self.mri_path else None,
            'mri_cam_path': str(self.mri_cam_path) if self.mri_cam_path else None,
            'binary_mask_path': str(self.binary_mask_path) if self.binary_mask_path else None,
            'bbox_overlay_path': str(self.bbox_overlay_path) if self.bbox_overlay_path else None,
            'combined_path': str(self.combined_path) if self.combined_path else None,
            'bounding_boxes': [bb.to_dict() for bb in self.bounding_boxes],
            'config': self.config.to_dict() if self.config else None,
        }


# =============================================================================
# CAM VISUALIZER
# =============================================================================

class CAMVisualizer:
    """
    CAM visualization with configurable controls.

    Provides methods to render:
    - MRI image alone
    - MRI with CAM overlay
    - Binary mask from thresholded CAM
    - Bounding box overlay

    Example:
        config = VisualizationConfig(opacity=0.6, threshold=0.4, blur_sigma=2.0)
        viz = CAMVisualizer(config)
        result = viz.render_all(mri, cam, output_dir="./output")
    """

    def __init__(self, config: Optional[VisualizationConfig] = None):
        """
        Initialize visualizer with configuration.

        Args:
            config: Visualization configuration (uses defaults if None)
        """
        self.config = config or VisualizationConfig()

    def preprocess_cam(
        self,
        cam: np.ndarray,
        target_shape: Optional[Tuple[int, int]] = None,
    ) -> np.ndarray:
        """
        Preprocess CAM: resize, normalize, blur.

        Args:
            cam: Raw CAM heatmap
            target_shape: Target (H, W) shape

        Returns:
            Preprocessed CAM
        """
        # Resize if needed
        if target_shape is not None and cam.shape != target_shape:
            cam = sk_resize(cam, target_shape, order=1, preserve_range=True)

        # Normalize to 0-1
        if self.config.normalize_cam:
            cam_min, cam_max = cam.min(), cam.max()
            if cam_max > cam_min:
                cam = (cam - cam_min) / (cam_max - cam_min)
            else:
                cam = np.zeros_like(cam)

        # Apply Gaussian blur
        if self.config.blur_sigma > 0:
            cam = gaussian_filter(cam, sigma=self.config.blur_sigma)
            # Re-normalize after blur
            if cam.max() > 0:
                cam = cam / cam.max()

        return cam.astype(np.float32)

    def preprocess_mri(self, mri: np.ndarray) -> np.ndarray:
        """
        Preprocess MRI for display.

        Args:
            mri: Raw MRI image

        Returns:
            Normalized MRI (0-1 range)
        """
        mri = mri.astype(np.float32)

        # Handle 3D input
        if mri.ndim == 3:
            if mri.shape[2] == 1:
                mri = mri[:, :, 0]
            else:
                mri = np.mean(mri, axis=2)

        # Normalize to 0-1
        mri_min, mri_max = mri.min(), mri.max()
        if mri_max > mri_min:
            mri = (mri - mri_min) / (mri_max - mri_min)

        return mri

    def create_overlay(
        self,
        mri: np.ndarray,
        cam: np.ndarray,
    ) -> np.ndarray:
        """
        Create MRI + CAM overlay image.

        Args:
            mri: Preprocessed MRI (H, W), 0-1 range
            cam: Preprocessed CAM (H, W), 0-1 range

        Returns:
            RGB overlay image (H, W, 3), 0-1 range
        """
        # Get colormap
        cmap = plt.get_cmap(self.config.colormap)

        # Apply colormap to CAM
        cam_colored = cmap(cam)[:, :, :3]  # Remove alpha

        # Create grayscale RGB from MRI
        mri_rgb = np.stack([mri, mri, mri], axis=-1)

        # Blend based on opacity
        alpha = self.config.opacity
        overlay = mri_rgb * (1 - alpha * cam[:, :, np.newaxis]) + cam_colored * alpha * cam[:, :, np.newaxis]

        return np.clip(overlay, 0, 1).astype(np.float32)

    def create_binary_mask(
        self,
        cam: np.ndarray,
        brain_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Create binary mask from thresholded CAM.

        Args:
            cam: Preprocessed CAM (H, W)
            brain_mask: Optional brain mask constraint

        Returns:
            Binary mask (H, W)
        """
        mask = cam > self.config.threshold

        if brain_mask is not None and self.config.use_brain_mask:
            if brain_mask.shape != cam.shape:
                brain_mask = sk_resize(
                    brain_mask.astype(float),
                    cam.shape,
                    order=0,
                    preserve_range=True
                ) > 0.5
            mask = mask & brain_mask

        return mask

    def extract_bounding_boxes(
        self,
        mask: np.ndarray,
        cam: np.ndarray,
    ) -> List[BoundingBox]:
        """
        Extract bounding boxes from binary mask.

        Args:
            mask: Binary mask
            cam: CAM for confidence calculation

        Returns:
            List of BoundingBox objects
        """
        labeled = label(mask)
        regions = regionprops(labeled)

        boxes = []
        for region in regions:
            if region.area < self.config.min_bbox_area:
                continue

            # Get bounding box (min_row, min_col, max_row, max_col)
            min_row, min_col, max_row, max_col = region.bbox
            width = max_col - min_col
            height = max_row - min_row

            # Calculate confidence (mean CAM value in region)
            region_mask = labeled == region.label
            confidence = cam[region_mask].mean()

            boxes.append(BoundingBox(
                x=min_col,
                y=min_row,
                width=width,
                height=height,
                area=region.area,
                centroid=(region.centroid[0], region.centroid[1]),
                confidence=float(confidence),
            ))

        # Sort by confidence (highest first)
        boxes.sort(key=lambda b: b.confidence, reverse=True)

        return boxes

    def render_mri(
        self,
        mri: np.ndarray,
        output_path: Optional[Path] = None,
        title: str = "MRI",
    ) -> np.ndarray:
        """
        Render MRI image alone.

        Args:
            mri: MRI image
            output_path: Optional save path
            title: Image title

        Returns:
            Rendered image as numpy array
        """
        mri = self.preprocess_mri(mri)

        fig, ax = plt.subplots(figsize=(6, 6))
        ax.imshow(mri, cmap='gray')
        ax.set_title(title)
        ax.axis('off')
        plt.tight_layout()

        img = self._fig_to_array(fig)

        if output_path:
            fig.savefig(output_path, dpi=self.config.output_dpi,
                       bbox_inches='tight', format=self.config.output_format)

        plt.close(fig)
        return img

    def render_mri_cam(
        self,
        mri: np.ndarray,
        cam: np.ndarray,
        output_path: Optional[Path] = None,
        title: str = "MRI + CAM",
    ) -> np.ndarray:
        """
        Render MRI with CAM overlay.

        Args:
            mri: MRI image
            cam: CAM heatmap
            output_path: Optional save path
            title: Image title

        Returns:
            Rendered image as numpy array
        """
        mri = self.preprocess_mri(mri)
        cam = self.preprocess_cam(cam, mri.shape)
        overlay = self.create_overlay(mri, cam)

        fig, ax = plt.subplots(figsize=(6, 6))
        ax.imshow(overlay)
        ax.set_title(f"{title}\n(opacity={self.config.opacity:.2f}, blur={self.config.blur_sigma:.1f})")
        ax.axis('off')
        plt.tight_layout()

        # Add colorbar
        sm = plt.cm.ScalarMappable(cmap=self.config.colormap, norm=plt.Normalize(0, 1))
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label('CAM Intensity')

        img = self._fig_to_array(fig)

        if output_path:
            fig.savefig(output_path, dpi=self.config.output_dpi,
                       bbox_inches='tight', format=self.config.output_format)

        plt.close(fig)
        return img

    def render_binary_mask(
        self,
        cam: np.ndarray,
        brain_mask: Optional[np.ndarray] = None,
        output_path: Optional[Path] = None,
        title: str = "Binary Mask",
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Render binary mask from thresholded CAM.

        Args:
            cam: CAM heatmap
            brain_mask: Optional brain mask constraint
            output_path: Optional save path
            title: Image title

        Returns:
            (rendered image, binary mask)
        """
        cam = self.preprocess_cam(cam)
        mask = self.create_binary_mask(cam, brain_mask)

        fig, ax = plt.subplots(figsize=(6, 6))
        ax.imshow(mask, cmap='gray')
        ax.set_title(f"{title}\n(threshold={self.config.threshold:.2f})")
        ax.axis('off')
        plt.tight_layout()

        img = self._fig_to_array(fig)

        if output_path:
            fig.savefig(output_path, dpi=self.config.output_dpi,
                       bbox_inches='tight', format=self.config.output_format)

        plt.close(fig)
        return img, mask

    def render_bbox_overlay(
        self,
        mri: np.ndarray,
        cam: np.ndarray,
        brain_mask: Optional[np.ndarray] = None,
        output_path: Optional[Path] = None,
        title: str = "Bounding Boxes",
    ) -> Tuple[np.ndarray, List[BoundingBox]]:
        """
        Render MRI with bounding box overlay.

        Args:
            mri: MRI image
            cam: CAM heatmap
            brain_mask: Optional brain mask constraint
            output_path: Optional save path
            title: Image title

        Returns:
            (rendered image, list of bounding boxes)
        """
        mri = self.preprocess_mri(mri)
        cam = self.preprocess_cam(cam, mri.shape)
        mask = self.create_binary_mask(cam, brain_mask)
        boxes = self.extract_bounding_boxes(mask, cam)

        fig, ax = plt.subplots(figsize=(6, 6))
        ax.imshow(mri, cmap='gray')

        for i, box in enumerate(boxes):
            rect = patches.Rectangle(
                (box.x, box.y), box.width, box.height,
                linewidth=self.config.bbox_linewidth,
                edgecolor=self.config.bbox_color,
                facecolor='none',
            )
            ax.add_patch(rect)

            # Add label with confidence
            ax.text(
                box.x, box.y - 5,
                f"#{i+1} ({box.confidence:.2f})",
                color=self.config.bbox_color,
                fontsize=8,
                fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.2', facecolor='black', alpha=0.7),
            )

        ax.set_title(f"{title}\n({len(boxes)} regions, threshold={self.config.threshold:.2f})")
        ax.axis('off')
        plt.tight_layout()

        img = self._fig_to_array(fig)

        if output_path:
            fig.savefig(output_path, dpi=self.config.output_dpi,
                       bbox_inches='tight', format=self.config.output_format)

        plt.close(fig)
        return img, boxes

    def render_combined(
        self,
        mri: np.ndarray,
        cam: np.ndarray,
        brain_mask: Optional[np.ndarray] = None,
        output_path: Optional[Path] = None,
        title: str = "CAM Visualization",
    ) -> np.ndarray:
        """
        Render all views in a single combined figure.

        Args:
            mri: MRI image
            cam: CAM heatmap
            brain_mask: Optional brain mask constraint
            output_path: Optional save path
            title: Main title

        Returns:
            Combined figure as numpy array
        """
        mri = self.preprocess_mri(mri)
        cam = self.preprocess_cam(cam, mri.shape)
        overlay = self.create_overlay(mri, cam)
        mask = self.create_binary_mask(cam, brain_mask)
        boxes = self.extract_bounding_boxes(mask, cam)

        fig, axes = plt.subplots(2, 2, figsize=(12, 12))
        fig.suptitle(f"{title}\nControls: opacity={self.config.opacity:.2f}, "
                    f"threshold={self.config.threshold:.2f}, blur={self.config.blur_sigma:.1f}",
                    fontsize=12, fontweight='bold')

        # 1. MRI alone
        ax = axes[0, 0]
        ax.imshow(mri, cmap='gray')
        ax.set_title("MRI")
        ax.axis('off')

        # 2. MRI + CAM
        ax = axes[0, 1]
        im = ax.imshow(overlay)
        ax.set_title("MRI + CAM Overlay")
        ax.axis('off')

        # 3. Binary mask
        ax = axes[1, 0]
        ax.imshow(mask, cmap='gray')
        ax.set_title(f"Binary Mask (threshold={self.config.threshold:.2f})")
        ax.axis('off')

        # 4. Bounding boxes
        ax = axes[1, 1]
        ax.imshow(mri, cmap='gray')
        for i, box in enumerate(boxes):
            rect = patches.Rectangle(
                (box.x, box.y), box.width, box.height,
                linewidth=self.config.bbox_linewidth,
                edgecolor=self.config.bbox_color,
                facecolor='none',
            )
            ax.add_patch(rect)
            ax.text(
                box.x, box.y - 3,
                f"#{i+1}",
                color=self.config.bbox_color,
                fontsize=8,
                fontweight='bold',
            )
        ax.set_title(f"Bounding Boxes ({len(boxes)} regions)")
        ax.axis('off')

        plt.tight_layout()

        img = self._fig_to_array(fig)

        if output_path:
            fig.savefig(output_path, dpi=self.config.output_dpi,
                       bbox_inches='tight', format=self.config.output_format)

        plt.close(fig)
        return img

    def render_all(
        self,
        mri: np.ndarray,
        cam: np.ndarray,
        output_dir: Optional[Union[str, Path]] = None,
        brain_mask: Optional[np.ndarray] = None,
        prefix: str = "cam",
        keep_arrays: bool = False,
    ) -> VisualizationResult:
        """
        Render all visualizations and save to output directory.

        Args:
            mri: MRI image
            cam: CAM heatmap
            output_dir: Directory to save outputs
            brain_mask: Optional brain mask constraint
            prefix: Filename prefix
            keep_arrays: Whether to include arrays in result

        Returns:
            VisualizationResult with paths and metadata
        """
        result = VisualizationResult(config=self.config)

        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)

        fmt = self.config.output_format

        # Preprocess once
        mri_proc = self.preprocess_mri(mri)
        cam_proc = self.preprocess_cam(cam, mri_proc.shape)

        # 1. MRI alone
        if output_dir:
            result.mri_path = output_dir / f"{prefix}_mri.{fmt}"
        self.render_mri(mri, result.mri_path)

        # 2. MRI + CAM
        if output_dir:
            result.mri_cam_path = output_dir / f"{prefix}_overlay.{fmt}"
        self.render_mri_cam(mri, cam, result.mri_cam_path)

        # 3. Binary mask
        if output_dir:
            result.binary_mask_path = output_dir / f"{prefix}_mask.{fmt}"
        _, mask = self.render_binary_mask(cam, brain_mask, result.binary_mask_path)

        # 4. Bounding boxes
        if output_dir:
            result.bbox_overlay_path = output_dir / f"{prefix}_bbox.{fmt}"
        _, boxes = self.render_bbox_overlay(mri, cam, brain_mask, result.bbox_overlay_path)
        result.bounding_boxes = boxes

        # 5. Combined
        if output_dir:
            result.combined_path = output_dir / f"{prefix}_combined.{fmt}"
        self.render_combined(mri, cam, brain_mask, result.combined_path)

        # Save metadata
        if output_dir:
            metadata_path = output_dir / f"{prefix}_metadata.json"
            with open(metadata_path, 'w') as f:
                json.dump(result.to_dict(), f, indent=2)

        # Keep arrays if requested
        if keep_arrays:
            result.mri_array = mri_proc
            result.cam_array = cam_proc
            result.overlay_array = self.create_overlay(mri_proc, cam_proc)
            result.mask_array = mask

        return result

    def _fig_to_array(self, fig) -> np.ndarray:
        """Convert matplotlib figure to numpy array."""
        fig.canvas.draw()
        try:
            img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
        except AttributeError:
            img = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
            img = img.reshape(fig.canvas.get_width_height()[::-1] + (3,))
        return img


# =============================================================================
# CONVENIENCE FUNCTIONS
# =============================================================================

def visualize_cam(
    mri: np.ndarray,
    cam: np.ndarray,
    output_dir: Union[str, Path],
    opacity: float = 0.5,
    threshold: float = 0.5,
    blur_sigma: float = 1.0,
    brain_mask: Optional[np.ndarray] = None,
    prefix: str = "cam",
) -> VisualizationResult:
    """
    Convenience function to visualize CAM with custom settings.

    Args:
        mri: MRI image
        cam: CAM heatmap
        output_dir: Output directory
        opacity: Overlay opacity (0-1)
        threshold: Binary mask threshold (0-1)
        blur_sigma: Gaussian blur sigma
        brain_mask: Optional brain mask
        prefix: Output filename prefix

    Returns:
        VisualizationResult with all outputs
    """
    config = VisualizationConfig(
        opacity=opacity,
        threshold=threshold,
        blur_sigma=blur_sigma,
    )
    viz = CAMVisualizer(config)
    return viz.render_all(mri, cam, output_dir, brain_mask, prefix)


def create_parameter_sweep(
    mri: np.ndarray,
    cam: np.ndarray,
    output_dir: Union[str, Path],
    opacities: List[float] = [0.3, 0.5, 0.7],
    thresholds: List[float] = [0.3, 0.5, 0.7],
    blur_sigmas: List[float] = [0, 1, 2],
) -> Dict[str, VisualizationResult]:
    """
    Create visualizations for multiple parameter combinations.

    Useful for finding optimal visualization settings.

    Args:
        mri: MRI image
        cam: CAM heatmap
        output_dir: Output directory
        opacities: List of opacity values to try
        thresholds: List of threshold values to try
        blur_sigmas: List of blur sigma values to try

    Returns:
        Dictionary mapping parameter string to results
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = {}

    for opacity in opacities:
        for threshold in thresholds:
            for blur_sigma in blur_sigmas:
                config = VisualizationConfig(
                    opacity=opacity,
                    threshold=threshold,
                    blur_sigma=blur_sigma,
                )
                viz = CAMVisualizer(config)

                param_str = f"op{opacity:.1f}_th{threshold:.1f}_bl{blur_sigma:.1f}"
                subdir = output_dir / param_str

                result = viz.render_all(mri, cam, subdir, prefix="cam")
                results[param_str] = result

    # Create summary grid
    _create_sweep_summary(mri, cam, results, output_dir)

    return results


def _create_sweep_summary(
    mri: np.ndarray,
    cam: np.ndarray,
    results: Dict[str, VisualizationResult],
    output_dir: Path,
):
    """Create summary grid of parameter sweep."""
    n = len(results)
    cols = min(4, n)
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    if rows == 1:
        axes = [axes] if cols == 1 else axes
    axes = np.array(axes).flatten()

    for i, (param_str, result) in enumerate(results.items()):
        if i >= len(axes):
            break

        ax = axes[i]
        config = result.config

        # Create quick overlay
        viz = CAMVisualizer(config)
        mri_proc = viz.preprocess_mri(mri)
        cam_proc = viz.preprocess_cam(cam, mri_proc.shape)
        overlay = viz.create_overlay(mri_proc, cam_proc)

        ax.imshow(overlay)
        ax.set_title(f"op={config.opacity:.1f}, th={config.threshold:.1f}, bl={config.blur_sigma:.1f}",
                    fontsize=8)
        ax.axis('off')

    # Hide unused subplots
    for i in range(len(results), len(axes)):
        axes[i].axis('off')

    plt.suptitle("Parameter Sweep Summary", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_dir / "sweep_summary.png", dpi=150, bbox_inches='tight')
    plt.close()


# =============================================================================
# CAM DEBUG EXPORT
# =============================================================================

@dataclass
class CAMDebugResult:
    """Result of CAM debug export."""
    output_dir: Path
    preprocessed_preview_path: Optional[Path] = None
    raw_cam_path: Optional[Path] = None
    normalized_cam_path: Optional[Path] = None
    overlay_path: Optional[Path] = None
    thresholded_mask_path: Optional[Path] = None
    stats_json_path: Optional[Path] = None
    stats: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            'output_dir': str(self.output_dir),
            'preprocessed_preview_path': str(self.preprocessed_preview_path) if self.preprocessed_preview_path else None,
            'raw_cam_path': str(self.raw_cam_path) if self.raw_cam_path else None,
            'normalized_cam_path': str(self.normalized_cam_path) if self.normalized_cam_path else None,
            'overlay_path': str(self.overlay_path) if self.overlay_path else None,
            'thresholded_mask_path': str(self.thresholded_mask_path) if self.thresholded_mask_path else None,
            'stats_json_path': str(self.stats_json_path) if self.stats_json_path else None,
            'stats': self.stats,
        }


def save_cam_debug(
    output_dir: Union[str, Path],
    raw_cam: np.ndarray,
    mri_image: Optional[np.ndarray] = None,
    preprocessed_tensor: Optional[np.ndarray] = None,
    threshold: float = 0.5,
    colormap: str = "jet",
    prefix: str = "cam_debug",
) -> CAMDebugResult:
    """
    Save comprehensive CAM debug artifacts for analysis.

    Outputs:
        1. preprocessed_tensor_preview.png - Visualization of the preprocessed input tensor
        2. raw_cam.npy - Raw CAM values as numpy array
        3. normalized_cam.png - Normalized CAM heatmap visualization
        4. overlay.png - CAM overlaid on MRI image
        5. thresholded_mask.png - Binary mask from thresholded CAM
        6. stats.json - Statistics including max, mean, coverage%, entropy

    Args:
        output_dir: Directory to save debug outputs
        raw_cam: Raw CAM array (H, W), can be unnormalized
        mri_image: Optional MRI image for overlay (H, W) or (H, W, C)
        preprocessed_tensor: Optional preprocessed input tensor for preview
        threshold: Threshold for binary mask (0-1)
        colormap: Matplotlib colormap for CAM visualization
        prefix: Filename prefix for outputs

    Returns:
        CAMDebugResult with paths to all saved files and computed stats
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    result = CAMDebugResult(output_dir=output_dir)

    # Ensure raw_cam is 2D
    if raw_cam.ndim > 2:
        raw_cam = raw_cam.squeeze()

    # 1. Save raw CAM as numpy
    raw_cam_path = output_dir / f"{prefix}_raw_cam.npy"
    np.save(raw_cam_path, raw_cam)
    result.raw_cam_path = raw_cam_path

    # 2. Normalize CAM to 0-1 range
    cam_min, cam_max = raw_cam.min(), raw_cam.max()
    if cam_max > cam_min:
        normalized_cam = (raw_cam - cam_min) / (cam_max - cam_min)
    else:
        normalized_cam = np.zeros_like(raw_cam)

    # 3. Save normalized CAM as PNG (grayscale heatmap)
    normalized_cam_path = output_dir / f"{prefix}_normalized_cam.png"
    fig, ax = plt.subplots(figsize=(6, 6))
    cmap = plt.get_cmap(colormap)
    im = ax.imshow(normalized_cam, cmap=cmap, vmin=0, vmax=1)
    ax.set_title(f"Normalized CAM\nmax={cam_max:.4f}, min={cam_min:.4f}")
    ax.axis('off')
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    fig.savefig(normalized_cam_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    result.normalized_cam_path = normalized_cam_path

    # 4. Save preprocessed tensor preview if provided
    if preprocessed_tensor is not None:
        preprocessed_path = output_dir / f"{prefix}_preprocessed_tensor.png"
        tensor_preview = preprocessed_tensor.copy()

        # Handle different tensor shapes
        if tensor_preview.ndim == 4:
            tensor_preview = tensor_preview[0]  # Remove batch dim
        if tensor_preview.ndim == 3:
            if tensor_preview.shape[0] in (1, 3):
                # CHW format -> HWC
                tensor_preview = np.transpose(tensor_preview, (1, 2, 0))
            if tensor_preview.shape[-1] == 1:
                tensor_preview = tensor_preview.squeeze(-1)

        # Normalize for visualization
        t_min, t_max = tensor_preview.min(), tensor_preview.max()
        if t_max > t_min:
            tensor_preview = (tensor_preview - t_min) / (t_max - t_min)

        fig, ax = plt.subplots(figsize=(6, 6))
        if tensor_preview.ndim == 2:
            ax.imshow(tensor_preview, cmap='gray')
        else:
            ax.imshow(tensor_preview)
        ax.set_title(f"Preprocessed Tensor\nshape={preprocessed_tensor.shape}\nrange=[{t_min:.3f}, {t_max:.3f}]")
        ax.axis('off')
        plt.tight_layout()
        fig.savefig(preprocessed_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        result.preprocessed_preview_path = preprocessed_path

    # 5. Save overlay if MRI image provided
    if mri_image is not None:
        overlay_path = output_dir / f"{prefix}_overlay.png"

        # Preprocess MRI image
        mri_proc = mri_image.copy().astype(np.float32)
        if mri_proc.ndim == 3:
            if mri_proc.shape[-1] == 1:
                mri_proc = mri_proc.squeeze(-1)
            elif mri_proc.shape[-1] > 1:
                mri_proc = np.mean(mri_proc, axis=-1)

        # Normalize MRI
        mri_min, mri_max = mri_proc.min(), mri_proc.max()
        if mri_max > mri_min:
            mri_proc = (mri_proc - mri_min) / (mri_max - mri_min)

        # Resize CAM to match MRI if needed
        if normalized_cam.shape != mri_proc.shape:
            normalized_cam_resized = sk_resize(
                normalized_cam, mri_proc.shape, order=1, preserve_range=True
            )
        else:
            normalized_cam_resized = normalized_cam

        # Create RGB overlay
        cmap_fn = plt.get_cmap(colormap)
        cam_colored = cmap_fn(normalized_cam_resized)[:, :, :3]
        mri_rgb = np.stack([mri_proc, mri_proc, mri_proc], axis=-1)

        # Blend with alpha based on CAM intensity
        alpha = 0.5
        overlay = mri_rgb * (1 - alpha * normalized_cam_resized[:, :, np.newaxis]) + \
                  cam_colored * alpha * normalized_cam_resized[:, :, np.newaxis]
        overlay = np.clip(overlay, 0, 1)

        fig, ax = plt.subplots(figsize=(6, 6))
        ax.imshow(overlay)
        ax.set_title("CAM Overlay")
        ax.axis('off')
        plt.tight_layout()
        fig.savefig(overlay_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        result.overlay_path = overlay_path

    # 6. Save thresholded mask
    thresholded_mask_path = output_dir / f"{prefix}_thresholded_mask.png"
    binary_mask = (normalized_cam > threshold).astype(np.uint8)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(binary_mask, cmap='gray', vmin=0, vmax=1)
    ax.set_title(f"Thresholded Mask (threshold={threshold:.2f})")
    ax.axis('off')
    plt.tight_layout()
    fig.savefig(thresholded_mask_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    result.thresholded_mask_path = thresholded_mask_path

    # 7. Compute and save statistics
    stats = compute_cam_stats(raw_cam, normalized_cam, binary_mask, threshold)
    stats_json_path = output_dir / f"{prefix}_stats.json"
    with open(stats_json_path, 'w') as f:
        json.dump(stats, f, indent=2)
    result.stats_json_path = stats_json_path
    result.stats = stats

    return result


def compute_cam_stats(
    raw_cam: np.ndarray,
    normalized_cam: np.ndarray,
    binary_mask: np.ndarray,
    threshold: float,
) -> Dict[str, Any]:
    """
    Compute comprehensive statistics for CAM analysis.

    Uses centralized metrics module for consistent computations.

    Invariants:
        - If mask_sum == 0: component_count=0, largest_component_area=0, coverage_percent=0
        - If total_pixels == 0: coverage_percent=None (not 0.0)
        - Connected components only computed when mask_sum > 0

    Args:
        raw_cam: Raw (unnormalized) CAM values
        normalized_cam: Normalized CAM (0-1 range)
        binary_mask: Thresholded binary mask
        threshold: Threshold used for masking

    Returns:
        Dict with statistics including:
            - max, min, mean, std of raw and normalized CAM
            - coverage_percent: Percentage of pixels above threshold (None if total_pixels=0)
            - component_count: Number of connected components (0 if mask empty)
            - largest_component_area: Area of largest component (0 if mask empty)
            - entropy: Shannon entropy of the CAM distribution
            - histogram: Binned distribution
    """
    # Raw CAM stats
    raw_stats = {
        'max': float(raw_cam.max()),
        'min': float(raw_cam.min()),
        'mean': float(raw_cam.mean()),
        'std': float(raw_cam.std()),
    }

    # Normalized CAM stats
    norm_stats = {
        'max': float(normalized_cam.max()),
        'min': float(normalized_cam.min()),
        'mean': float(normalized_cam.mean()),
        'std': float(normalized_cam.std()),
    }

    # Use centralized metrics module for mask analysis
    if HAS_METRICS_MODULE:
        # Use centralized compute_2d_metrics for consistent computation
        metrics_2d = compute_2d_metrics(
            mask=binary_mask,
            intensity_image=normalized_cam,
            compute_components=True,
        )
        coverage_percent = round((metrics_2d.area_ratio or 0.0) * 100, 2) if metrics_2d.area_ratio is not None else None
        component_count = metrics_2d.component_count
        largest_component_area = metrics_2d.largest_component_area
        entropy = metrics_2d.entropy
        total_pixels = metrics_2d.total_pixels
        mask_sum = metrics_2d.area_px
    else:
        # Fallback: inline computation (same invariants as centralized module)
        total_pixels = binary_mask.size
        mask_sum = int(binary_mask.sum())

        # INVARIANT: If total_pixels == 0, coverage_percent is None
        if total_pixels == 0:
            coverage_percent = None
        else:
            coverage_percent = round((mask_sum / total_pixels) * 100, 2)

        # INVARIANT: Connected components only computed when mask_sum > 0
        component_count = 0
        largest_component_area = 0

        if mask_sum > 0:
            labeled = label(binary_mask)
            regions = regionprops(labeled)
            component_count = len(regions)
            if component_count > 0:
                largest_component_area = max(r.area for r in regions)

        # Shannon entropy of normalized CAM distribution
        cam_flat = normalized_cam.flatten()
        cam_positive = cam_flat[cam_flat > 0]
        if len(cam_positive) > 0:
            cam_prob = cam_positive / cam_positive.sum()
            entropy = -np.sum(cam_prob * np.log2(cam_prob + 1e-10))
            entropy = round(float(entropy), 4)
        else:
            entropy = 0.0

    # Histogram of normalized CAM values (10 bins from 0 to 1)
    hist_counts, hist_edges = np.histogram(normalized_cam.flatten(), bins=10, range=(0, 1))
    histogram = {
        'counts': hist_counts.tolist(),
        'bin_edges': hist_edges.tolist(),
        'bin_labels': [f"{hist_edges[i]:.1f}-{hist_edges[i+1]:.1f}" for i in range(len(hist_counts))],
    }

    return {
        'raw_cam': raw_stats,
        'normalized_cam': norm_stats,
        'threshold': threshold,
        'coverage_percent': coverage_percent,
        'positive_pixels': mask_sum,
        'total_pixels': total_pixels,
        'component_count': component_count,
        'largest_component_area': largest_component_area,
        'entropy': entropy,
        'histogram': histogram,
        'shape': list(raw_cam.shape),
    }


# =============================================================================
# MODULE EXPORTS
# =============================================================================

__all__ = [
    'VisualizationConfig',
    'BoundingBox',
    'VisualizationResult',
    'CAMVisualizer',
    'visualize_cam',
    'create_parameter_sweep',
    'save_cam_debug',
    'compute_cam_stats',
    'CAMDebugResult',
]


if __name__ == "__main__":
    # Demo
    print("CAM Visualization Demo")
    print("=" * 50)

    # Create synthetic data
    np.random.seed(42)
    size = 224

    # MRI-like image
    mri = np.zeros((size, size), dtype=np.float32)
    y, x = np.ogrid[:size, :size]
    center = size // 2
    brain = ((x - center) ** 2 / (0.4 * size) ** 2 +
             (y - center) ** 2 / (0.45 * size) ** 2) < 1
    mri[brain] = 0.5 + np.random.rand(brain.sum()) * 0.3
    mri += np.random.rand(size, size) * 0.1

    # CAM with tumor-like activation
    cam = np.zeros((size, size), dtype=np.float32)
    tumor = ((x - center - 30) ** 2 + (y - center + 20) ** 2) < 900
    cam[tumor] = 0.7 + np.random.rand(tumor.sum()) * 0.3
    small_region = ((x - center + 50) ** 2 + (y - center - 40) ** 2) < 200
    cam[small_region] = 0.5

    # Visualize
    from pathlib import Path
    output_dir = Path(__file__).parent.parent / "reports" / "cam_viz_demo"

    config = VisualizationConfig(
        opacity=0.6,
        threshold=0.4,
        blur_sigma=2.0,
    )
    viz = CAMVisualizer(config)
    result = viz.render_all(mri, cam, output_dir, prefix="demo")

    print(f"Outputs saved to: {output_dir}")
    print(f"Bounding boxes found: {len(result.bounding_boxes)}")
    for i, box in enumerate(result.bounding_boxes):
        print(f"  Box {i+1}: {box.width}x{box.height} at ({box.x}, {box.y}), "
              f"confidence={box.confidence:.2f}")
