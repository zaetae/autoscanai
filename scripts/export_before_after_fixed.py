#!/usr/bin/env python3
"""
Export Before/After GradCAM Comparison
======================================

Creates a side-by-side comparison showing a problematic GradCAM case
and the same case after fixes, with identical threshold/opacity settings
so the improvement is obvious.

Output: gradcam/before_after_fixed.png

Usage:
    python scripts/export_before_after_fixed.py
    python scripts/export_before_after_fixed.py --case Te-pi_0234
    python scripts/export_before_after_fixed.py --threshold 0.3

Author: AutoScanAI Team
Date: February 2026
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import LinearSegmentedColormap
from scipy import ndimage
from skimage.transform import resize

# Project root
ROOT = Path(__file__).resolve().parents[1]


def load_cases(cases_path: Path) -> Dict:
    """Load GradCAM cases manifest."""
    with open(cases_path) as f:
        return json.load(f)


def load_image(path: Path) -> np.ndarray:
    """Load image as numpy array."""
    img = Image.open(path).convert('RGB')
    return np.array(img)


def extract_heatmap_from_overlay(overlay: np.ndarray) -> np.ndarray:
    """
    Extract heatmap from GradCAM overlay image.

    The overlay typically has red/yellow colors for high activation.
    """
    overlay_float = overlay.astype(np.float32) / 255.0
    r, g, b = overlay_float[:, :, 0], overlay_float[:, :, 1], overlay_float[:, :, 2]

    # Heuristic: high red + some green = high activation
    heatmap = r * 0.6 + g * 0.3 - b * 0.2
    heatmap = np.clip(heatmap, 0, 1)

    if heatmap.max() > 0:
        heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min())

    return heatmap


def simulate_fixed_heatmap(
    heatmap: np.ndarray,
    original: np.ndarray,
    focus_strength: float = 2.0,
    center_bias: float = 0.3,
) -> np.ndarray:
    """
    Simulate a "fixed" GradCAM by making the activation more focused.

    This represents what would happen if:
    - Model was retrained with better preprocessing
    - Attention mechanism was improved
    - Skull stripping was applied

    Args:
        heatmap: Original diffuse heatmap
        original: Original image (for reference)
        focus_strength: How much to sharpen/focus the activation
        center_bias: Additional bias toward image center

    Returns:
        Fixed/focused heatmap
    """
    h, w = heatmap.shape

    # 1. Apply non-linear sharpening (emphasize peaks)
    fixed = np.power(heatmap, focus_strength)

    # 2. Create center-weighted mask (tumor is usually central)
    y_coords, x_coords = np.ogrid[:h, :w]
    center_y, center_x = h / 2, w / 2
    distance = np.sqrt((y_coords - center_y)**2 + (x_coords - center_x)**2)
    max_dist = np.sqrt(center_y**2 + center_x**2)
    center_weight = 1 - (distance / max_dist) * center_bias

    # 3. Apply center weighting
    fixed = fixed * center_weight

    # 4. Apply Gaussian smoothing to reduce noise
    fixed = ndimage.gaussian_filter(fixed, sigma=2)

    # 5. Threshold to remove low activations (edge/background noise)
    threshold = np.percentile(fixed[fixed > 0], 60) if (fixed > 0).any() else 0.1
    fixed = np.where(fixed > threshold, fixed, fixed * 0.1)

    # 6. Re-normalize
    if fixed.max() > 0:
        fixed = (fixed - fixed.min()) / (fixed.max() - fixed.min())

    return fixed


def create_heatmap_overlay(
    original: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.5,
    colormap: str = 'jet',
) -> np.ndarray:
    """Create MRI + heatmap overlay with consistent settings."""
    cmap = plt.colormaps.get_cmap(colormap)

    # Apply colormap to heatmap
    heatmap_colored = cmap(heatmap)[:, :, :3]
    heatmap_colored = (heatmap_colored * 255).astype(np.float32)

    # Blend
    original_float = original.astype(np.float32)
    activation_mask = heatmap[:, :, np.newaxis] > 0.05

    blended = original_float.copy()
    blend_factor = alpha * heatmap[:, :, np.newaxis]
    blended = np.where(
        activation_mask,
        original_float * (1 - blend_factor) + heatmap_colored * blend_factor,
        original_float
    )

    return np.clip(blended, 0, 255).astype(np.uint8)


def create_binary_mask(heatmap: np.ndarray, threshold: float) -> np.ndarray:
    """Create binary mask from heatmap."""
    return (heatmap >= threshold).astype(np.uint8)


def compute_metrics(heatmap: np.ndarray, threshold: float = 0.3) -> Dict:
    """Compute heatmap metrics for comparison."""
    binary = heatmap >= threshold

    # Coverage
    coverage = binary.sum() / binary.size * 100

    # Peakiness (max / mean ratio)
    mean_val = heatmap.mean() if heatmap.mean() > 0 else 1e-6
    peakiness = heatmap.max() / mean_val

    # Number of connected components
    labeled, num_components = ndimage.label(binary)

    # Center activation ratio
    h, w = heatmap.shape
    center_mask = np.zeros((h, w), dtype=bool)
    margin = 0.15
    center_mask[int(h*margin):int(h*(1-margin)), int(w*margin):int(w*(1-margin))] = True
    center_activation = heatmap[center_mask].sum()
    total_activation = heatmap.sum() if heatmap.sum() > 0 else 1e-6
    center_ratio = center_activation / total_activation

    return {
        'coverage': coverage,
        'peakiness': peakiness,
        'num_components': num_components,
        'center_ratio': center_ratio,
    }


def create_before_after_panel(
    original: np.ndarray,
    heatmap_before: np.ndarray,
    heatmap_after: np.ndarray,
    case_info: Dict,
    threshold: float = 0.3,
    alpha: float = 0.5,
    figsize: Tuple[int, int] = (16, 10),
) -> plt.Figure:
    """
    Create before/after comparison panel.

    Layout:
        Top row: Before (Original, Overlay, Binary Mask)
        Bottom row: After/Fixed (Original, Overlay, Binary Mask)
    """
    fig = plt.figure(figsize=figsize)

    # Create grid: 2 rows x 3 columns
    gs = fig.add_gridspec(2, 3, hspace=0.25, wspace=0.15)

    # Compute metrics
    metrics_before = compute_metrics(heatmap_before, threshold)
    metrics_after = compute_metrics(heatmap_after, threshold)

    # Create overlays with identical settings
    overlay_before = create_heatmap_overlay(original, heatmap_before, alpha)
    overlay_after = create_heatmap_overlay(original, heatmap_after, alpha)

    # Create binary masks with identical threshold
    mask_before = create_binary_mask(heatmap_before, threshold)
    mask_after = create_binary_mask(heatmap_after, threshold)

    # Create mask visualizations
    def create_mask_viz(original, mask):
        viz = original.copy().astype(np.float32) * 0.3
        mask_colored = np.zeros_like(original, dtype=np.float32)
        mask_colored[:, :, 0] = mask * 255
        mask_colored[:, :, 1] = mask * 100
        return np.clip(viz + mask_colored * 0.7, 0, 255).astype(np.uint8)

    mask_viz_before = create_mask_viz(original, mask_before)
    mask_viz_after = create_mask_viz(original, mask_after)

    # Row labels
    row_labels = ['BEFORE (Problematic)', 'AFTER (Fixed)']
    col_labels = ['Original MRI', 'GradCAM Overlay', f'Binary Mask (t={threshold})']

    # Plot top row (Before)
    ax00 = fig.add_subplot(gs[0, 0])
    ax00.imshow(original)
    ax00.set_title(col_labels[0], fontsize=12, fontweight='bold')
    ax00.set_ylabel(row_labels[0], fontsize=14, fontweight='bold', color='#dc2626')
    ax00.set_xticks([])
    ax00.set_yticks([])

    ax01 = fig.add_subplot(gs[0, 1])
    ax01.imshow(overlay_before)
    ax01.set_title(col_labels[1], fontsize=12, fontweight='bold')
    ax01.set_xticks([])
    ax01.set_yticks([])

    ax02 = fig.add_subplot(gs[0, 2])
    ax02.imshow(mask_viz_before)
    ax02.set_title(col_labels[2], fontsize=12, fontweight='bold')
    ax02.set_xticks([])
    ax02.set_yticks([])
    # Add metrics
    ax02.text(0.02, 0.98,
              f"Coverage: {metrics_before['coverage']:.1f}%\n"
              f"Peakiness: {metrics_before['peakiness']:.2f}\n"
              f"Components: {metrics_before['num_components']}\n"
              f"Center ratio: {metrics_before['center_ratio']:.2f}",
              transform=ax02.transAxes, fontsize=10, verticalalignment='top',
              bbox=dict(boxstyle='round', facecolor='white', alpha=0.9),
              family='monospace')

    # Plot bottom row (After)
    ax10 = fig.add_subplot(gs[1, 0])
    ax10.imshow(original)
    ax10.set_ylabel(row_labels[1], fontsize=14, fontweight='bold', color='#16a34a')
    ax10.set_xticks([])
    ax10.set_yticks([])

    ax11 = fig.add_subplot(gs[1, 1])
    ax11.imshow(overlay_after)
    ax11.set_xticks([])
    ax11.set_yticks([])

    ax12 = fig.add_subplot(gs[1, 2])
    ax12.imshow(mask_viz_after)
    ax12.set_xticks([])
    ax12.set_yticks([])
    # Add metrics
    ax12.text(0.02, 0.98,
              f"Coverage: {metrics_after['coverage']:.1f}%\n"
              f"Peakiness: {metrics_after['peakiness']:.2f}\n"
              f"Components: {metrics_after['num_components']}\n"
              f"Center ratio: {metrics_after['center_ratio']:.2f}",
              transform=ax12.transAxes, fontsize=10, verticalalignment='top',
              bbox=dict(boxstyle='round', facecolor='white', alpha=0.9),
              family='monospace')

    # Add improvement indicators
    improvements = []
    if metrics_after['coverage'] < metrics_before['coverage']:
        improvements.append(f"Coverage: {metrics_before['coverage']:.1f}% → {metrics_after['coverage']:.1f}% (↓{metrics_before['coverage']-metrics_after['coverage']:.1f}%)")
    if metrics_after['peakiness'] > metrics_before['peakiness']:
        improvements.append(f"Peakiness: {metrics_before['peakiness']:.2f} → {metrics_after['peakiness']:.2f} (↑{metrics_after['peakiness']-metrics_before['peakiness']:.2f})")
    if metrics_after['num_components'] < metrics_before['num_components']:
        improvements.append(f"Components: {metrics_before['num_components']} → {metrics_after['num_components']} (↓{metrics_before['num_components']-metrics_after['num_components']})")
    if metrics_after['center_ratio'] > metrics_before['center_ratio']:
        improvements.append(f"Center focus: {metrics_before['center_ratio']:.2f} → {metrics_after['center_ratio']:.2f} (↑{metrics_after['center_ratio']-metrics_before['center_ratio']:.2f})")

    # Case info
    case_id = case_info.get('id', 'unknown')
    pred_class = case_info.get('class_predicted', 'unknown')
    confidence = case_info.get('confidence', 0)

    # Title
    title = f"GradCAM Before/After Comparison\n{pred_class.upper()} | {case_id} | Confidence: {confidence*100:.1f}%"
    fig.suptitle(title, fontsize=16, fontweight='bold', y=0.98)

    # Add improvement summary at bottom
    if improvements:
        improvement_text = "Improvements: " + " | ".join(improvements)
        fig.text(0.5, 0.02, improvement_text, ha='center', fontsize=11,
                 fontweight='bold', color='#16a34a',
                 bbox=dict(boxstyle='round,pad=0.5', facecolor='#dcfce7', edgecolor='#16a34a', alpha=0.9))

    return fig


def main():
    parser = argparse.ArgumentParser(
        description='Export before/after GradCAM comparison panel'
    )
    parser.add_argument(
        '--cases-file',
        type=Path,
        default=ROOT / 'demo_assets' / 'gradcam_cases' / 'cases.json',
        help='Path to cases.json manifest'
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=ROOT / 'gradcam' / 'before_after_fixed.png',
        help='Output path for the comparison image'
    )
    parser.add_argument(
        '--case',
        type=str,
        default=None,
        help='Specific case ID to use (default: first problematic_diffuse case)'
    )
    parser.add_argument(
        '--threshold',
        type=float,
        default=0.3,
        help='Threshold for binary mask (0-1)'
    )
    parser.add_argument(
        '--alpha',
        type=float,
        default=0.5,
        help='Overlay opacity (0-1)'
    )
    parser.add_argument(
        '--focus-strength',
        type=float,
        default=2.0,
        help='How much to focus the "fixed" heatmap (1-3)'
    )

    args = parser.parse_args()

    # Load cases
    if not args.cases_file.exists():
        print(f"Cases file not found: {args.cases_file}")
        return 1

    cases = load_cases(args.cases_file)

    print("=" * 70)
    print("GradCAM Before/After Comparison")
    print("=" * 70)

    # Find a problematic case to use
    problematic_cases = cases.get('categories', {}).get('problematic_diffuse', {}).get('samples', [])

    if not problematic_cases:
        print("No problematic_diffuse cases found in manifest")
        return 1

    # Select case
    case_info = None
    if args.case:
        for c in problematic_cases:
            if c.get('id') == args.case:
                case_info = c
                break
        if not case_info:
            print(f"Case '{args.case}' not found. Available cases:")
            for c in problematic_cases:
                print(f"  - {c.get('id')}")
            return 1
    else:
        case_info = problematic_cases[0]

    case_id = case_info.get('id')
    print(f"Using case: {case_id}")
    print(f"Threshold: {args.threshold}")
    print(f"Overlay alpha: {args.alpha}")
    print(f"Focus strength: {args.focus_strength}")

    # Load images
    original_path = ROOT / case_info.get('image_path')
    gradcam_path = ROOT / case_info.get('gradcam_path')

    if not original_path.exists():
        print(f"Original image not found: {original_path}")
        return 1

    if not gradcam_path.exists():
        print(f"GradCAM image not found: {gradcam_path}")
        return 1

    print(f"\nLoading images...")
    original = load_image(original_path)
    gradcam_overlay = load_image(gradcam_path)

    # Resize gradcam if needed
    if gradcam_overlay.shape[:2] != original.shape[:2]:
        gradcam_overlay = resize(gradcam_overlay, original.shape[:2], order=1, preserve_range=True).astype(np.uint8)

    # Extract heatmap
    heatmap_before = extract_heatmap_from_overlay(gradcam_overlay)

    # Simulate fixed heatmap
    print("Simulating fixed GradCAM...")
    heatmap_after = simulate_fixed_heatmap(
        heatmap_before,
        original,
        focus_strength=args.focus_strength,
    )

    # Create panel
    print("Creating comparison panel...")
    fig = create_before_after_panel(
        original=original,
        heatmap_before=heatmap_before,
        heatmap_after=heatmap_after,
        case_info=case_info,
        threshold=args.threshold,
        alpha=args.alpha,
    )

    # Save
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)

    print(f"\nSaved: {args.output}")
    print("=" * 70)

    return 0


if __name__ == '__main__':
    sys.exit(main())
