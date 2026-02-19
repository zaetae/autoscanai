#!/usr/bin/env python3
"""
Export GradCAM Panel Images
============================

For each case in cases.json, creates a 4-tile panel PNG:
    1. Original MRI
    2. MRI + CAM overlay
    3. Binary CAM mask (thresholded)
    4. Bounding box overlay / connected components

Outputs saved to gradcam/ with filenames: {class}_{case_id}_panel.png

Usage:
    python scripts/export_gradcam_panels.py
    python scripts/export_gradcam_panels.py --threshold 0.3
    python scripts/export_gradcam_panels.py --output-dir demo_artifacts/gradcam

Author: AutoScanAI Team
Date: February 2026
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.colors import LinearSegmentedColormap
from scipy import ndimage

# Project root
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cam_postprocess import (
    postprocess_cam_mask,
    PostprocessConfig,
    ThresholdConfig,
    parse_postprocess_args,
    config_from_args,
    threshold_config_from_args,
)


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
    We extract intensity based on the red-yellow gradient.
    """
    # Convert to float
    overlay_float = overlay.astype(np.float32) / 255.0

    # Extract based on red channel dominance (GradCAM uses jet/hot colormap)
    # High activation = red/yellow, Low = blue/green
    r, g, b = overlay_float[:, :, 0], overlay_float[:, :, 1], overlay_float[:, :, 2]

    # Heuristic: high red + some green = high activation
    # We use a weighted combination
    heatmap = r * 0.6 + g * 0.3 - b * 0.2
    heatmap = np.clip(heatmap, 0, 1)

    # Normalize
    if heatmap.max() > 0:
        heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min())

    return heatmap


def create_binary_mask(
    heatmap: np.ndarray,
    threshold_config: Optional[ThresholdConfig] = None,
    postprocess_config: Optional[PostprocessConfig] = None,
) -> Tuple[np.ndarray, Dict]:
    """
    Create binary mask from heatmap using threshold with optional post-processing.

    Args:
        heatmap: CAM heatmap (H, W)
        threshold_config: Threshold configuration (method, value, percentile, etc.)
        postprocess_config: Optional post-processing configuration

    Returns:
        (binary_mask, info_dict) tuple
    """
    # Use defaults if no config provided
    if threshold_config is None:
        threshold_config = ThresholdConfig()

    if postprocess_config is not None:
        # Use the full post-processing pipeline
        mask, info = postprocess_cam_mask(
            heatmap,
            threshold=threshold_config.threshold,
            threshold_method=threshold_config.method,
            percentile=threshold_config.percentile,
            target_coverage=threshold_config.target_coverage,
            coverage_tolerance=threshold_config.coverage_tolerance,
            config=postprocess_config,
        )
        return mask, info
    else:
        # Simple threshold (original behavior)
        mask = (heatmap >= threshold_config.threshold).astype(np.uint8)
        info = {'threshold_used': threshold_config.threshold, 'threshold_method': threshold_config.method}
        return mask, info


def find_connected_components(binary_mask: np.ndarray) -> Tuple[np.ndarray, int]:
    """
    Find connected components in binary mask.

    Returns:
        labeled: Array with component labels
        num_components: Number of components found
    """
    labeled, num_components = ndimage.label(binary_mask)
    return labeled, num_components


def get_bounding_boxes(labeled: np.ndarray, num_components: int) -> List[Tuple[int, int, int, int]]:
    """
    Get bounding boxes for each connected component.

    Returns:
        List of (x, y, width, height) tuples
    """
    boxes = []
    for i in range(1, num_components + 1):
        component_mask = labeled == i
        rows = np.any(component_mask, axis=1)
        cols = np.any(component_mask, axis=0)

        if rows.any() and cols.any():
            y_min, y_max = np.where(rows)[0][[0, -1]]
            x_min, x_max = np.where(cols)[0][[0, -1]]
            boxes.append((x_min, y_min, x_max - x_min + 1, y_max - y_min + 1))

    return boxes


def create_overlay(
    original: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.5,
) -> np.ndarray:
    """Create MRI + heatmap overlay."""
    # Create colormap (jet-like)
    cmap = plt.cm.jet

    # Apply colormap to heatmap
    heatmap_colored = cmap(heatmap)[:, :, :3]  # Remove alpha channel
    heatmap_colored = (heatmap_colored * 255).astype(np.uint8)

    # Convert original to float for blending
    original_float = original.astype(np.float32)
    heatmap_float = heatmap_colored.astype(np.float32)

    # Blend where heatmap has activation
    activation_mask = heatmap[:, :, np.newaxis] > 0.1
    blended = original_float.copy()
    blended = np.where(
        activation_mask,
        original_float * (1 - alpha * heatmap[:, :, np.newaxis]) + heatmap_float * alpha * heatmap[:, :, np.newaxis],
        original_float
    )

    return np.clip(blended, 0, 255).astype(np.uint8)


def resize_to_match(source: np.ndarray, target_shape: Tuple[int, int]) -> np.ndarray:
    """Resize source array to match target shape (height, width)."""
    from skimage.transform import resize
    return resize(source, target_shape, order=1, preserve_range=True)


def create_panel(
    original_path: Path,
    gradcam_path: Path,
    case_info: Dict,
    threshold_config: Optional[ThresholdConfig] = None,
    figsize: Tuple[int, int] = (12, 12),
    postprocess_config: Optional[PostprocessConfig] = None,
) -> plt.Figure:
    """
    Create 4-tile panel for a GradCAM case.

    Tiles:
        1. Original MRI
        2. MRI + CAM overlay
        3. Binary CAM mask
        4. Bounding box overlay / connected components
    """
    # Load images
    original = load_image(original_path)
    gradcam_overlay = load_image(gradcam_path)

    # Resize gradcam overlay to match original if needed
    if gradcam_overlay.shape[:2] != original.shape[:2]:
        gradcam_overlay = resize_to_match(gradcam_overlay, original.shape[:2]).astype(np.uint8)

    # Extract heatmap from overlay
    heatmap = extract_heatmap_from_overlay(gradcam_overlay)

    # Use default threshold config if not provided
    if threshold_config is None:
        threshold_config = ThresholdConfig()

    # Create binary mask (with optional post-processing)
    binary_mask, postprocess_info = create_binary_mask(
        heatmap, threshold_config, postprocess_config
    )

    # Find connected components
    labeled, num_components = find_connected_components(binary_mask)
    boxes = get_bounding_boxes(labeled, num_components)

    # Create figure with 2x2 grid
    fig, axes = plt.subplots(2, 2, figsize=figsize)

    # Extract case metadata
    case_id = case_info.get('id', 'unknown')
    pred_class = case_info.get('class_predicted', 'unknown')
    confidence = case_info.get('confidence', 0)
    metrics = case_info.get('metrics', {})

    # Tile 1: Original MRI
    ax1 = axes[0, 0]
    ax1.imshow(original)
    ax1.set_title('Original MRI', fontsize=14, fontweight='bold', pad=10)
    ax1.axis('off')

    # Tile 2: MRI + CAM overlay (use the loaded overlay directly)
    ax2 = axes[0, 1]
    ax2.imshow(gradcam_overlay)
    ax2.set_title('MRI + GradCAM Overlay', fontsize=14, fontweight='bold', pad=10)
    ax2.axis('off')

    # Tile 3: Binary CAM mask
    ax3 = axes[1, 0]
    # Create a visualization with original dimmed + mask highlighted
    mask_viz = original.copy().astype(np.float32) * 0.3  # Dim original
    mask_colored = np.zeros_like(original, dtype=np.float32)
    mask_colored[:, :, 0] = binary_mask * 255  # Red channel for mask
    mask_colored[:, :, 1] = binary_mask * 100  # Some green
    combined = np.clip(mask_viz + mask_colored * 0.7, 0, 255).astype(np.uint8)
    ax3.imshow(combined)

    # Title shows threshold and post-processing info
    thresh_used = postprocess_info.get('threshold_used', threshold_config.threshold)
    if threshold_config.method == 'fixed':
        thresh_str = f't={thresh_used:.2f}'
    elif threshold_config.method == 'percentile':
        thresh_str = f'p{threshold_config.percentile:.0f}→{thresh_used:.2f}'
    elif threshold_config.method == 'target_coverage':
        thresh_str = f'cov{threshold_config.target_coverage*100:.0f}%→{thresh_used:.2f}'
    else:
        thresh_str = f'{threshold_config.method}→{thresh_used:.2f}'

    if postprocess_config is not None:
        title_parts = [f'Binary Mask ({thresh_str})']
        if postprocess_config.keep_largest_cc:
            title_parts.append('LCC')
        if postprocess_config.morph_kernel > 0:
            title_parts.append(f'morph={postprocess_config.morph_kernel}')
        title = ' | '.join(title_parts)
    else:
        title = f'Binary Mask ({thresh_str})'
    ax3.set_title(title, fontsize=14, fontweight='bold', pad=10)
    ax3.axis('off')

    # Add mask statistics
    mask_area = binary_mask.sum()
    total_area = binary_mask.size
    coverage = (mask_area / total_area) * 100
    stats_text = f'Coverage: {coverage:.1f}%\nPixels: {mask_area:,}'
    if postprocess_config is not None and 'components_before_largest_cc' in postprocess_info:
        stats_text += f"\nCC before: {postprocess_info['components_before_largest_cc']}"
    ax3.text(
        0.02, 0.98, stats_text,
        transform=ax3.transAxes, fontsize=10, verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8)
    )

    # Tile 4: Bounding boxes + connected components
    ax4 = axes[1, 1]
    ax4.imshow(original)

    # Draw connected components with different colors
    if num_components > 0:
        # Create colored component visualization
        colors = plt.cm.tab10(np.linspace(0, 1, max(num_components, 1)))

        for i, (x, y, w, h) in enumerate(boxes):
            color = colors[i % len(colors)]
            rect = patches.Rectangle(
                (x, y), w, h,
                linewidth=3,
                edgecolor=color,
                facecolor='none',
                linestyle='-'
            )
            ax4.add_patch(rect)

            # Add component label
            ax4.text(
                x + 5, y + 15,
                f'#{i+1}',
                fontsize=11,
                fontweight='bold',
                color='white',
                bbox=dict(boxstyle='round,pad=0.2', facecolor=color, alpha=0.8)
            )

    ax4.set_title(f'Bounding Boxes ({num_components} components)', fontsize=14, fontweight='bold', pad=10)
    ax4.axis('off')

    # Add component info
    if boxes:
        box_info = '\n'.join([f'Box {i+1}: {w}x{h}px' for i, (x, y, w, h) in enumerate(boxes[:5])])
        if len(boxes) > 5:
            box_info += f'\n... +{len(boxes)-5} more'
    else:
        box_info = 'No regions detected'

    ax4.text(
        0.02, 0.98, box_info,
        transform=ax4.transAxes, fontsize=10, verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8)
    )

    # Overall title with case info
    suptitle = f'{pred_class.upper()} | {case_id} | Confidence: {confidence*100:.1f}%'
    if metrics:
        coverage_pct = metrics.get('coverage_percent', 0)
        peakiness = metrics.get('peakiness', 0)
        suptitle += f' | Coverage: {coverage_pct:.1f}% | Peakiness: {peakiness:.2f}'

    fig.suptitle(suptitle, fontsize=16, fontweight='bold', y=1.02)

    plt.tight_layout()

    return fig


def export_panel(
    case_info: Dict,
    category: str,
    output_dir: Path,
    threshold_config: Optional[ThresholdConfig] = None,
    root: Path = ROOT,
    postprocess_config: Optional[PostprocessConfig] = None,
) -> Optional[Path]:
    """
    Export panel PNG for a single case.

    Returns:
        Output path if successful, None otherwise
    """
    case_id = case_info.get('id', 'unknown')

    # Skip placeholder entries
    if 'placeholder' in case_id or case_info.get('before_path') is None and 'before_path' in case_info:
        print(f"  Skipping placeholder: {case_id}")
        return None

    # Get image paths
    original_path = case_info.get('image_path')
    gradcam_path = case_info.get('gradcam_path')

    if not original_path or not gradcam_path:
        print(f"  Missing paths for {case_id}")
        return None

    original_path = root / original_path
    gradcam_path = root / gradcam_path

    if not original_path.exists():
        print(f"  Original image not found: {original_path}")
        return None

    if not gradcam_path.exists():
        print(f"  GradCAM image not found: {gradcam_path}")
        return None

    # Get predicted class
    pred_class = case_info.get('class_predicted', 'unknown')

    # Create output filename
    output_filename = f"{category}_{pred_class}_{case_id}_panel.png"
    output_path = output_dir / output_filename

    try:
        # Create panel
        fig = create_panel(
            original_path=original_path,
            gradcam_path=gradcam_path,
            case_info=case_info,
            threshold_config=threshold_config,
            postprocess_config=postprocess_config,
        )

        # Save
        output_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
        plt.close(fig)

        print(f"  Saved: {output_path.name}")
        return output_path

    except Exception as e:
        print(f"  Error processing {case_id}: {e}")
        import traceback
        traceback.print_exc()
        return None


def main():
    parser = argparse.ArgumentParser(
        description='Export GradCAM panel images for demo cases'
    )
    parser.add_argument(
        '--cases-file',
        type=Path,
        default=ROOT / 'demo_assets' / 'gradcam_cases' / 'cases.json',
        help='Path to cases.json manifest'
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=ROOT / 'gradcam',
        help='Output directory for panel images'
    )
    parser.add_argument(
        '--categories',
        nargs='+',
        default=None,
        help='Specific categories to export (default: all)'
    )

    # Add post-processing arguments (includes threshold args)
    parse_postprocess_args(parser)

    args = parser.parse_args()

    # Create configs from args
    threshold_config = threshold_config_from_args(args)
    postprocess_config = config_from_args(args)

    # Load cases
    if not args.cases_file.exists():
        print(f"Cases file not found: {args.cases_file}")
        return 1

    cases = load_cases(args.cases_file)

    print("=" * 70)
    print("GradCAM Panel Export")
    print("=" * 70)
    print(f"Cases file: {args.cases_file}")
    print(f"Output dir: {args.output_dir}")
    print(f"Threshold mode: {threshold_config.method}")
    if threshold_config.method == 'fixed':
        print(f"  - Threshold: {threshold_config.threshold}")
    elif threshold_config.method == 'percentile':
        print(f"  - Percentile: {threshold_config.percentile}")
    elif threshold_config.method == 'target_coverage':
        print(f"  - Target coverage: {threshold_config.target_coverage*100:.1f}%")
        print(f"  - Tolerance: {threshold_config.coverage_tolerance*100:.1f}%")
    print(f"Post-processing:")
    print(f"  - Keep largest CC: {postprocess_config.keep_largest_cc}")
    print(f"  - Morph kernel: {postprocess_config.morph_kernel}")
    print(f"  - Fill holes: {postprocess_config.fill_holes}")
    print(f"  - Min size: {postprocess_config.min_size}")
    print()

    # Get categories to process
    categories = cases.get('categories', {})
    if args.categories:
        categories = {k: v for k, v in categories.items() if k in args.categories}

    # Process each category
    exported = []
    skipped = []

    for category_name, category_data in categories.items():
        samples = category_data.get('samples', [])
        description = category_data.get('description', '')

        print(f"\n{category_name}: {description}")
        print("-" * 50)

        for sample in samples:
            result = export_panel(
                case_info=sample,
                category=category_name,
                output_dir=args.output_dir,
                threshold_config=threshold_config,
                root=ROOT,
                postprocess_config=postprocess_config,
            )

            if result:
                exported.append(result)
            else:
                skipped.append(sample.get('id', 'unknown'))

    # Summary
    print("\n" + "=" * 70)
    print("EXPORT COMPLETE")
    print("=" * 70)
    print(f"Exported: {len(exported)} panels")
    print(f"Skipped: {len(skipped)} cases")
    print(f"Output directory: {args.output_dir}")

    if exported:
        print("\nExported files:")
        for path in exported:
            print(f"  - {path.name}")

    if skipped:
        print("\nSkipped cases:")
        for case_id in skipped:
            print(f"  - {case_id}")

    return 0


if __name__ == '__main__':
    sys.exit(main())
