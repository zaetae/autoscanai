#!/usr/bin/env python3
"""
Debug Depth Map Visualization
=============================

For a given case, generates:
1. Original MRI image
2. Depth map as a heatmap image
3. Overlay of tumor mask contour on depth map
4. Z-center statistics: min/mean/max depth inside mask vs outside mask

Saves outputs to logs/depth_debug/<timestamp>/

Usage:
    python scripts/debug_depth_map.py --case Te-gl_0123
    python scripts/debug_depth_map.py --image /path/to/image.jpg
    python scripts/debug_depth_map.py --case Te-no_0010 --apply-brain-mask
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

import argparse
import json
import numpy as np
from PIL import Image
from datetime import datetime
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import matplotlib.cm as cm

CLASS_NAMES = ['glioma', 'meningioma', 'notumor', 'pituitary']


def find_case_image(case_id: str) -> Path:
    """Find image file for a case ID."""
    test_dir = ROOT / 'data' / 'Testing'

    # Determine category from case_id
    if case_id.startswith('Te-gl') or case_id.startswith('Tr-gl'):
        category = 'glioma'
    elif case_id.startswith('Te-me') or case_id.startswith('Tr-me'):
        category = 'meningioma'
    elif case_id.startswith('Te-no') or case_id.startswith('Tr-no'):
        category = 'notumor'
    elif case_id.startswith('Te-pi') or case_id.startswith('Tr-pi'):
        category = 'pituitary'
    else:
        category = None

    # Search in category folder
    if category:
        cat_dir = test_dir / category
        if cat_dir.exists():
            for ext in ['*.jpg', '*.png', '*.jpeg']:
                for f in cat_dir.glob(ext):
                    if case_id in f.name:
                        return f

    # Search all categories
    for cat_dir in test_dir.iterdir():
        if cat_dir.is_dir():
            for ext in ['*.jpg', '*.png', '*.jpeg']:
                for f in cat_dir.glob(ext):
                    if case_id in f.name:
                        return f

    return None


def compute_depth_statistics(
    depth_map: np.ndarray,
    mask: np.ndarray,
) -> dict:
    """
    Compute depth statistics inside vs outside the mask.

    Args:
        depth_map: Depth values (H, W), range [0, 1]
        mask: Binary mask (H, W)

    Returns:
        dict with statistics for inside/outside regions
    """
    mask_bool = mask > 0

    # Inside mask
    if mask_bool.any():
        depth_inside = depth_map[mask_bool]
        inside_stats = {
            'min': float(depth_inside.min()),
            'max': float(depth_inside.max()),
            'mean': float(depth_inside.mean()),
            'std': float(depth_inside.std()),
            'median': float(np.median(depth_inside)),
            'pixels': int(mask_bool.sum()),
        }
    else:
        inside_stats = {
            'min': 0.0,
            'max': 0.0,
            'mean': 0.0,
            'std': 0.0,
            'median': 0.0,
            'pixels': 0,
        }

    # Outside mask
    outside_mask = ~mask_bool
    if outside_mask.any():
        depth_outside = depth_map[outside_mask]
        outside_stats = {
            'min': float(depth_outside.min()),
            'max': float(depth_outside.max()),
            'mean': float(depth_outside.mean()),
            'std': float(depth_outside.std()),
            'median': float(np.median(depth_outside)),
            'pixels': int(outside_mask.sum()),
        }
    else:
        outside_stats = {
            'min': 0.0,
            'max': 0.0,
            'mean': 0.0,
            'std': 0.0,
            'median': 0.0,
            'pixels': 0,
        }

    # Overall
    overall_stats = {
        'min': float(depth_map.min()),
        'max': float(depth_map.max()),
        'mean': float(depth_map.mean()),
        'std': float(depth_map.std()),
        'median': float(np.median(depth_map)),
    }

    return {
        'inside_mask': inside_stats,
        'outside_mask': outside_stats,
        'overall': overall_stats,
        'z_center_estimate': inside_stats['mean'] if inside_stats['pixels'] > 0 else 0.5,
    }


def create_depth_debug_grid(
    original_img: np.ndarray,
    depth_map: np.ndarray,
    tumor_mask: np.ndarray,
    brain_mask: np.ndarray,
    depth_stats: dict,
    case_id: str,
    pred_class: str,
    confidence: float,
    output_path: Path,
    num_slices: int = 64,
):
    """
    Create 2x3 debug grid showing depth map analysis.

    Layout:
        Row 1: [Original MRI] [Depth Map (colorbar)] [Depth + Brain Contour]
        Row 2: [Depth + Tumor Contour] [Tumor Mask] [Stats Panel]
    """
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # Colormap for depth
    cmap_depth = cm.viridis

    # Row 1, Col 1: Original MRI
    axes[0, 0].imshow(original_img, cmap='gray')
    axes[0, 0].set_title('Original MRI', fontsize=11, fontweight='bold')
    axes[0, 0].axis('off')

    # Row 1, Col 2: Depth Map with colorbar
    im = axes[0, 1].imshow(depth_map, cmap=cmap_depth, vmin=0, vmax=1)
    axes[0, 1].set_title('Depth Map (0=near, 1=far)', fontsize=11, fontweight='bold')
    axes[0, 1].axis('off')
    cbar = plt.colorbar(im, ax=axes[0, 1], fraction=0.046, pad=0.04)
    cbar.set_label('Depth')

    # Row 1, Col 3: Depth Map + Brain Contour
    axes[0, 2].imshow(depth_map, cmap=cmap_depth, vmin=0, vmax=1)
    if brain_mask.sum() > 0:
        axes[0, 2].contour(brain_mask, colors='cyan', linewidths=1.5, levels=[0.5])
    brain_pct = brain_mask.sum() / brain_mask.size * 100
    axes[0, 2].set_title(f'Depth + Brain Mask ({brain_pct:.1f}%)', fontsize=11, fontweight='bold')
    axes[0, 2].axis('off')

    # Row 2, Col 1: Depth Map + Tumor Contour
    axes[1, 0].imshow(depth_map, cmap=cmap_depth, vmin=0, vmax=1)
    if tumor_mask.sum() > 0:
        axes[1, 0].contour(tumor_mask, colors='red', linewidths=2, levels=[0.5])
        # Mark centroid
        y_coords, x_coords = np.where(tumor_mask > 0)
        if len(y_coords) > 0:
            cy, cx = y_coords.mean(), x_coords.mean()
            axes[1, 0].plot(cx, cy, 'r+', markersize=15, markeredgewidth=2)
    tumor_pct = tumor_mask.sum() / tumor_mask.size * 100
    axes[1, 0].set_title(f'Depth + Tumor Mask ({tumor_pct:.1f}%)', fontsize=11, fontweight='bold')
    axes[1, 0].axis('off')

    # Row 2, Col 2: Tumor Mask binary
    axes[1, 1].imshow(tumor_mask, cmap='Reds', vmin=0, vmax=1)
    axes[1, 1].set_title('Tumor Mask (Binary)', fontsize=11, fontweight='bold')
    axes[1, 1].axis('off')

    # Row 2, Col 3: Statistics Panel
    axes[1, 2].axis('off')

    # Build stats text
    inside = depth_stats['inside_mask']
    outside = depth_stats['outside_mask']
    overall = depth_stats['overall']
    z_center = depth_stats['z_center_estimate']

    # Convert z_center to slice index
    z_slice = int(z_center * (num_slices - 1))

    info_text = "Z-CENTER STATISTICS\n" + "=" * 30 + "\n\n"

    info_text += f"Estimated Z-center: {z_center:.4f}\n"
    info_text += f"  → Slice {z_slice} / {num_slices}\n\n"

    info_text += "INSIDE TUMOR MASK:\n"
    info_text += f"  Min depth:  {inside['min']:.4f}\n"
    info_text += f"  Max depth:  {inside['max']:.4f}\n"
    info_text += f"  Mean depth: {inside['mean']:.4f}\n"
    info_text += f"  Std:        {inside['std']:.4f}\n"
    info_text += f"  Pixels:     {inside['pixels']:,}\n\n"

    info_text += "OUTSIDE TUMOR MASK:\n"
    info_text += f"  Min depth:  {outside['min']:.4f}\n"
    info_text += f"  Max depth:  {outside['max']:.4f}\n"
    info_text += f"  Mean depth: {outside['mean']:.4f}\n"
    info_text += f"  Std:        {outside['std']:.4f}\n"
    info_text += f"  Pixels:     {outside['pixels']:,}\n\n"

    # Depth difference
    if inside['pixels'] > 0:
        depth_diff = inside['mean'] - outside['mean']
        info_text += "=" * 30 + "\n"
        info_text += f"Depth difference: {depth_diff:+.4f}\n"
        if depth_diff > 0:
            info_text += "(Tumor is DEEPER than surroundings)\n"
        elif depth_diff < 0:
            info_text += "(Tumor is SHALLOWER than surroundings)\n"
        else:
            info_text += "(Tumor at same depth as surroundings)\n"

    # Color based on whether tumor depth is reasonable
    if inside['pixels'] > 0 and 0.2 < z_center < 0.8:
        box_color = 'lightgreen'
    elif inside['pixels'] > 0:
        box_color = 'lightyellow'
    else:
        box_color = 'lightgray'

    axes[1, 2].text(0.05, 0.95, info_text, transform=axes[1, 2].transAxes,
                    fontsize=9, verticalalignment='top', fontfamily='monospace',
                    bbox=dict(boxstyle='round', facecolor=box_color, alpha=0.8))

    # Overall title
    fig.suptitle(
        f'{case_id}\n'
        f'Pred: {pred_class} ({confidence*100:.1f}%) | Z-center: {z_center:.3f} (slice {z_slice}/{num_slices})',
        fontsize=12, fontweight='bold', y=0.98
    )

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(output_path, dpi=120, bbox_inches='tight', facecolor='white')
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description='Debug depth map visualization for a case'
    )
    parser.add_argument(
        '--case', '-c',
        type=str,
        default=None,
        help='Case ID to analyze (e.g., Te-gl_0123)'
    )
    parser.add_argument(
        '--image', '-i',
        type=Path,
        default=None,
        help='Direct path to image (overrides --case)'
    )
    parser.add_argument(
        '--backbone',
        type=str,
        default='resnet18',
        choices=['resnet18', 'resnet50'],
        help='Model backbone for GradCAM'
    )
    parser.add_argument(
        '--threshold-method',
        type=str,
        default='percentile',
        choices=['otsu', 'percentile', 'fixed'],
        help='Threshold method for tumor mask'
    )
    parser.add_argument(
        '--percentile',
        type=int,
        default=88,
        help='Percentile for threshold (default: 88)'
    )
    parser.add_argument(
        '--apply-brain-mask',
        action='store_true',
        help='Apply brain mask to filter skull/background from tumor mask'
    )
    parser.add_argument(
        '--num-slices',
        type=int,
        default=64,
        help='Number of slices in 3D volume (for Z-index calculation)'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cpu',
        choices=['cpu', 'cuda'],
        help='Device to use'
    )

    args = parser.parse_args()

    if args.case is None and args.image is None:
        parser.error("Either --case or --image must be specified")

    # Create output directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = ROOT / 'logs' / 'depth_debug' / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("Depth Map Debug")
    print("=" * 70)
    print(f"Output directory: {output_dir}")

    # Find image
    if args.image:
        image_path = args.image
        case_id = image_path.stem
    else:
        case_id = args.case
        image_path = find_case_image(case_id)

    if image_path is None or not image_path.exists():
        print(f"Error: Could not find image for case '{case_id}'")
        return 1

    print(f"Case: {case_id}")
    print(f"Image: {image_path}")
    print(f"Device: {args.device}")
    print()

    # Import modules
    print("Loading modules...")
    from tumor_mask_from_gradcam import GradCAMTumorMask
    from brain_3d_reconstructor import Brain3DReconstructor
    import torch

    # Initialize models
    print("Initializing models...")
    masker = GradCAMTumorMask(backbone=args.backbone, device=args.device)
    reconstructor = Brain3DReconstructor(device=args.device)

    # Load and preprocess image
    print("\nLoading image...")
    original_img = np.array(Image.open(image_path).convert('L'))
    print(f"  Original shape: {original_img.shape}")

    # Generate depth map
    print("\nGenerating depth map...")
    img_array, img_tensor = reconstructor.load_and_preprocess_image(str(image_path))
    depth_map = reconstructor.estimate_depth_map(img_tensor, use_heuristic=True)
    print(f"  Depth map shape: {depth_map.shape}")
    print(f"  Depth range: [{depth_map.min():.4f}, {depth_map.max():.4f}]")

    # Generate GradCAM and tumor mask
    print("\nGenerating GradCAM and tumor mask...")
    heatmap, cam_status = masker.generate_gradcam(image_path, debug=False)

    if cam_status['status'] != 'ok':
        print(f"  Error: GradCAM failed - {cam_status.get('error', 'unknown')}")
        return 1

    pred_class_idx = cam_status['pred_class']
    pred_class = CLASS_NAMES[pred_class_idx]
    confidence = cam_status['confidence']
    print(f"  Prediction: {pred_class} ({confidence*100:.1f}%)")

    # Generate tumor mask
    tumor_mask = masker.heatmap_to_mask(
        heatmap,
        threshold_method=args.threshold_method,
        percentile=args.percentile,
        apply_brain_mask=args.apply_brain_mask,
        image_path=image_path,
    )
    print(f"  Tumor mask: {tumor_mask.sum():,} pixels ({tumor_mask.sum()/tumor_mask.size*100:.2f}%)")

    # Generate brain mask
    print("\nGenerating brain mask...")
    # Resize original to match heatmap if needed
    if original_img.shape != heatmap.shape:
        from skimage.transform import resize
        original_resized = resize(original_img, heatmap.shape, preserve_range=True).astype(np.uint8)
    else:
        original_resized = original_img
    brain_mask = masker.create_brain_mask(original_resized)
    print(f"  Brain mask: {brain_mask.sum():,} pixels ({brain_mask.sum()/brain_mask.size*100:.2f}%)")

    # Resize depth map to match mask dimensions
    if depth_map.shape != tumor_mask.shape:
        from skimage.transform import resize
        depth_map_resized = resize(depth_map, tumor_mask.shape, preserve_range=True).astype(np.float32)
    else:
        depth_map_resized = depth_map

    # Compute depth statistics
    print("\nComputing depth statistics...")
    depth_stats = compute_depth_statistics(depth_map_resized, tumor_mask)

    # Print statistics
    inside = depth_stats['inside_mask']
    outside = depth_stats['outside_mask']
    z_center = depth_stats['z_center_estimate']
    z_slice = int(z_center * (args.num_slices - 1))

    print("\n" + "=" * 50)
    print("Z-CENTER STATISTICS")
    print("=" * 50)
    print(f"\nEstimated Z-center: {z_center:.4f}")
    print(f"  → Slice {z_slice} / {args.num_slices}")

    print(f"\nINSIDE TUMOR MASK ({inside['pixels']:,} pixels):")
    print(f"  Min depth:  {inside['min']:.4f}")
    print(f"  Max depth:  {inside['max']:.4f}")
    print(f"  Mean depth: {inside['mean']:.4f}")
    print(f"  Std:        {inside['std']:.4f}")

    print(f"\nOUTSIDE TUMOR MASK ({outside['pixels']:,} pixels):")
    print(f"  Min depth:  {outside['min']:.4f}")
    print(f"  Max depth:  {outside['max']:.4f}")
    print(f"  Mean depth: {outside['mean']:.4f}")
    print(f"  Std:        {outside['std']:.4f}")

    if inside['pixels'] > 0:
        depth_diff = inside['mean'] - outside['mean']
        print(f"\nDepth difference (inside - outside): {depth_diff:+.4f}")
        if depth_diff > 0:
            print("  → Tumor is DEEPER than surroundings")
        elif depth_diff < 0:
            print("  → Tumor is SHALLOWER than surroundings")

    # Save outputs
    print("\n" + "=" * 50)
    print("Saving outputs...")

    # 1. Save original MRI
    original_path = output_dir / f'{case_id}_original.png'
    Image.fromarray(original_resized).save(original_path)
    print(f"  Original MRI: {original_path.name}")

    # 2. Save depth map as image
    depth_img = (depth_map_resized * 255).astype(np.uint8)
    depth_path = output_dir / f'{case_id}_depth_map.png'
    Image.fromarray(depth_img).save(depth_path)
    print(f"  Depth map: {depth_path.name}")

    # 3. Save depth map as colormap
    fig, ax = plt.subplots(figsize=(8, 8))
    im = ax.imshow(depth_map_resized, cmap='viridis', vmin=0, vmax=1)
    ax.axis('off')
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='Depth')
    depth_color_path = output_dir / f'{case_id}_depth_colormap.png'
    plt.savefig(depth_color_path, dpi=120, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Depth colormap: {depth_color_path.name}")

    # 4. Save tumor mask
    tumor_img = (tumor_mask * 255).astype(np.uint8)
    tumor_path = output_dir / f'{case_id}_tumor_mask.png'
    Image.fromarray(tumor_img).save(tumor_path)
    print(f"  Tumor mask: {tumor_path.name}")

    # 5. Create and save depth + tumor contour overlay
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(depth_map_resized, cmap='viridis', vmin=0, vmax=1)
    if tumor_mask.sum() > 0:
        ax.contour(tumor_mask, colors='red', linewidths=2, levels=[0.5])
    ax.axis('off')
    ax.set_title(f'{case_id} - Depth Map with Tumor Contour\nZ-center: {z_center:.3f} (slice {z_slice})')
    overlay_path = output_dir / f'{case_id}_depth_tumor_overlay.png'
    plt.savefig(overlay_path, dpi=120, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Depth + tumor overlay: {overlay_path.name}")

    # 6. Create full debug grid
    grid_path = output_dir / f'{case_id}_debug_grid.png'
    create_depth_debug_grid(
        original_img=original_resized,
        depth_map=depth_map_resized,
        tumor_mask=tumor_mask,
        brain_mask=brain_mask,
        depth_stats=depth_stats,
        case_id=case_id,
        pred_class=pred_class,
        confidence=confidence,
        output_path=grid_path,
        num_slices=args.num_slices,
    )
    print(f"  Debug grid: {grid_path.name}")

    # 7. Save statistics JSON
    stats_json = {
        'case_id': case_id,
        'image_path': str(image_path),
        'timestamp': timestamp,
        'config': {
            'backbone': args.backbone,
            'threshold_method': args.threshold_method,
            'percentile': args.percentile,
            'apply_brain_mask': args.apply_brain_mask,
            'num_slices': args.num_slices,
            'device': args.device,
        },
        'prediction': {
            'class': pred_class,
            'class_idx': pred_class_idx,
            'confidence': float(confidence),
        },
        'depth_statistics': depth_stats,
        'z_slice_estimate': z_slice,
        'outputs': {
            'original': str(original_path),
            'depth_map': str(depth_path),
            'depth_colormap': str(depth_color_path),
            'tumor_mask': str(tumor_path),
            'overlay': str(overlay_path),
            'debug_grid': str(grid_path),
        }
    }

    stats_path = output_dir / 'stats.json'
    with open(stats_path, 'w') as f:
        json.dump(stats_json, f, indent=2)
    print(f"  Statistics: {stats_path.name}")

    print(f"\n✓ Done! View results at: {output_dir}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
