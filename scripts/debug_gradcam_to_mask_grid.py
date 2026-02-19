#!/usr/bin/env python3
"""
Debug GradCAM to Mask Pipeline
==============================

Samples test images (balanced across classes) and generates diagnostic grids.

Standard mode (2x2 grid):
1. Original MRI
2. GradCAM heatmap
3. Binary tumor mask
4. Overlay (MRI + mask contour)

Comparison mode (2x3 grid) - compares threshold methods side-by-side:
1. Original MRI | GradCAM heatmap
2. Otsu mask    | Percentile mask    | Fixed mask

Also logs mask statistics: area %, largest CC %, threshold used.

Usage:
    python scripts/debug_gradcam_to_mask_grid.py
    python scripts/debug_gradcam_to_mask_grid.py --n-samples 30
    python scripts/debug_gradcam_to_mask_grid.py --backbone resnet50
    python scripts/debug_gradcam_to_mask_grid.py --compare  # Compare threshold methods
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

import argparse
import json
import random
import logging
from datetime import datetime
from typing import List, Dict, Tuple, Optional

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from skimage import filters
from skimage.measure import label
from scipy.ndimage import binary_fill_holes

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)


CLASS_NAMES = ['glioma', 'meningioma', 'notumor', 'pituitary']
CLASS_PREFIXES = {
    'glioma': ['Te-gl', 'Tr-gl'],
    'meningioma': ['Te-me', 'Tr-me'],
    'notumor': ['Te-no', 'Tr-no'],
    'pituitary': ['Te-pi', 'Tr-pi'],
}


def sample_images_balanced(
    data_dir: Path,
    n_samples: int = 20,
    seed: int = 42
) -> List[Tuple[Path, str]]:
    """
    Sample images balanced across classes.

    Args:
        data_dir: Path to Testing directory
        n_samples: Total number of samples
        seed: Random seed for reproducibility

    Returns:
        List of (image_path, class_name) tuples
    """
    random.seed(seed)
    samples = []

    # Calculate samples per class
    n_per_class = n_samples // len(CLASS_NAMES)
    remainder = n_samples % len(CLASS_NAMES)

    for i, cls_name in enumerate(CLASS_NAMES):
        cls_dir = data_dir / cls_name
        if not cls_dir.exists():
            logger.warning(f"Class directory not found: {cls_dir}")
            continue

        # Get all images in class
        images = list(cls_dir.glob('*.jpg')) + list(cls_dir.glob('*.png'))
        if not images:
            logger.warning(f"No images found in {cls_dir}")
            continue

        # Determine how many to sample from this class
        n_cls = n_per_class + (1 if i < remainder else 0)
        n_cls = min(n_cls, len(images))

        # Random sample
        selected = random.sample(images, n_cls)
        for img_path in selected:
            samples.append((img_path, cls_name))

    # Shuffle final list
    random.shuffle(samples)

    return samples


def compute_mask_stats(
    mask: np.ndarray,
    heatmap: np.ndarray,
    threshold_method: str = 'otsu',
    percentile: int = 88,
    fixed_threshold: float = 0.5,
) -> Dict:
    """
    Compute mask statistics.

    Args:
        mask: Binary mask (H, W)
        heatmap: GradCAM heatmap (H, W)
        threshold_method: Method used for thresholding
        percentile: Percentile value (for percentile method)
        fixed_threshold: Fixed threshold value (for fixed method)

    Returns:
        Dict with statistics
    """
    total_pixels = mask.size
    mask_pixels = mask.sum()
    mask_area_pct = (mask_pixels / total_pixels) * 100

    # Compute threshold used based on method
    if threshold_method == 'otsu':
        nonzero = heatmap[heatmap > 0]
        if len(nonzero) > 0:
            threshold = filters.threshold_otsu(nonzero)
        else:
            threshold = 0.0
    elif threshold_method == 'percentile':
        threshold = np.percentile(heatmap, percentile)
    elif threshold_method == 'fixed':
        threshold = fixed_threshold
    else:
        threshold = 0.0

    # Largest connected component
    labeled = label(mask)
    if labeled.max() > 0:
        component_sizes = np.bincount(labeled.flat)[1:]  # Skip background
        if len(component_sizes) > 0:
            largest_cc_size = component_sizes.max()
            largest_cc_pct = (largest_cc_size / total_pixels) * 100
            n_components = len(component_sizes)
        else:
            largest_cc_pct = 0.0
            n_components = 0
    else:
        largest_cc_pct = 0.0
        n_components = 0

    return {
        'mask_area_pct': mask_area_pct,
        'largest_cc_pct': largest_cc_pct,
        'threshold': threshold,
        'n_components': n_components,
        'mask_pixels': int(mask_pixels),
        'total_pixels': int(total_pixels),
    }


def create_diagnostic_grid(
    image_path: Path,
    original_img: np.ndarray,
    heatmap: np.ndarray,
    mask: np.ndarray,
    stats: Dict,
    class_name: str,
    predicted_class: str,
    confidence: float,
    output_path: Path,
):
    """
    Create 2x2 diagnostic grid.

    Layout:
        [Original MRI]      [GradCAM Heatmap]
        [Binary Mask]       [Overlay (contour)]
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))

    # 1. Original MRI (top-left)
    axes[0, 0].imshow(original_img, cmap='gray')
    axes[0, 0].set_title('Original MRI', fontsize=12, fontweight='bold')
    axes[0, 0].axis('off')

    # 2. GradCAM Heatmap (top-right)
    axes[0, 1].imshow(original_img, cmap='gray')
    im = axes[0, 1].imshow(heatmap, cmap='jet', alpha=0.5, vmin=0, vmax=1)
    axes[0, 1].set_title('GradCAM Heatmap', fontsize=12, fontweight='bold')
    axes[0, 1].axis('off')
    # Add colorbar
    cbar = plt.colorbar(im, ax=axes[0, 1], fraction=0.046, pad=0.04)
    cbar.set_label('Attention', fontsize=10)

    # 3. Binary Mask (bottom-left)
    axes[1, 0].imshow(mask, cmap='Reds', vmin=0, vmax=1)
    axes[1, 0].set_title(f'Binary Mask (area={stats["mask_area_pct"]:.2f}%)',
                         fontsize=12, fontweight='bold')
    axes[1, 0].axis('off')

    # 4. Overlay with contour (bottom-right)
    axes[1, 1].imshow(original_img, cmap='gray')
    if mask.sum() > 0:
        # Draw contour
        axes[1, 1].contour(mask, colors='lime', linewidths=2, levels=[0.5])
        # Also show filled mask with low alpha
        mask_rgba = np.zeros((*mask.shape, 4))
        mask_rgba[mask > 0] = [1, 0, 0, 0.3]  # Red with alpha
        axes[1, 1].imshow(mask_rgba)
    axes[1, 1].set_title(f'Overlay (CC={stats["largest_cc_pct"]:.2f}%)',
                         fontsize=12, fontweight='bold')
    axes[1, 1].axis('off')

    # Add overall title with case info
    match_symbol = '✓' if class_name == predicted_class else '✗'
    fig.suptitle(
        f'{image_path.name}\n'
        f'GT: {class_name} | Pred: {predicted_class} ({confidence*100:.1f}%) {match_symbol}\n'
        f'Threshold: {stats["threshold"]:.4f} (otsu) | Components: {stats["n_components"]}',
        fontsize=11, fontweight='bold', y=0.98
    )

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(output_path, dpi=120, bbox_inches='tight', facecolor='white')
    plt.close()


def create_comparison_grid(
    image_path: Path,
    original_img: np.ndarray,
    heatmap: np.ndarray,
    masks: Dict[str, np.ndarray],
    stats: Dict[str, Dict],
    class_name: str,
    predicted_class: str,
    confidence: float,
    output_path: Path,
):
    """
    Create comparison grid showing different threshold methods side-by-side.

    Layout (2 rows x 3 cols):
        Row 1: [Original MRI] [GradCAM Heatmap] [Empty/Info]
        Row 2: [Otsu Mask]    [Percentile Mask] [Fixed Mask]
    """
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # Row 1: Original and Heatmap
    # 1. Original MRI
    axes[0, 0].imshow(original_img, cmap='gray')
    axes[0, 0].set_title('Original MRI', fontsize=11, fontweight='bold')
    axes[0, 0].axis('off')

    # 2. GradCAM Heatmap
    axes[0, 1].imshow(original_img, cmap='gray')
    im = axes[0, 1].imshow(heatmap, cmap='jet', alpha=0.5, vmin=0, vmax=1)
    axes[0, 1].set_title('GradCAM Heatmap', fontsize=11, fontweight='bold')
    axes[0, 1].axis('off')
    plt.colorbar(im, ax=axes[0, 1], fraction=0.046, pad=0.04)

    # 3. Info panel (stats comparison)
    axes[0, 2].axis('off')
    info_text = "COMPARISON STATS\n" + "=" * 20 + "\n\n"
    for method, s in stats.items():
        info_text += f"{method.upper()}:\n"
        info_text += f"  Area: {s['mask_area_pct']:.2f}%\n"
        info_text += f"  CC: {s['largest_cc_pct']:.2f}%\n"
        info_text += f"  Thr: {s['threshold']:.4f}\n\n"
    axes[0, 2].text(0.1, 0.9, info_text, transform=axes[0, 2].transAxes,
                    fontsize=10, verticalalignment='top', fontfamily='monospace',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    # Row 2: Masks with contours
    method_order = ['otsu', 'percentile', 'fixed']
    colors = {'otsu': 'cyan', 'percentile': 'lime', 'fixed': 'magenta'}

    for col, method in enumerate(method_order):
        if method in masks:
            mask = masks[method]
            s = stats[method]

            # Show original with mask overlay
            axes[1, col].imshow(original_img, cmap='gray')
            if mask.sum() > 0:
                axes[1, col].contour(mask, colors=colors[method], linewidths=2, levels=[0.5])
                # Filled overlay
                mask_rgba = np.zeros((*mask.shape, 4))
                mask_rgba[mask > 0] = [*plt.cm.colors.to_rgb(colors[method]), 0.3]
                axes[1, col].imshow(mask_rgba)

            title = f'{method.upper()}\n'
            title += f'area={s["mask_area_pct"]:.1f}% | thr={s["threshold"]:.3f}'
            axes[1, col].set_title(title, fontsize=10, fontweight='bold')
        else:
            axes[1, col].text(0.5, 0.5, f'{method}\nN/A',
                             ha='center', va='center', fontsize=12)
        axes[1, col].axis('off')

    # Overall title
    match_symbol = '✓' if class_name == predicted_class else '✗'
    fig.suptitle(
        f'{image_path.name}\n'
        f'GT: {class_name} | Pred: {predicted_class} ({confidence*100:.1f}%) {match_symbol}',
        fontsize=12, fontweight='bold', y=0.98
    )

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(output_path, dpi=120, bbox_inches='tight', facecolor='white')
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description='Debug GradCAM to Mask pipeline with diagnostic grids'
    )
    parser.add_argument(
        '--n-samples', '-n',
        type=int,
        default=20,
        help='Number of samples (balanced across classes)'
    )
    parser.add_argument(
        '--backbone', '-b',
        type=str,
        default='resnet18',
        choices=['resnet18', 'resnet50'],
        help='Model backbone to use'
    )
    parser.add_argument(
        '--threshold-method',
        type=str,
        default='otsu',
        choices=['otsu', 'percentile', 'fixed'],
        help='Threshold method for mask (ignored if --compare is set)'
    )
    parser.add_argument(
        '--percentile',
        type=int,
        default=88,
        help='Percentile for threshold (default: 88 = top 12%%)'
    )
    parser.add_argument(
        '--fixed-threshold',
        type=float,
        default=0.5,
        help='Fixed threshold value (default: 0.5)'
    )
    parser.add_argument(
        '--compare',
        action='store_true',
        help='Compare otsu vs percentile vs fixed threshold methods side-by-side'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for sampling'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cpu',
        choices=['cpu', 'cuda', 'mps'],
        help='Device to use'
    )

    args = parser.parse_args()

    # Create output directory with timestamp
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = ROOT / 'logs' / 'gradcam_mask_debug' / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("GradCAM to Mask Debug Grid Generator")
    print("=" * 70)
    print(f"Output directory: {output_dir}")
    print(f"Samples: {args.n_samples}")
    print(f"Backbone: {args.backbone}")
    if args.compare:
        print(f"Mode: COMPARISON (otsu vs percentile vs fixed)")
        print(f"  Percentile: {args.percentile}")
        print(f"  Fixed threshold: {args.fixed_threshold}")
    else:
        print(f"Threshold: {args.threshold_method}")
    print(f"Device: {args.device}")
    print()

    # Import here to avoid slow startup if just checking help
    from tumor_mask_from_gradcam import GradCAMTumorMask

    # Initialize model
    print("Loading model...")
    masker = GradCAMTumorMask(
        device=args.device,
        backbone=args.backbone,
    )
    print(f"  Model: {args.backbone}")
    print(f"  Target layer: {masker._target_layer_name}")
    print()

    # Sample images
    data_dir = ROOT / 'data' / 'Testing'
    if not data_dir.exists():
        print(f"Error: Test data not found at {data_dir}")
        return 1

    print("Sampling images...")
    samples = sample_images_balanced(data_dir, args.n_samples, args.seed)
    print(f"  Sampled {len(samples)} images")

    # Count per class
    class_counts = {}
    for _, cls in samples:
        class_counts[cls] = class_counts.get(cls, 0) + 1
    for cls, cnt in sorted(class_counts.items()):
        print(f"    {cls}: {cnt}")
    print()

    # Process each image
    results = []
    print("Processing images...")
    print("-" * 70)

    for i, (img_path, gt_class) in enumerate(samples):
        print(f"[{i+1}/{len(samples)}] {img_path.name} (GT: {gt_class})")

        try:
            # Generate GradCAM
            heatmap, cam_status = masker.generate_gradcam(img_path, debug=False)

            if cam_status['status'] != 'ok':
                print(f"  ✗ CAM failed: {cam_status.get('error', 'unknown')}")
                results.append({
                    'image': img_path.name,
                    'gt_class': gt_class,
                    'status': 'failed',
                    'error': cam_status.get('error', 'unknown'),
                })
                continue

            # Load original image
            original_img = np.array(Image.open(img_path).convert('L'))

            # Get prediction info
            pred_class_idx = cam_status['pred_class']
            pred_class = ['glioma', 'meningioma', 'pituitary', 'notumor'][pred_class_idx]
            confidence = cam_status['confidence']

            if args.compare:
                # === COMPARISON MODE: Generate masks with all threshold methods ===
                masks = {}
                all_stats = {}

                for method in ['otsu', 'percentile', 'fixed']:
                    mask = masker.heatmap_to_mask(
                        heatmap,
                        threshold_method=method,
                        percentile=args.percentile,
                        fixed_threshold=args.fixed_threshold,
                    )
                    masks[method] = mask
                    all_stats[method] = compute_mask_stats(
                        mask, heatmap, method,
                        percentile=args.percentile,
                        fixed_threshold=args.fixed_threshold,
                    )

                # Create comparison grid
                grid_path = output_dir / f'{i+1:02d}_{img_path.stem}_compare.png'
                create_comparison_grid(
                    image_path=img_path,
                    original_img=original_img,
                    heatmap=heatmap,
                    masks=masks,
                    stats=all_stats,
                    class_name=gt_class,
                    predicted_class=pred_class,
                    confidence=confidence,
                    output_path=grid_path,
                )

                # Log comparison stats
                match = '✓' if gt_class == pred_class else '✗'
                print(f"  {match} Pred: {pred_class} ({confidence*100:.1f}%)")
                for method in ['otsu', 'percentile', 'fixed']:
                    s = all_stats[method]
                    print(f"    {method:10s}: area={s['mask_area_pct']:5.2f}% | "
                          f"CC={s['largest_cc_pct']:5.2f}% | thr={s['threshold']:.4f}")
                print(f"    Saved: {grid_path.name}")

                # Use percentile stats for the result (primary method)
                stats = all_stats['percentile']
                results.append({
                    'image': img_path.name,
                    'image_path': str(img_path),
                    'gt_class': gt_class,
                    'pred_class': pred_class,
                    'confidence': float(confidence),
                    'correct': gt_class == pred_class,
                    'status': 'ok',
                    'comparison': {
                        method: {
                            'mask_area_pct': float(all_stats[method]['mask_area_pct']),
                            'largest_cc_pct': float(all_stats[method]['largest_cc_pct']),
                            'threshold': float(all_stats[method]['threshold']),
                        }
                        for method in ['otsu', 'percentile', 'fixed']
                    },
                    'grid_path': str(grid_path),
                })

            else:
                # === STANDARD MODE: Single threshold method ===
                mask = masker.heatmap_to_mask(
                    heatmap,
                    threshold_method=args.threshold_method,
                    percentile=args.percentile,
                    fixed_threshold=args.fixed_threshold,
                )

                # Compute stats
                stats = compute_mask_stats(
                    mask, heatmap, args.threshold_method,
                    percentile=args.percentile,
                    fixed_threshold=args.fixed_threshold,
                )

                # Create diagnostic grid
                grid_path = output_dir / f'{i+1:02d}_{img_path.stem}.png'
                create_diagnostic_grid(
                    image_path=img_path,
                    original_img=original_img,
                    heatmap=heatmap,
                    mask=mask,
                    stats=stats,
                    class_name=gt_class,
                    predicted_class=pred_class,
                    confidence=confidence,
                    output_path=grid_path,
                )

                # Log stats
                match = '✓' if gt_class == pred_class else '✗'
                print(f"  {match} Pred: {pred_class} ({confidence*100:.1f}%)")
                print(f"    Mask area: {stats['mask_area_pct']:.2f}%")
                print(f"    Largest CC: {stats['largest_cc_pct']:.2f}%")
                print(f"    Threshold: {stats['threshold']:.4f}")
                print(f"    Saved: {grid_path.name}")

                results.append({
                    'image': img_path.name,
                    'image_path': str(img_path),
                    'gt_class': gt_class,
                    'pred_class': pred_class,
                    'confidence': float(confidence),
                    'correct': gt_class == pred_class,
                    'status': 'ok',
                    'mask_area_pct': float(stats['mask_area_pct']),
                    'largest_cc_pct': float(stats['largest_cc_pct']),
                    'threshold': float(stats['threshold']),
                    'n_components': stats['n_components'],
                    'grid_path': str(grid_path),
                })

        except Exception as e:
            print(f"  ✗ Error: {e}")
            results.append({
                'image': img_path.name,
                'gt_class': gt_class,
                'status': 'error',
                'error': str(e),
            })

    print("-" * 70)
    print()

    # Summary statistics
    successful = [r for r in results if r['status'] == 'ok']
    correct = [r for r in successful if r.get('correct', False)]

    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Total samples: {len(samples)}")
    print(f"Successful: {len(successful)}")
    print(f"Failed: {len(results) - len(successful)}")
    print(f"Accuracy: {len(correct)}/{len(successful)} ({len(correct)/len(successful)*100:.1f}%)" if successful else "N/A")
    print()

    if successful:
        if args.compare:
            # Comparison mode: show stats for each method
            print("Mask Statistics by Method (averages):")
            for method in ['otsu', 'percentile', 'fixed']:
                areas = [r['comparison'][method]['mask_area_pct'] for r in successful if 'comparison' in r]
                thresholds = [r['comparison'][method]['threshold'] for r in successful if 'comparison' in r]
                if areas:
                    print(f"  {method.upper()}:")
                    print(f"    Avg mask area: {np.mean(areas):.2f}%")
                    print(f"    Avg threshold: {np.mean(thresholds):.4f}")
            print()

            # Per-class breakdown (use percentile as primary)
            print("Per-class breakdown (percentile method):")
            for cls in CLASS_NAMES:
                cls_results = [r for r in successful if r['gt_class'] == cls and 'comparison' in r]
                if cls_results:
                    cls_correct = [r for r in cls_results if r.get('correct', False)]
                    cls_mask = np.mean([r['comparison']['percentile']['mask_area_pct'] for r in cls_results])
                    print(f"  {cls}:")
                    print(f"    Accuracy: {len(cls_correct)}/{len(cls_results)} ({len(cls_correct)/len(cls_results)*100:.0f}%)")
                    print(f"    Avg mask area: {cls_mask:.2f}%")
        else:
            # Standard mode
            avg_mask_area = np.mean([r['mask_area_pct'] for r in successful])
            avg_cc_area = np.mean([r['largest_cc_pct'] for r in successful])
            avg_threshold = np.mean([r['threshold'] for r in successful])

            print("Mask Statistics (averages):")
            print(f"  Mask area: {avg_mask_area:.2f}%")
            print(f"  Largest CC: {avg_cc_area:.2f}%")
            print(f"  Threshold: {avg_threshold:.4f}")
            print()

            # Per-class breakdown
            print("Per-class breakdown:")
            for cls in CLASS_NAMES:
                cls_results = [r for r in successful if r['gt_class'] == cls]
                if cls_results:
                    cls_correct = [r for r in cls_results if r.get('correct', False)]
                    cls_mask = np.mean([r['mask_area_pct'] for r in cls_results])
                    print(f"  {cls}:")
                    print(f"    Accuracy: {len(cls_correct)}/{len(cls_results)} ({len(cls_correct)/len(cls_results)*100:.0f}%)")
                    print(f"    Avg mask area: {cls_mask:.2f}%")

    # Save results JSON
    summary = {
        'timestamp': timestamp,
        'config': {
            'n_samples': args.n_samples,
            'backbone': args.backbone,
            'threshold_method': args.threshold_method if not args.compare else 'comparison',
            'percentile': args.percentile,
            'fixed_threshold': args.fixed_threshold,
            'compare_mode': args.compare,
            'seed': args.seed,
            'device': args.device,
        },
        'summary': {
            'total': len(samples),
            'successful': len(successful),
            'failed': len(results) - len(successful),
            'accuracy': len(correct) / len(successful) if successful else 0,
        },
        'results': results,
    }

    # Add method-specific averages
    if successful:
        if args.compare:
            for method in ['otsu', 'percentile', 'fixed']:
                areas = [r['comparison'][method]['mask_area_pct'] for r in successful if 'comparison' in r]
                if areas:
                    summary['summary'][f'avg_{method}_mask_area_pct'] = float(np.mean(areas))
        else:
            summary['summary']['avg_mask_area_pct'] = float(np.mean([r['mask_area_pct'] for r in successful]))
            summary['summary']['avg_largest_cc_pct'] = float(np.mean([r['largest_cc_pct'] for r in successful]))
            summary['summary']['avg_threshold'] = float(np.mean([r['threshold'] for r in successful]))

    summary_path = output_dir / 'summary.json'
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary saved: {summary_path}")

    # Create index HTML for easy browsing
    html_path = output_dir / 'index.html'
    create_index_html(results, output_dir, html_path, summary)
    print(f"HTML index: {html_path}")

    print()
    print("=" * 70)
    print(f"OUTPUT FOLDER: {output_dir}")
    print("=" * 70)

    return 0


def create_index_html(results: List[Dict], output_dir: Path, html_path: Path, summary: Dict):
    """Create HTML index for browsing results."""
    successful = [r for r in results if r['status'] == 'ok']

    html = f'''<!DOCTYPE html>
<html>
<head>
    <title>GradCAM Mask Debug - {summary["timestamp"]}</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 20px; background: #f5f5f5; }}
        h1 {{ color: #333; }}
        .summary {{ background: white; padding: 20px; border-radius: 10px; margin-bottom: 20px; box-shadow: 0 2px 5px rgba(0,0,0,0.1); }}
        .summary h2 {{ margin-top: 0; color: #667eea; }}
        .summary table {{ border-collapse: collapse; }}
        .summary td {{ padding: 5px 15px 5px 0; }}
        .summary td:first-child {{ font-weight: bold; color: #555; }}
        .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(400px, 1fr)); gap: 20px; }}
        .card {{ background: white; border-radius: 10px; overflow: hidden; box-shadow: 0 2px 5px rgba(0,0,0,0.1); }}
        .card img {{ width: 100%; display: block; }}
        .card-info {{ padding: 10px; font-size: 12px; }}
        .card-info .title {{ font-weight: bold; color: #333; margin-bottom: 5px; }}
        .card-info .stats {{ color: #666; }}
        .correct {{ border-left: 4px solid #28a745; }}
        .incorrect {{ border-left: 4px solid #dc3545; }}
        .filter-bar {{ margin-bottom: 20px; }}
        .filter-bar button {{ padding: 8px 16px; margin-right: 10px; border: none; border-radius: 5px; cursor: pointer; background: #667eea; color: white; }}
        .filter-bar button:hover {{ background: #5a6fd6; }}
        .filter-bar button.active {{ background: #333; }}
    </style>
</head>
<body>
    <h1>GradCAM to Mask Debug Grid</h1>

    <div class="summary">
        <h2>Summary</h2>
        <table>
            <tr><td>Timestamp:</td><td>{summary["timestamp"]}</td></tr>
            <tr><td>Backbone:</td><td>{summary["config"]["backbone"]}</td></tr>
            <tr><td>Mode:</td><td>{summary["config"]["threshold_method"]}</td></tr>
            <tr><td>Samples:</td><td>{summary["summary"]["total"]} ({summary["summary"]["successful"]} successful)</td></tr>
            <tr><td>Accuracy:</td><td>{summary["summary"]["accuracy"]*100:.1f}%</td></tr>'''

    # Add stats based on mode
    if summary["config"].get("compare_mode", False):
        for method in ['otsu', 'percentile', 'fixed']:
            key = f'avg_{method}_mask_area_pct'
            if key in summary["summary"]:
                html += f'''
            <tr><td>Avg {method.title()} Area:</td><td>{summary["summary"][key]:.2f}%</td></tr>'''
    else:
        if "avg_mask_area_pct" in summary["summary"]:
            html += f'''
            <tr><td>Avg Mask Area:</td><td>{summary["summary"]["avg_mask_area_pct"]:.2f}%</td></tr>
            <tr><td>Avg Largest CC:</td><td>{summary["summary"]["avg_largest_cc_pct"]:.2f}%</td></tr>
            <tr><td>Avg Threshold:</td><td>{summary["summary"]["avg_threshold"]:.4f}</td></tr>'''

    html += '''
        </table>
    </div>

    <div class="filter-bar">
        <button onclick="filterCards('all')" class="active">All</button>
        <button onclick="filterCards('correct')">Correct</button>
        <button onclick="filterCards('incorrect')">Incorrect</button>
        <button onclick="filterCards('glioma')">Glioma</button>
        <button onclick="filterCards('meningioma')">Meningioma</button>
        <button onclick="filterCards('notumor')">No Tumor</button>
        <button onclick="filterCards('pituitary')">Pituitary</button>
    </div>

    <div class="grid">
'''

    for r in successful:
        grid_name = Path(r['grid_path']).name
        correct_cls = 'correct' if r.get('correct', False) else 'incorrect'

        # Build stats line based on mode
        if 'comparison' in r:
            # Comparison mode: show all methods
            stats_lines = [f"GT: {r['gt_class']} | Pred: {r['pred_class']} ({r['confidence']*100:.1f}%)"]
            for method in ['otsu', 'percentile', 'fixed']:
                s = r['comparison'][method]
                stats_lines.append(f"{method}: {s['mask_area_pct']:.1f}%")
            stats_html = '<br>'.join([stats_lines[0], ' | '.join(stats_lines[1:])])
        else:
            # Standard mode
            stats_html = (f"GT: {r['gt_class']} | Pred: {r['pred_class']} ({r['confidence']*100:.1f}%)<br>"
                         f"Mask: {r['mask_area_pct']:.2f}% | CC: {r['largest_cc_pct']:.2f}% | Thr: {r['threshold']:.4f}")

        html += f'''
        <div class="card {correct_cls}" data-class="{r['gt_class']}" data-correct="{str(r.get('correct', False)).lower()}">
            <img src="{grid_name}" alt="{r['image']}" loading="lazy">
            <div class="card-info">
                <div class="title">{r['image']}</div>
                <div class="stats">{stats_html}</div>
            </div>
        </div>
'''

    html += '''
    </div>

    <script>
        function filterCards(filter) {
            const cards = document.querySelectorAll('.card');
            cards.forEach(card => {
                if (filter === 'all') {
                    card.style.display = 'block';
                } else if (filter === 'correct') {
                    card.style.display = card.dataset.correct === 'true' ? 'block' : 'none';
                } else if (filter === 'incorrect') {
                    card.style.display = card.dataset.correct === 'false' ? 'block' : 'none';
                } else {
                    card.style.display = card.dataset.class === filter ? 'block' : 'none';
                }
            });
            // Update active button
            document.querySelectorAll('.filter-bar button').forEach(btn => btn.classList.remove('active'));
            event.target.classList.add('active');
        }
    </script>
</body>
</html>
'''

    with open(html_path, 'w') as f:
        f.write(html)


if __name__ == '__main__':
    sys.exit(main())
