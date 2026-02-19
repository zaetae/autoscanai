#!/usr/bin/env python3
"""
Debug Brain Mask Improvement
============================

Demonstrates how applying a brain region mask improves GradCAM-based tumor
localization by filtering out skull/background activations.

Exports 10 examples showing side-by-side comparison:
- Without brain mask: raw GradCAM thresholding
- With brain mask: GradCAM filtered to brain region only

This is particularly useful for cases where GradCAM activates on skull edges
or background regions.

Usage:
    python scripts/debug_brain_mask_improvement.py
    python scripts/debug_brain_mask_improvement.py --n-samples 20
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

import argparse
import random
import json
import numpy as np
from PIL import Image
from datetime import datetime
import matplotlib.pyplot as plt
from skimage.measure import label

CLASS_NAMES = ['glioma', 'meningioma', 'notumor', 'pituitary']


def sample_test_images(n_samples: int, seed: int = 42) -> list:
    """Sample test images balanced across classes."""
    random.seed(seed)
    test_dir = ROOT / 'data' / 'Testing'

    samples = []
    per_class = max(1, n_samples // len(CLASS_NAMES))

    for cls in CLASS_NAMES:
        cls_dir = test_dir / cls
        if not cls_dir.exists():
            continue

        images = list(cls_dir.glob('*.jpg')) + list(cls_dir.glob('*.png'))
        if images:
            selected = random.sample(images, min(per_class, len(images)))
            samples.extend([(img, cls) for img in selected])

    random.shuffle(samples)
    return samples[:n_samples]


def compute_mask_overlap_with_skull(
    mask: np.ndarray,
    brain_mask: np.ndarray,
) -> dict:
    """Compute how much of the mask falls outside the brain region (skull/background)."""
    mask_pixels = mask.sum()
    if mask_pixels == 0:
        return {
            'mask_pixels': 0,
            'skull_pixels': 0,
            'skull_pct': 0.0,
            'brain_pixels': 0,
            'brain_pct': 0.0,
        }

    # Pixels in mask that are outside brain (skull/background)
    skull_overlap = (mask > 0) & (brain_mask == 0)
    skull_pixels = skull_overlap.sum()

    # Pixels in mask that are inside brain
    brain_overlap = (mask > 0) & (brain_mask > 0)
    brain_pixels = brain_overlap.sum()

    return {
        'mask_pixels': int(mask_pixels),
        'skull_pixels': int(skull_pixels),
        'skull_pct': float(skull_pixels / mask_pixels * 100) if mask_pixels > 0 else 0.0,
        'brain_pixels': int(brain_pixels),
        'brain_pct': float(brain_pixels / mask_pixels * 100) if mask_pixels > 0 else 0.0,
    }


def create_comparison_grid(
    image_path: Path,
    original_img: np.ndarray,
    heatmap: np.ndarray,
    brain_mask: np.ndarray,
    mask_without_brain: np.ndarray,
    mask_with_brain: np.ndarray,
    stats_without: dict,
    stats_with: dict,
    class_name: str,
    predicted_class: str,
    confidence: float,
    output_path: Path,
):
    """
    Create comparison grid showing brain mask improvement.

    Layout (2 rows x 3 cols):
        Row 1: [Original MRI] [GradCAM Heatmap] [Brain Mask]
        Row 2: [Mask WITHOUT brain mask] [Mask WITH brain mask] [Stats Panel]
    """
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # Row 1: Original, GradCAM, Brain Mask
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

    # 3. Brain Mask
    axes[0, 2].imshow(original_img, cmap='gray')
    brain_contour = np.zeros((*brain_mask.shape, 4))
    brain_contour[brain_mask > 0] = [0, 1, 1, 0.3]  # cyan overlay
    axes[0, 2].imshow(brain_contour)
    if brain_mask.sum() > 0:
        axes[0, 2].contour(brain_mask, colors='cyan', linewidths=2, levels=[0.5])
    brain_pct = brain_mask.sum() / brain_mask.size * 100
    axes[0, 2].set_title(f'Brain Mask ({brain_pct:.1f}% of image)', fontsize=11, fontweight='bold')
    axes[0, 2].axis('off')

    # Row 2: Mask comparisons
    # 4. Mask WITHOUT brain mask
    axes[1, 0].imshow(original_img, cmap='gray')
    if mask_without_brain.sum() > 0:
        # Show skull portion in red, brain portion in green
        mask_overlay = np.zeros((*mask_without_brain.shape, 4))
        # Skull portion (outside brain) - red
        skull_part = (mask_without_brain > 0) & (brain_mask == 0)
        mask_overlay[skull_part] = [1, 0, 0, 0.5]  # red
        # Brain portion - green
        brain_part = (mask_without_brain > 0) & (brain_mask > 0)
        mask_overlay[brain_part] = [0, 1, 0, 0.5]  # green
        axes[1, 0].imshow(mask_overlay)
        axes[1, 0].contour(mask_without_brain, colors='yellow', linewidths=1.5, levels=[0.5])

    mask_area_without = mask_without_brain.sum() / mask_without_brain.size * 100
    title = f'WITHOUT Brain Mask\n'
    title += f'Area: {mask_area_without:.1f}% | Skull: {stats_without["skull_pct"]:.1f}%'
    axes[1, 0].set_title(title, fontsize=10, fontweight='bold', color='red' if stats_without['skull_pct'] > 10 else 'black')
    axes[1, 0].axis('off')

    # 5. Mask WITH brain mask
    axes[1, 1].imshow(original_img, cmap='gray')
    if mask_with_brain.sum() > 0:
        mask_overlay = np.zeros((*mask_with_brain.shape, 4))
        mask_overlay[mask_with_brain > 0] = [0, 1, 0, 0.5]  # green
        axes[1, 1].imshow(mask_overlay)
        axes[1, 1].contour(mask_with_brain, colors='lime', linewidths=2, levels=[0.5])

    mask_area_with = mask_with_brain.sum() / mask_with_brain.size * 100
    title = f'WITH Brain Mask\n'
    title += f'Area: {mask_area_with:.1f}%'
    axes[1, 1].set_title(title, fontsize=10, fontweight='bold', color='green')
    axes[1, 1].axis('off')

    # 6. Stats Panel
    axes[1, 2].axis('off')

    # Compute improvement
    skull_removed = stats_without['skull_pixels'] - stats_with['skull_pixels']
    improvement_pct = stats_without['skull_pct'] - stats_with['skull_pct']

    info_text = "IMPROVEMENT SUMMARY\n" + "=" * 25 + "\n\n"
    info_text += f"WITHOUT Brain Mask:\n"
    info_text += f"  Total: {stats_without['mask_pixels']:,} px\n"
    info_text += f"  In Skull: {stats_without['skull_pixels']:,} px ({stats_without['skull_pct']:.1f}%)\n"
    info_text += f"  In Brain: {stats_without['brain_pixels']:,} px ({stats_without['brain_pct']:.1f}%)\n\n"
    info_text += f"WITH Brain Mask:\n"
    info_text += f"  Total: {stats_with['mask_pixels']:,} px\n"
    info_text += f"  In Skull: {stats_with['skull_pixels']:,} px ({stats_with['skull_pct']:.1f}%)\n"
    info_text += f"  In Brain: {stats_with['brain_pixels']:,} px ({stats_with['brain_pct']:.1f}%)\n\n"
    info_text += "=" * 25 + "\n"
    info_text += f"Skull pixels removed: {skull_removed:,}\n"
    info_text += f"Improvement: {improvement_pct:.1f}% less skull\n"

    # Color code based on improvement
    if improvement_pct > 5:
        box_color = 'lightgreen'
        info_text += "\n✓ SIGNIFICANT IMPROVEMENT"
    elif improvement_pct > 0:
        box_color = 'lightyellow'
        info_text += "\n→ MINOR IMPROVEMENT"
    else:
        box_color = 'lightgray'
        info_text += "\n— NO CHANGE NEEDED"

    axes[1, 2].text(0.05, 0.95, info_text, transform=axes[1, 2].transAxes,
                    fontsize=9, verticalalignment='top', fontfamily='monospace',
                    bbox=dict(boxstyle='round', facecolor=box_color, alpha=0.8))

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
        description='Debug brain mask improvement for skull/background filtering'
    )
    parser.add_argument(
        '--n-samples', '-n',
        type=int,
        default=10,
        help='Number of samples to process (default: 10)'
    )
    parser.add_argument(
        '--backbone',
        type=str,
        default='resnet18',
        choices=['resnet18', 'resnet50'],
        help='Model backbone to use'
    )
    parser.add_argument(
        '--threshold-method',
        type=str,
        default='percentile',
        choices=['otsu', 'percentile', 'fixed'],
        help='Threshold method for mask generation'
    )
    parser.add_argument(
        '--percentile',
        type=int,
        default=88,
        help='Percentile for threshold (default: 88)'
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
        choices=['cpu', 'cuda'],
        help='Device to use'
    )
    parser.add_argument(
        '--prioritize-skull-cases',
        action='store_true',
        help='Prioritize cases with high skull activation in output'
    )

    args = parser.parse_args()

    # Create output directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = ROOT / 'logs' / 'brain_mask_improvement' / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("Brain Mask Improvement Debug")
    print("=" * 70)
    print(f"Output directory: {output_dir}")
    print(f"Samples: {args.n_samples}")
    print(f"Backbone: {args.backbone}")
    print(f"Threshold: {args.threshold_method} (percentile={args.percentile})")
    print(f"Device: {args.device}")
    print()

    # Import here to avoid slow startup
    from tumor_mask_from_gradcam import GradCAMTumorMask

    # Initialize masker
    print("Loading model...")
    masker = GradCAMTumorMask(backbone=args.backbone, device=args.device)

    # Sample images
    print(f"\nSampling {args.n_samples} test images...")
    samples = sample_test_images(args.n_samples, seed=args.seed)
    print(f"  Found {len(samples)} samples")

    # Process samples
    results = []
    skull_improvements = []

    print(f"\nProcessing samples...")
    for i, (img_path, gt_class) in enumerate(samples):
        print(f"\n[{i+1}/{len(samples)}] {img_path.name} (GT: {gt_class})")

        try:
            # Generate GradCAM
            heatmap, cam_status = masker.generate_gradcam(img_path, debug=False)

            if cam_status['status'] != 'ok':
                print(f"  ✗ GradCAM failed: {cam_status.get('error', 'unknown')}")
                results.append({
                    'image': img_path.name,
                    'gt_class': gt_class,
                    'status': 'failed',
                    'error': cam_status.get('error', 'unknown'),
                })
                continue

            # Load original image
            original_img = np.array(Image.open(img_path).convert('L'))

            # Resize if needed to match heatmap
            if original_img.shape != heatmap.shape:
                from skimage.transform import resize
                original_img_resized = resize(original_img, heatmap.shape, preserve_range=True).astype(np.uint8)
            else:
                original_img_resized = original_img

            # Get prediction info
            pred_class_idx = cam_status['pred_class']
            pred_class = CLASS_NAMES[pred_class_idx]
            confidence = cam_status['confidence']

            # Create brain mask
            brain_mask = masker.create_brain_mask(original_img_resized)

            # Generate mask WITHOUT brain mask
            mask_without = masker.heatmap_to_mask(
                heatmap,
                threshold_method=args.threshold_method,
                percentile=args.percentile,
                apply_brain_mask=False,
            )

            # Generate mask WITH brain mask
            mask_with = masker.heatmap_to_mask(
                heatmap,
                threshold_method=args.threshold_method,
                percentile=args.percentile,
                apply_brain_mask=True,
                brain_mask=brain_mask,
            )

            # Compute overlap stats
            stats_without = compute_mask_overlap_with_skull(mask_without, brain_mask)
            stats_with = compute_mask_overlap_with_skull(mask_with, brain_mask)

            # Calculate improvement
            improvement = stats_without['skull_pct'] - stats_with['skull_pct']
            skull_improvements.append((i, img_path, improvement, stats_without['skull_pct']))

            # Create comparison grid
            grid_path = output_dir / f'{i+1:02d}_{img_path.stem}_brain_mask.png'
            create_comparison_grid(
                image_path=img_path,
                original_img=original_img_resized,
                heatmap=heatmap,
                brain_mask=brain_mask,
                mask_without_brain=mask_without,
                mask_with_brain=mask_with,
                stats_without=stats_without,
                stats_with=stats_with,
                class_name=gt_class,
                predicted_class=pred_class,
                confidence=confidence,
                output_path=grid_path,
            )

            # Log stats
            match = '✓' if gt_class == pred_class else '✗'
            print(f"  {match} Pred: {pred_class} ({confidence*100:.1f}%)")
            print(f"    WITHOUT brain mask: {stats_without['mask_pixels']:,} px ({stats_without['skull_pct']:.1f}% in skull)")
            print(f"    WITH brain mask:    {stats_with['mask_pixels']:,} px ({stats_with['skull_pct']:.1f}% in skull)")
            print(f"    Improvement: {improvement:.1f}% skull removed")
            print(f"    Saved: {grid_path.name}")

            results.append({
                'image': img_path.name,
                'image_path': str(img_path),
                'gt_class': gt_class,
                'pred_class': pred_class,
                'confidence': float(confidence),
                'correct': gt_class == pred_class,
                'status': 'ok',
                'without_brain_mask': stats_without,
                'with_brain_mask': stats_with,
                'improvement_skull_pct': float(improvement),
                'brain_mask_coverage': float(brain_mask.sum() / brain_mask.size * 100),
                'grid_path': str(grid_path),
            })

        except Exception as e:
            print(f"  ✗ Error: {e}")
            import traceback
            traceback.print_exc()
            results.append({
                'image': img_path.name,
                'gt_class': gt_class,
                'status': 'error',
                'error': str(e),
            })

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    successful = [r for r in results if r.get('status') == 'ok']

    if successful:
        avg_improvement = np.mean([r['improvement_skull_pct'] for r in successful])
        avg_skull_without = np.mean([r['without_brain_mask']['skull_pct'] for r in successful])
        avg_skull_with = np.mean([r['with_brain_mask']['skull_pct'] for r in successful])

        # Count cases with significant improvement (>5% skull removed)
        significant = len([r for r in successful if r['improvement_skull_pct'] > 5])

        print(f"\nProcessed: {len(successful)} / {len(samples)} successful")
        print(f"\nAverage skull in mask:")
        print(f"  WITHOUT brain mask: {avg_skull_without:.1f}%")
        print(f"  WITH brain mask:    {avg_skull_with:.1f}%")
        print(f"  Average improvement: {avg_improvement:.1f}%")
        print(f"\nCases with significant improvement (>5%): {significant} / {len(successful)}")

        # Show top cases with most skull
        print(f"\nTop cases with highest skull activation (candidates for improvement):")
        skull_improvements.sort(key=lambda x: x[3], reverse=True)
        for idx, path, improvement, skull_pct in skull_improvements[:5]:
            print(f"  {path.name}: {skull_pct:.1f}% skull -> improved by {improvement:.1f}%")

    # Save summary JSON
    summary = {
        'timestamp': timestamp,
        'config': {
            'n_samples': args.n_samples,
            'backbone': args.backbone,
            'threshold_method': args.threshold_method,
            'percentile': args.percentile,
            'seed': args.seed,
            'device': args.device,
        },
        'summary': {
            'total': len(samples),
            'successful': len(successful),
            'failed': len(results) - len(successful),
        },
        'results': results,
    }

    if successful:
        summary['summary']['avg_skull_without_brain_mask'] = float(avg_skull_without)
        summary['summary']['avg_skull_with_brain_mask'] = float(avg_skull_with)
        summary['summary']['avg_improvement_pct'] = float(avg_improvement)
        summary['summary']['significant_improvements'] = significant

    summary_path = output_dir / 'summary.json'
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary saved: {summary_path}")

    # Create simple HTML index
    html_path = output_dir / 'index.html'
    html = f'''<!DOCTYPE html>
<html>
<head>
    <title>Brain Mask Improvement - {timestamp}</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 20px; background: #f5f5f5; }}
        h1 {{ color: #333; }}
        .summary {{ background: white; padding: 20px; border-radius: 8px; margin-bottom: 20px; }}
        .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(400px, 1fr)); gap: 20px; }}
        .card {{ background: white; border-radius: 8px; overflow: hidden; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
        .card img {{ width: 100%; height: auto; }}
        .card-info {{ padding: 10px; }}
        .improved {{ border: 3px solid #28a745; }}
        .no-change {{ border: 3px solid #6c757d; }}
    </style>
</head>
<body>
    <h1>Brain Mask Improvement Debug</h1>
    <div class="summary">
        <h2>Summary</h2>
        <p><strong>Timestamp:</strong> {timestamp}</p>
        <p><strong>Backbone:</strong> {args.backbone}</p>
        <p><strong>Threshold:</strong> {args.threshold_method} (percentile={args.percentile})</p>
        <p><strong>Samples:</strong> {len(successful)} successful</p>
'''

    if successful:
        html += f'''
        <p><strong>Avg skull without brain mask:</strong> {avg_skull_without:.1f}%</p>
        <p><strong>Avg skull with brain mask:</strong> {avg_skull_with:.1f}%</p>
        <p><strong>Avg improvement:</strong> {avg_improvement:.1f}%</p>
        <p><strong>Significant improvements:</strong> {significant} / {len(successful)}</p>
'''

    html += '''
    </div>
    <div class="grid">
'''

    for r in successful:
        grid_name = Path(r['grid_path']).name
        improved_class = 'improved' if r['improvement_skull_pct'] > 5 else 'no-change'
        html += f'''
        <div class="card {improved_class}">
            <img src="{grid_name}" alt="{r['image']}" loading="lazy">
            <div class="card-info">
                <strong>{r['image']}</strong><br>
                GT: {r['gt_class']} | Pred: {r['pred_class']}<br>
                Skull: {r['without_brain_mask']['skull_pct']:.1f}% → {r['with_brain_mask']['skull_pct']:.1f}%<br>
                <strong>Improvement: {r['improvement_skull_pct']:.1f}%</strong>
            </div>
        </div>
'''

    html += '''
    </div>
</body>
</html>
'''

    with open(html_path, 'w') as f:
        f.write(html)
    print(f"HTML index saved: {html_path}")

    print(f"\n✓ Done! View results at: {output_dir}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
