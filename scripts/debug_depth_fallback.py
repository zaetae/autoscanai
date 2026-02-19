#!/usr/bin/env python3
"""
Debug Depth Fallback Mechanism
==============================

Tests the depth informativeness check in SDFTumorExtruder.

For each case, compares 3D mask generation with:
- Original depth-based z-center
- Fallback to middle slice (when depth is uninformative)

Exports slice previews showing before/after comparison.

Output: logs/depth_fallback_debug/<timestamp>/

Usage:
    python scripts/debug_depth_fallback.py
    python scripts/debug_depth_fallback.py --n-samples 20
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
import warnings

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


def create_slice_comparison_grid(
    original_img: np.ndarray,
    depth_map: np.ndarray,
    tumor_mask_2d: np.ndarray,
    mask_3d_original: np.ndarray,
    mask_3d_fallback: np.ndarray,
    stats_original: dict,
    stats_fallback: dict,
    case_id: str,
    pred_class: str,
    confidence: float,
    output_path: Path,
):
    """
    Create comparison grid showing before/after depth fallback.

    Layout (3 rows x 4 cols):
        Row 1: [Original MRI] [Depth Map] [2D Tumor Mask] [Stats Panel]
        Row 2: [Z-Original Slices: z-2, z, z+2] [Center Cross-Section XZ]
        Row 3: [Z-Fallback Slices: z-2, z, z+2] [Center Cross-Section XZ]
    """
    H, W, D = mask_3d_original.shape
    z0_orig = int(stats_original.get('z0_used', D // 2))
    z0_fall = int(stats_fallback.get('z0_used', D // 2))

    fig = plt.figure(figsize=(18, 14))

    # Row 1: Basic info
    # Original MRI
    ax1 = fig.add_subplot(3, 4, 1)
    ax1.imshow(original_img, cmap='gray')
    ax1.set_title('Original MRI', fontweight='bold')
    ax1.axis('off')

    # Depth Map
    ax2 = fig.add_subplot(3, 4, 2)
    im = ax2.imshow(depth_map, cmap='viridis', vmin=0, vmax=1)
    ax2.set_title('Depth Map', fontweight='bold')
    ax2.axis('off')
    plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

    # 2D Tumor Mask
    ax3 = fig.add_subplot(3, 4, 3)
    ax3.imshow(original_img, cmap='gray')
    if tumor_mask_2d.sum() > 0:
        ax3.contour(tumor_mask_2d, colors='red', linewidths=2, levels=[0.5])
    ax3.set_title('2D Tumor Mask', fontweight='bold')
    ax3.axis('off')

    # Stats Panel
    ax4 = fig.add_subplot(3, 4, 4)
    ax4.axis('off')

    info_text = "DEPTH INFORMATIVENESS\n" + "=" * 25 + "\n\n"
    info_text += f"Inside mask:  {stats_original.get('depth_inside_mean', 0):.4f}\n"
    info_text += f"Outside mask: {stats_original.get('depth_outside_mean', 0):.4f}\n"
    info_text += f"Difference:   {stats_original.get('depth_difference', 0):.4f}\n\n"

    if stats_original.get('depth_informative', True):
        info_text += "Status: INFORMATIVE\n"
        info_text += "(no fallback applied)\n"
        box_color = 'lightgreen'
    else:
        info_text += "Status: UNINFORMATIVE\n"
        info_text += "(fallback to middle slice)\n"
        box_color = 'lightyellow'

    info_text += "\n" + "=" * 25 + "\n"
    info_text += f"Original z0: {z0_orig} (depth-based)\n"
    info_text += f"Fallback z0: {z0_fall} (middle slice)\n"
    info_text += f"Shift: {abs(z0_fall - z0_orig)} slices\n"

    ax4.text(0.05, 0.95, info_text, transform=ax4.transAxes,
             fontsize=10, verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor=box_color, alpha=0.8))

    # Row 2: Original z-center slices
    # Show slices at z0-2, z0, z0+2
    slice_offsets = [-2, 0, 2]
    for i, offset in enumerate(slice_offsets):
        ax = fig.add_subplot(3, 4, 5 + i)
        z_idx = max(0, min(D - 1, z0_orig + offset))
        slice_data = mask_3d_original[:, :, z_idx]

        ax.imshow(original_img, cmap='gray')
        if slice_data.sum() > 0:
            mask_overlay = np.zeros((*slice_data.shape, 4))
            mask_overlay[slice_data > 0] = [1, 0, 0, 0.5]  # red
            ax.imshow(mask_overlay)
            ax.contour(slice_data, colors='yellow', linewidths=1, levels=[0.5])

        marker = '→' if offset == 0 else ''
        ax.set_title(f'ORIGINAL z={z_idx} {marker}', fontsize=10,
                     fontweight='bold' if offset == 0 else 'normal',
                     color='red' if offset == 0 else 'black')
        ax.axis('off')

    # XZ cross-section for original
    ax_xz_orig = fig.add_subplot(3, 4, 8)
    y_center = H // 2
    xz_slice = mask_3d_original[y_center, :, :].T  # (D, W)

    ax_xz_orig.imshow(xz_slice, cmap='Reds', aspect='auto')
    ax_xz_orig.axhline(y=z0_orig, color='yellow', linestyle='--', linewidth=2, label=f'z0={z0_orig}')
    ax_xz_orig.set_xlabel('X')
    ax_xz_orig.set_ylabel('Z')
    ax_xz_orig.set_title(f'XZ Cross-Section (ORIGINAL)\nz0={z0_orig}', fontweight='bold')
    ax_xz_orig.legend(loc='upper right')

    # Row 3: Fallback z-center slices
    for i, offset in enumerate(slice_offsets):
        ax = fig.add_subplot(3, 4, 9 + i)
        z_idx = max(0, min(D - 1, z0_fall + offset))
        slice_data = mask_3d_fallback[:, :, z_idx]

        ax.imshow(original_img, cmap='gray')
        if slice_data.sum() > 0:
            mask_overlay = np.zeros((*slice_data.shape, 4))
            mask_overlay[slice_data > 0] = [0, 0.7, 0, 0.5]  # green
            ax.imshow(mask_overlay)
            ax.contour(slice_data, colors='lime', linewidths=1, levels=[0.5])

        marker = '→' if offset == 0 else ''
        ax.set_title(f'FALLBACK z={z_idx} {marker}', fontsize=10,
                     fontweight='bold' if offset == 0 else 'normal',
                     color='green' if offset == 0 else 'black')
        ax.axis('off')

    # XZ cross-section for fallback
    ax_xz_fall = fig.add_subplot(3, 4, 12)
    xz_slice_fall = mask_3d_fallback[y_center, :, :].T  # (D, W)

    ax_xz_fall.imshow(xz_slice_fall, cmap='Greens', aspect='auto')
    ax_xz_fall.axhline(y=z0_fall, color='lime', linestyle='--', linewidth=2, label=f'z0={z0_fall}')
    ax_xz_fall.set_xlabel('X')
    ax_xz_fall.set_ylabel('Z')
    ax_xz_fall.set_title(f'XZ Cross-Section (FALLBACK)\nz0={z0_fall}', fontweight='bold')
    ax_xz_fall.legend(loc='upper right')

    # Overall title
    fig.suptitle(
        f'{case_id} | Pred: {pred_class} ({confidence*100:.1f}%)\n'
        f'Depth difference: {stats_original.get("depth_difference", 0):.4f} | '
        f'Informative: {stats_original.get("depth_informative", True)}',
        fontsize=13, fontweight='bold', y=0.99
    )

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(output_path, dpi=120, bbox_inches='tight', facecolor='white')
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description='Debug depth fallback mechanism with before/after comparisons'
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
        '--num-slices',
        type=int,
        default=64,
        help='Number of slices in 3D volume (default: 64)'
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

    args = parser.parse_args()

    # Create output directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = ROOT / 'logs' / 'depth_fallback_debug' / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("Depth Fallback Debug")
    print("=" * 70)
    print(f"Output directory: {output_dir}")
    print(f"Samples: {args.n_samples}")
    print(f"Backbone: {args.backbone}")
    print(f"Num slices: {args.num_slices}")
    print(f"Device: {args.device}")
    print()

    # Import modules
    print("Loading modules...")
    from tumor_mask_from_gradcam import GradCAMTumorMask
    from brain_3d_reconstructor import Brain3DReconstructor
    from sdf_tumor_extruder import SDFTumorExtruder

    # Initialize models
    print("Initializing models...")
    masker = GradCAMTumorMask(backbone=args.backbone, device=args.device)
    reconstructor = Brain3DReconstructor(device=args.device)
    extruder = SDFTumorExtruder()

    # Sample images
    print(f"\nSampling {args.n_samples} test images...")
    samples = sample_test_images(args.n_samples, seed=args.seed)
    print(f"  Found {len(samples)} samples")

    # Process samples
    results = []
    uninformative_count = 0

    print(f"\nProcessing samples...")
    for i, (img_path, gt_class) in enumerate(samples):
        print(f"\n[{i+1}/{len(samples)}] {img_path.name} (GT: {gt_class})")

        try:
            # Load image
            original_img = np.array(Image.open(img_path).convert('L'))

            # Generate depth map
            img_array, img_tensor = reconstructor.load_and_preprocess_image(str(img_path))
            depth_map = reconstructor.estimate_depth_map(img_tensor, use_heuristic=True)

            # Generate GradCAM and tumor mask
            heatmap, cam_status = masker.generate_gradcam(img_path, debug=False)

            if cam_status['status'] != 'ok':
                print(f"  ✗ GradCAM failed: {cam_status.get('error', 'unknown')}")
                continue

            pred_class_idx = cam_status['pred_class']
            pred_class = CLASS_NAMES[pred_class_idx]
            confidence = cam_status['confidence']
            print(f"  Prediction: {pred_class} ({confidence*100:.1f}%)")

            # Generate 2D tumor mask
            tumor_mask_2d = masker.heatmap_to_mask(
                heatmap,
                threshold_method=args.threshold_method,
                percentile=args.percentile,
            )

            if tumor_mask_2d.sum() == 0:
                print(f"  ✗ Empty tumor mask, skipping")
                continue

            # Resize images to match
            target_shape = tumor_mask_2d.shape
            if original_img.shape != target_shape:
                from skimage.transform import resize
                original_img_resized = resize(original_img, target_shape, preserve_range=True).astype(np.uint8)
            else:
                original_img_resized = original_img

            if depth_map.shape != target_shape:
                from skimage.transform import resize
                depth_map_resized = resize(depth_map, target_shape, preserve_range=True).astype(np.float32)
            else:
                depth_map_resized = depth_map

            # Check depth informativeness manually
            depth_check = extruder._check_depth_informativeness(tumor_mask_2d, depth_map_resized)
            print(f"  Depth inside: {depth_check['inside_mean']:.4f}, outside: {depth_check['outside_mean']:.4f}")
            print(f"  Difference: {depth_check['difference']:.4f}, Informative: {depth_check['is_informative']}")

            # Generate 3D mask with ORIGINAL depth-based z-center (no fallback)
            # Temporarily create extruder that won't fall back
            with warnings.catch_warnings(record=True):
                warnings.simplefilter("always")

                # Get original z0 from depth
                z0_frac_original = float(depth_map_resized[tumor_mask_2d > 0].mean())
                z0_original = int(z0_frac_original * (args.num_slices - 1))

                # Generate with original z0
                mask_3d_original, stats_original = extruder.extrude(
                    tumor_mask_2d,
                    depth_map_resized,
                    num_slices=args.num_slices,
                    slice_index=z0_original,  # Force original z0
                    confidence=confidence,
                    tumor_type=pred_class,
                    return_stats=True
                )
                stats_original['z0_used'] = z0_original
                stats_original['depth_inside_mean'] = depth_check['inside_mean']
                stats_original['depth_outside_mean'] = depth_check['outside_mean']
                stats_original['depth_difference'] = depth_check['difference']
                stats_original['depth_informative'] = depth_check['is_informative']

                # Generate with FALLBACK z0 (middle slice)
                z0_fallback = args.num_slices // 2
                mask_3d_fallback, stats_fallback = extruder.extrude(
                    tumor_mask_2d,
                    depth_map_resized,
                    num_slices=args.num_slices,
                    slice_index=z0_fallback,  # Force middle slice
                    confidence=confidence,
                    tumor_type=pred_class,
                    return_stats=True
                )
                stats_fallback['z0_used'] = z0_fallback

            # Track uninformative cases
            if not depth_check['is_informative']:
                uninformative_count += 1
                print(f"  ⚠ UNINFORMATIVE DEPTH - fallback would be applied")

            # Create comparison grid
            grid_path = output_dir / f'{i+1:02d}_{img_path.stem}_depth_fallback.png'
            create_slice_comparison_grid(
                original_img=original_img_resized,
                depth_map=depth_map_resized,
                tumor_mask_2d=tumor_mask_2d,
                mask_3d_original=mask_3d_original,
                mask_3d_fallback=mask_3d_fallback,
                stats_original=stats_original,
                stats_fallback=stats_fallback,
                case_id=img_path.stem,
                pred_class=pred_class,
                confidence=confidence,
                output_path=grid_path,
            )
            print(f"  Saved: {grid_path.name}")

            # Store result
            results.append({
                'image': img_path.name,
                'image_path': str(img_path),
                'gt_class': gt_class,
                'pred_class': pred_class,
                'confidence': float(confidence),
                'depth_inside_mean': depth_check['inside_mean'],
                'depth_outside_mean': depth_check['outside_mean'],
                'depth_difference': depth_check['difference'],
                'depth_informative': depth_check['is_informative'],
                'z0_original': z0_original,
                'z0_fallback': z0_fallback,
                'z0_shift': abs(z0_fallback - z0_original),
                'voxels_original': int(mask_3d_original.sum()),
                'voxels_fallback': int(mask_3d_fallback.sum()),
                'grid_path': str(grid_path),
            })

        except Exception as e:
            print(f"  ✗ Error: {e}")
            import traceback
            traceback.print_exc()

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    if results:
        avg_diff = np.mean([r['depth_difference'] for r in results])
        avg_shift = np.mean([r['z0_shift'] for r in results])

        print(f"\nProcessed: {len(results)} / {len(samples)} successful")
        print(f"Uninformative cases (diff < 0.02): {uninformative_count} / {len(results)}")
        print(f"\nAverage depth difference: {avg_diff:.4f}")
        print(f"Average z0 shift (original→fallback): {avg_shift:.1f} slices")

        # Show uninformative cases
        uninformative = [r for r in results if not r['depth_informative']]
        if uninformative:
            print(f"\nUninformative cases (would trigger fallback):")
            for r in uninformative:
                print(f"  {r['image']}: diff={r['depth_difference']:.4f}, shift={r['z0_shift']} slices")

    # Save summary JSON
    summary = {
        'timestamp': timestamp,
        'config': {
            'n_samples': args.n_samples,
            'backbone': args.backbone,
            'threshold_method': args.threshold_method,
            'percentile': args.percentile,
            'num_slices': args.num_slices,
            'seed': args.seed,
            'device': args.device,
        },
        'summary': {
            'total': len(samples),
            'successful': len(results),
            'uninformative_count': uninformative_count,
        },
        'results': results,
    }

    if results:
        summary['summary']['avg_depth_difference'] = float(avg_diff)
        summary['summary']['avg_z0_shift'] = float(avg_shift)

    summary_path = output_dir / 'summary.json'
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary saved: {summary_path}")

    # Create HTML index
    html_path = output_dir / 'index.html'
    html = f'''<!DOCTYPE html>
<html>
<head>
    <title>Depth Fallback Debug - {timestamp}</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 20px; background: #f5f5f5; }}
        h1 {{ color: #333; }}
        .summary {{ background: white; padding: 20px; border-radius: 8px; margin-bottom: 20px; }}
        .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(500px, 1fr)); gap: 20px; }}
        .card {{ background: white; border-radius: 8px; overflow: hidden; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
        .card img {{ width: 100%; height: auto; }}
        .card-info {{ padding: 10px; }}
        .uninformative {{ border: 3px solid #ffc107; }}
        .informative {{ border: 3px solid #28a745; }}
    </style>
</head>
<body>
    <h1>Depth Fallback Debug</h1>
    <div class="summary">
        <h2>Summary</h2>
        <p><strong>Timestamp:</strong> {timestamp}</p>
        <p><strong>Samples:</strong> {len(results)} processed</p>
        <p><strong>Uninformative (fallback):</strong> {uninformative_count} cases</p>
'''

    if results:
        html += f'''
        <p><strong>Avg depth difference:</strong> {avg_diff:.4f}</p>
        <p><strong>Avg z0 shift:</strong> {avg_shift:.1f} slices</p>
'''

    html += '''
    </div>
    <div class="grid">
'''

    for r in results:
        grid_name = Path(r['grid_path']).name
        card_class = 'uninformative' if not r['depth_informative'] else 'informative'
        status = 'UNINFORMATIVE' if not r['depth_informative'] else 'Informative'
        html += f'''
        <div class="card {card_class}">
            <img src="{grid_name}" alt="{r['image']}" loading="lazy">
            <div class="card-info">
                <strong>{r['image']}</strong><br>
                GT: {r['gt_class']} | Pred: {r['pred_class']}<br>
                Depth diff: {r['depth_difference']:.4f} | Status: {status}<br>
                z0 shift: {r['z0_shift']} slices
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
