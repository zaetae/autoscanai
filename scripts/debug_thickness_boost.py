#!/usr/bin/env python3
"""
Debug Thickness Floor and Visualization Boost
==============================================

Tests the new parameters:
- min_thickness_slices: Ensures tumor never thinner than floor (default: 6)
- viz_thickness_boost: +20% thickness for visualization only

Finds low-confidence cases and shows before/after renders demonstrating
that tumors become more visible with these parameters.

Output: logs/thickness_boost_debug/<timestamp>/

Usage:
    python scripts/debug_thickness_boost.py
    python scripts/debug_thickness_boost.py --n-samples 10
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
from matplotlib.colors import LightSource
from mpl_toolkits.mplot3d import Axes3D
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
            selected = random.sample(images, min(per_class * 2, len(images)))
            samples.extend([(img, cls) for img in selected])

    random.shuffle(samples)
    return samples


def create_3d_slice_preview(mask_3d: np.ndarray, z0: int, title: str, ax):
    """Create a series of slice previews around the center."""
    H, W, D = mask_3d.shape

    # Create composite showing multiple slices
    n_slices = 5
    slice_offsets = [-4, -2, 0, 2, 4]

    composite = np.zeros((H, W * n_slices), dtype=np.float32)

    for i, offset in enumerate(slice_offsets):
        z_idx = max(0, min(D - 1, z0 + offset))
        slice_data = mask_3d[:, :, z_idx].astype(np.float32)
        composite[:, i * W:(i + 1) * W] = slice_data

    ax.imshow(composite, cmap='Reds', vmin=0, vmax=1, aspect='auto')
    ax.set_title(title, fontsize=10, fontweight='bold')
    ax.set_xticks([W * (i + 0.5) for i in range(n_slices)])
    ax.set_xticklabels([f'z{offset:+d}' for offset in slice_offsets])
    ax.set_yticks([])


def create_xz_crosssection(mask_3d: np.ndarray, title: str, ax, z0: int = None):
    """Create XZ cross-section view."""
    H, W, D = mask_3d.shape
    y_center = H // 2
    xz_slice = mask_3d[y_center, :, :].T  # (D, W)

    ax.imshow(xz_slice, cmap='Reds', aspect='auto', vmin=0, vmax=1)
    if z0 is not None:
        ax.axhline(y=z0, color='yellow', linestyle='--', linewidth=1, alpha=0.7)
    ax.set_xlabel('X')
    ax.set_ylabel('Z')
    ax.set_title(title, fontsize=10, fontweight='bold')


def create_comparison_grid(
    original_img: np.ndarray,
    tumor_mask_2d: np.ndarray,
    mask_3d_before: np.ndarray,
    mask_3d_after: np.ndarray,
    stats_before: dict,
    stats_after: dict,
    case_id: str,
    confidence: float,
    output_path: Path,
):
    """
    Create comparison grid showing before/after thickness boost.

    Layout (3 rows x 3 cols):
        Row 1: [Original + 2D Mask] [Stats Before] [Stats After]
        Row 2: [XZ Before] [XZ After] [Slice Comparison]
        Row 3: [Slice Strips Before] [Slice Strips After] [Volume Stats]
    """
    fig = plt.figure(figsize=(16, 14))

    H, W, D = mask_3d_before.shape
    z0 = int(stats_before.get('z0_used', D // 2))

    # Row 1: Original image and stats
    # Original + 2D mask
    ax1 = fig.add_subplot(3, 3, 1)
    ax1.imshow(original_img, cmap='gray')
    if tumor_mask_2d.sum() > 0:
        ax1.contour(tumor_mask_2d, colors='red', linewidths=2, levels=[0.5])
    ax1.set_title(f'{case_id}\nConf: {confidence*100:.1f}%', fontsize=11, fontweight='bold')
    ax1.axis('off')

    # Stats Before
    ax2 = fig.add_subplot(3, 3, 2)
    ax2.axis('off')
    info_before = f"BEFORE (no boost/floor)\n"
    info_before += "=" * 25 + "\n"
    info_before += f"Confidence: {confidence:.2f}\n"
    info_before += f"Conf factor: {stats_before.get('confidence_factor', 1.0):.3f}\n"
    info_before += f"Half extent: {stats_before.get('half_extent_slices', 0)} slices\n"
    info_before += f"Depth extent: {stats_before.get('depth_extent_slices', 0)} slices\n"
    info_before += f"Z extent: {stats_before.get('z_extent', 0)} slices\n"
    info_before += f"Voxel count: {stats_before.get('voxel_count', 0):,}\n"
    info_before += f"Floor applied: {stats_before.get('thickness_floor_applied', False)}\n"
    info_before += f"Viz boost: {stats_before.get('viz_boost_applied', False)}\n"

    ax2.text(0.1, 0.95, info_before, transform=ax2.transAxes,
             fontsize=10, verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    ax2.set_title('BEFORE', fontsize=11, fontweight='bold', color='orange')

    # Stats After
    ax3 = fig.add_subplot(3, 3, 3)
    ax3.axis('off')
    info_after = f"AFTER (with boost+floor)\n"
    info_after += "=" * 25 + "\n"
    info_after += f"Confidence: {confidence:.2f}\n"
    info_after += f"Conf factor: {stats_after.get('confidence_factor', 1.0):.3f}\n"
    info_after += f"Half extent: {stats_after.get('half_extent_slices', 0)} slices\n"
    info_after += f"Depth extent: {stats_after.get('depth_extent_slices', 0)} slices\n"
    info_after += f"Z extent: {stats_after.get('z_extent', 0)} slices\n"
    info_after += f"Voxel count: {stats_after.get('voxel_count', 0):,}\n"
    info_after += f"Floor applied: {stats_after.get('thickness_floor_applied', False)}\n"
    info_after += f"Viz boost: {stats_after.get('viz_boost_applied', False)}\n"
    if stats_after.get('viz_boost_applied'):
        info_after += f"Boost %: +{stats_after.get('viz_boost_pct', 0):.0f}%\n"

    ax3.text(0.1, 0.95, info_after, transform=ax3.transAxes,
             fontsize=10, verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
    ax3.set_title('AFTER', fontsize=11, fontweight='bold', color='green')

    # Row 2: XZ cross-sections
    ax4 = fig.add_subplot(3, 3, 4)
    create_xz_crosssection(mask_3d_before, f'XZ BEFORE\nz_extent={stats_before.get("z_extent", 0)}', ax4, z0)

    ax5 = fig.add_subplot(3, 3, 5)
    create_xz_crosssection(mask_3d_after, f'XZ AFTER\nz_extent={stats_after.get("z_extent", 0)}', ax5, z0)

    # Voxel comparison
    ax6 = fig.add_subplot(3, 3, 6)
    voxels_before = stats_before.get('voxel_count', 0)
    voxels_after = stats_after.get('voxel_count', 0)
    categories = ['BEFORE', 'AFTER']
    values = [voxels_before, voxels_after]
    colors = ['orange', 'green']
    bars = ax6.bar(categories, values, color=colors, edgecolor='black')
    ax6.set_ylabel('Voxel Count')
    ax6.set_title('Volume Comparison', fontweight='bold')
    for bar, val in zip(bars, values):
        ax6.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 100,
                 f'{val:,}', ha='center', va='bottom', fontsize=9)
    if voxels_before > 0:
        pct_increase = (voxels_after - voxels_before) / voxels_before * 100
        ax6.text(0.5, 0.95, f'+{pct_increase:.1f}%', transform=ax6.transAxes,
                 ha='center', fontsize=12, fontweight='bold', color='green')

    # Row 3: Slice strips
    ax7 = fig.add_subplot(3, 3, 7)
    create_3d_slice_preview(mask_3d_before, z0, f'Slices BEFORE (around z={z0})', ax7)

    ax8 = fig.add_subplot(3, 3, 8)
    create_3d_slice_preview(mask_3d_after, z0, f'Slices AFTER (around z={z0})', ax8)

    # Improvement summary
    ax9 = fig.add_subplot(3, 3, 9)
    ax9.axis('off')

    z_before = stats_before.get('z_extent', 0)
    z_after = stats_after.get('z_extent', 0)
    z_increase = z_after - z_before

    summary = "IMPROVEMENT SUMMARY\n"
    summary += "=" * 25 + "\n\n"
    summary += f"Z-extent: {z_before} → {z_after} (+{z_increase})\n"
    summary += f"Voxels: {voxels_before:,} → {voxels_after:,}\n"
    if voxels_before > 0:
        summary += f"Volume increase: +{pct_increase:.1f}%\n"
    summary += "\n"

    if stats_after.get('thickness_floor_applied'):
        summary += "✓ Floor enforced\n"
    if stats_after.get('viz_boost_applied'):
        summary += f"✓ Viz boost +{stats_after.get('viz_boost_pct', 0):.0f}%\n"

    visibility = "VISIBLE" if z_after >= 4 else "THIN"
    summary += f"\nVisibility: {visibility}"

    box_color = 'lightgreen' if z_after >= 4 else 'lightyellow'
    ax9.text(0.1, 0.95, summary, transform=ax9.transAxes,
             fontsize=10, verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor=box_color, alpha=0.8))

    # Overall title
    fig.suptitle(
        f'Thickness Boost Debug: {case_id} | Confidence: {confidence*100:.1f}%\n'
        f'Z-extent: {z_before} → {z_after} slices | Voxels: {voxels_before:,} → {voxels_after:,}',
        fontsize=13, fontweight='bold', y=0.99
    )

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(output_path, dpi=120, bbox_inches='tight', facecolor='white')
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description='Debug thickness floor and visualization boost for low-confidence cases'
    )
    parser.add_argument(
        '--n-samples', '-n',
        type=int,
        default=6,
        help='Number of low-confidence samples to show (default: 6)'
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
        '--min-thickness',
        type=int,
        default=6,
        help='Minimum thickness floor in slices (default: 6)'
    )
    parser.add_argument(
        '--viz-boost',
        type=float,
        default=0.2,
        help='Visualization boost fraction (default: 0.2 = +20%%)'
    )
    parser.add_argument(
        '--max-confidence',
        type=float,
        default=0.7,
        help='Maximum confidence to consider as low-confidence (default: 0.7)'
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
    output_dir = ROOT / 'logs' / 'thickness_boost_debug' / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("Thickness Floor & Visualization Boost Debug")
    print("=" * 70)
    print(f"Output directory: {output_dir}")
    print(f"Min thickness floor: {args.min_thickness} slices")
    print(f"Viz boost: +{args.viz_boost * 100:.0f}%")
    print(f"Looking for cases with confidence < {args.max_confidence}")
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

    # Two extruders: one without boost/floor, one with
    extruder_before = SDFTumorExtruder(
        min_thickness_slices=1,  # No floor
        viz_thickness_boost=0.0,  # No boost
    )
    extruder_after = SDFTumorExtruder(
        min_thickness_slices=args.min_thickness,
        viz_thickness_boost=args.viz_boost,
    )

    # Sample images
    print(f"\nSampling images and finding low-confidence cases...")
    all_samples = sample_test_images(50, seed=args.seed)

    # Find low-confidence cases
    low_conf_cases = []

    for img_path, gt_class in all_samples:
        if len(low_conf_cases) >= args.n_samples * 2:
            break

        try:
            heatmap, cam_status = masker.generate_gradcam(img_path, debug=False)
            if cam_status['status'] != 'ok':
                continue

            confidence = cam_status['confidence']
            if confidence <= args.max_confidence:
                low_conf_cases.append((img_path, gt_class, confidence, heatmap, cam_status))
                print(f"  Found: {img_path.name} (conf={confidence:.2f})")

        except Exception as e:
            continue

    # Sort by confidence (lowest first)
    low_conf_cases.sort(key=lambda x: x[2])
    low_conf_cases = low_conf_cases[:args.n_samples]

    print(f"\nFound {len(low_conf_cases)} low-confidence cases")

    # Process cases
    results = []

    print(f"\nProcessing {len(low_conf_cases)} cases...")
    for i, (img_path, gt_class, confidence, heatmap, cam_status) in enumerate(low_conf_cases):
        print(f"\n[{i+1}/{len(low_conf_cases)}] {img_path.name} (conf={confidence:.2f})")

        try:
            # Load image
            original_img = np.array(Image.open(img_path).convert('L'))

            # Generate depth map
            img_array, img_tensor = reconstructor.load_and_preprocess_image(str(img_path))
            depth_map = reconstructor.estimate_depth_map(img_tensor, use_heuristic=True)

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

            pred_class = CLASS_NAMES[cam_status['pred_class']]

            # Generate 3D mask BEFORE (no boost, no floor)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mask_3d_before, stats_before = extruder_before.extrude(
                    tumor_mask_2d,
                    depth_map_resized,
                    num_slices=args.num_slices,
                    confidence=confidence,
                    tumor_type=pred_class,
                    return_stats=True,
                    for_visualization=False,  # No viz boost
                )

            # Generate 3D mask AFTER (with boost + floor)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mask_3d_after, stats_after = extruder_after.extrude(
                    tumor_mask_2d,
                    depth_map_resized,
                    num_slices=args.num_slices,
                    confidence=confidence,
                    tumor_type=pred_class,
                    return_stats=True,
                    for_visualization=True,  # Apply viz boost
                )

            # Print comparison
            z_before = stats_before.get('z_extent', 0)
            z_after = stats_after.get('z_extent', 0)
            v_before = stats_before.get('voxel_count', 0)
            v_after = stats_after.get('voxel_count', 0)

            print(f"  BEFORE: z_extent={z_before}, voxels={v_before:,}")
            print(f"  AFTER:  z_extent={z_after}, voxels={v_after:,}")
            print(f"  Floor applied: {stats_after.get('thickness_floor_applied', False)}")
            print(f"  Viz boost: {stats_after.get('viz_boost_applied', False)}")

            # Create comparison grid
            grid_path = output_dir / f'{i+1:02d}_{img_path.stem}_thickness_boost.png'
            create_comparison_grid(
                original_img=original_img_resized,
                tumor_mask_2d=tumor_mask_2d,
                mask_3d_before=mask_3d_before,
                mask_3d_after=mask_3d_after,
                stats_before=stats_before,
                stats_after=stats_after,
                case_id=img_path.stem,
                confidence=confidence,
                output_path=grid_path,
            )
            print(f"  Saved: {grid_path.name}")

            results.append({
                'image': img_path.name,
                'gt_class': gt_class,
                'pred_class': pred_class,
                'confidence': float(confidence),
                'before': {
                    'z_extent': z_before,
                    'voxel_count': v_before,
                    'half_extent': stats_before.get('half_extent_slices', 0),
                },
                'after': {
                    'z_extent': z_after,
                    'voxel_count': v_after,
                    'half_extent': stats_after.get('half_extent_slices', 0),
                    'floor_applied': stats_after.get('thickness_floor_applied', False),
                    'viz_boost_applied': stats_after.get('viz_boost_applied', False),
                },
                'improvement': {
                    'z_increase': z_after - z_before,
                    'voxel_increase': v_after - v_before,
                    'pct_increase': (v_after - v_before) / v_before * 100 if v_before > 0 else 0,
                },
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
        avg_z_before = np.mean([r['before']['z_extent'] for r in results])
        avg_z_after = np.mean([r['after']['z_extent'] for r in results])
        avg_v_before = np.mean([r['before']['voxel_count'] for r in results])
        avg_v_after = np.mean([r['after']['voxel_count'] for r in results])
        avg_pct_increase = np.mean([r['improvement']['pct_increase'] for r in results])
        floor_applied_count = sum(1 for r in results if r['after']['floor_applied'])

        print(f"\nProcessed: {len(results)} low-confidence cases")
        print(f"Average confidence: {np.mean([r['confidence'] for r in results]):.2f}")
        print(f"\nBEFORE (no boost/floor):")
        print(f"  Avg Z-extent: {avg_z_before:.1f} slices")
        print(f"  Avg voxels: {avg_v_before:,.0f}")
        print(f"\nAFTER (with boost+floor):")
        print(f"  Avg Z-extent: {avg_z_after:.1f} slices")
        print(f"  Avg voxels: {avg_v_after:,.0f}")
        print(f"\nIMPROVEMENT:")
        print(f"  Avg Z increase: +{avg_z_after - avg_z_before:.1f} slices")
        print(f"  Avg volume increase: +{avg_pct_increase:.1f}%")
        print(f"  Cases with floor applied: {floor_applied_count}/{len(results)}")

    # Save summary JSON
    summary = {
        'timestamp': timestamp,
        'config': {
            'n_samples': args.n_samples,
            'backbone': args.backbone,
            'threshold_method': args.threshold_method,
            'percentile': args.percentile,
            'num_slices': args.num_slices,
            'min_thickness_slices': args.min_thickness,
            'viz_thickness_boost': args.viz_boost,
            'max_confidence': args.max_confidence,
            'seed': args.seed,
            'device': args.device,
        },
        'summary': {
            'total_cases': len(results),
        },
        'results': results,
    }

    if results:
        summary['summary']['avg_confidence'] = float(np.mean([r['confidence'] for r in results]))
        summary['summary']['avg_z_before'] = float(avg_z_before)
        summary['summary']['avg_z_after'] = float(avg_z_after)
        summary['summary']['avg_volume_increase_pct'] = float(avg_pct_increase)
        summary['summary']['floor_applied_count'] = floor_applied_count

    summary_path = output_dir / 'summary.json'
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary saved: {summary_path}")

    # Create HTML index
    html_path = output_dir / 'index.html'
    html = f'''<!DOCTYPE html>
<html>
<head>
    <title>Thickness Boost Debug - {timestamp}</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 20px; background: #f5f5f5; }}
        h1 {{ color: #333; }}
        .summary {{ background: white; padding: 20px; border-radius: 8px; margin-bottom: 20px; }}
        .params {{ background: #e8f5e9; padding: 15px; border-radius: 5px; margin-bottom: 15px; }}
        .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(500px, 1fr)); gap: 20px; }}
        .card {{ background: white; border-radius: 8px; overflow: hidden; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
        .card img {{ width: 100%; height: auto; }}
        .card-info {{ padding: 10px; }}
        .improved {{ border: 3px solid #28a745; }}
    </style>
</head>
<body>
    <h1>Thickness Boost Debug</h1>
    <div class="summary">
        <div class="params">
            <strong>Parameters:</strong><br>
            min_thickness_slices = {args.min_thickness}<br>
            viz_thickness_boost = +{args.viz_boost * 100:.0f}%<br>
            max_confidence filter = {args.max_confidence}
        </div>
        <h2>Summary</h2>
        <p><strong>Timestamp:</strong> {timestamp}</p>
        <p><strong>Cases processed:</strong> {len(results)}</p>
'''

    if results:
        html += f'''
        <p><strong>Avg confidence:</strong> {np.mean([r["confidence"] for r in results]):.2f}</p>
        <p><strong>Avg Z-extent:</strong> {avg_z_before:.1f} → {avg_z_after:.1f} slices</p>
        <p><strong>Avg volume increase:</strong> +{avg_pct_increase:.1f}%</p>
        <p><strong>Floor applied:</strong> {floor_applied_count}/{len(results)} cases</p>
'''

    html += '''
    </div>
    <div class="grid">
'''

    for r in results:
        grid_name = Path(r['grid_path']).name
        html += f'''
        <div class="card improved">
            <img src="{grid_name}" alt="{r['image']}" loading="lazy">
            <div class="card-info">
                <strong>{r['image']}</strong><br>
                Confidence: {r['confidence']:.2f}<br>
                Z-extent: {r['before']['z_extent']} → {r['after']['z_extent']} slices<br>
                Volume: +{r['improvement']['pct_increase']:.1f}%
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
