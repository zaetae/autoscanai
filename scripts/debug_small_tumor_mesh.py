#!/usr/bin/env python3
"""
Debug Small Tumor Mesh Generation
=================================

Compares mesh generation with and without adaptive smoothing/decimation
for small tumor cases.

Shows:
- Before: Full smoothing (20 iterations, 0.1 factor)
- After: Adaptive smoothing (reduced for small tumors)
- Vertex/face counts for each
- 3D renders (if vtk available)

Output: logs/small_tumor_mesh_debug/<timestamp>/

Usage:
    python scripts/debug_small_tumor_mesh.py
    python scripts/debug_small_tumor_mesh.py --n-samples 10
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
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import warnings

CLASS_NAMES = ['glioma', 'meningioma', 'notumor', 'pituitary']


def compute_mesh_metrics(vertices: np.ndarray, faces: np.ndarray) -> dict:
    """
    Compute mesh quality metrics to show smoothing effects.

    - Surface area: Total mesh surface area
    - Roughness: Average deviation from local mean (higher = more detail)
    """
    if len(vertices) == 0 or len(faces) == 0:
        return {'surface_area': 0.0, 'roughness': 0.0, 'compactness': 0.0}

    # Compute surface area
    surface_area = 0.0
    for face in faces:
        v0, v1, v2 = vertices[face]
        # Cross product for triangle area
        edge1 = v1 - v0
        edge2 = v2 - v0
        cross = np.cross(edge1, edge2)
        area = 0.5 * np.linalg.norm(cross)
        surface_area += area

    # Compute roughness (average distance from centroid for each vertex to its neighbors)
    # Build adjacency from faces
    from collections import defaultdict
    adjacency = defaultdict(set)
    for face in faces:
        for i in range(3):
            for j in range(3):
                if i != j:
                    adjacency[face[i]].add(face[j])

    # Compute local smoothness: average deviation from neighbor mean
    deviations = []
    for v_idx, neighbors in adjacency.items():
        if len(neighbors) > 0:
            neighbor_verts = vertices[list(neighbors)]
            mean_pos = neighbor_verts.mean(axis=0)
            deviation = np.linalg.norm(vertices[v_idx] - mean_pos)
            deviations.append(deviation)

    roughness = np.mean(deviations) if deviations else 0.0

    # Compute compactness (ratio of volume to surface area)
    # Higher values = more spherical
    # Approximate volume using convex hull
    try:
        from scipy.spatial import ConvexHull
        hull = ConvexHull(vertices)
        volume = hull.volume
        # Isoperimetric quotient-like measure
        if surface_area > 0:
            compactness = (36 * np.pi * volume**2) / (surface_area**3)
        else:
            compactness = 0.0
    except Exception:
        compactness = 0.0

    return {
        'surface_area': float(surface_area),
        'roughness': float(roughness),
        'compactness': float(compactness),
    }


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
            selected = random.sample(images, min(per_class * 3, len(images)))
            samples.extend([(img, cls) for img in selected])

    random.shuffle(samples)
    return samples


def render_mesh_matplotlib(
    vertices: np.ndarray,
    faces: np.ndarray,
    ax,
    title: str = "",
    color: str = 'red',
    alpha: float = 0.7,
):
    """Render mesh using matplotlib 3D."""
    if len(vertices) == 0 or len(faces) == 0:
        ax.text(0.5, 0.5, 0.5, 'Empty Mesh', ha='center', va='center',
                transform=ax.transAxes, fontsize=12)
        ax.set_title(title)
        return

    # Create polygons for faces
    mesh_faces = []
    for face in faces:
        triangle = vertices[face]
        mesh_faces.append(triangle)

    # Create 3D polygon collection
    poly_collection = Poly3DCollection(
        mesh_faces,
        alpha=alpha,
        facecolor=color,
        edgecolor='darkred',
        linewidths=0.1,
    )

    ax.add_collection3d(poly_collection)

    # Set axis limits based on vertices
    if len(vertices) > 0:
        margin = 0.1
        x_min, x_max = vertices[:, 0].min(), vertices[:, 0].max()
        y_min, y_max = vertices[:, 1].min(), vertices[:, 1].max()
        z_min, z_max = vertices[:, 2].min(), vertices[:, 2].max()

        # Add margin
        x_range = x_max - x_min
        y_range = y_max - y_min
        z_range = z_max - z_min

        ax.set_xlim(x_min - margin * x_range, x_max + margin * x_range)
        ax.set_ylim(y_min - margin * y_range, y_max + margin * y_range)
        ax.set_zlim(z_min - margin * z_range, z_max + margin * z_range)

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title(title, fontsize=10, fontweight='bold')


def create_comparison_grid(
    original_img: np.ndarray,
    tumor_mask_2d: np.ndarray,
    mask_3d: np.ndarray,
    verts_before: np.ndarray,
    faces_before: np.ndarray,
    verts_after: np.ndarray,
    faces_after: np.ndarray,
    stats: dict,
    case_id: str,
    output_path: Path,
):
    """
    Create comparison grid showing before/after mesh generation.

    Layout (2 rows x 3 cols):
        Row 1: [Original MRI] [3D Mask XZ] [Stats Panel]
        Row 2: [Mesh BEFORE (full smoothing)] [Mesh AFTER (adaptive)] [Comparison]
    """
    fig = plt.figure(figsize=(16, 12))

    # Row 1, Col 1: Original MRI + 2D mask contour
    ax1 = fig.add_subplot(2, 3, 1)
    ax1.imshow(original_img, cmap='gray')
    if tumor_mask_2d.sum() > 0:
        ax1.contour(tumor_mask_2d, colors='red', linewidths=1.5, levels=[0.5])
    ax1.set_title(f'{case_id}\n2D Mask', fontsize=10, fontweight='bold')
    ax1.axis('off')

    # Row 1, Col 2: 3D mask XZ cross-section
    ax2 = fig.add_subplot(2, 3, 2)
    H, W, D = mask_3d.shape
    y_center = H // 2
    xz_slice = mask_3d[y_center, :, :].T
    ax2.imshow(xz_slice, cmap='Reds', aspect='auto', vmin=0, vmax=1)
    ax2.set_xlabel('X')
    ax2.set_ylabel('Z')
    ax2.set_title(f'3D Mask XZ (voxels={stats["voxels"]:,})', fontsize=10, fontweight='bold')

    # Row 1, Col 3: Stats panel
    ax3 = fig.add_subplot(2, 3, 3)
    ax3.axis('off')

    info_text = "MESH COMPARISON\n" + "=" * 30 + "\n\n"
    info_text += f"3D Mask Voxels: {stats['voxels']:,}\n\n"

    info_text += "BEFORE (full smoothing):\n"
    info_text += f"  Smooth iters: {stats['before_smooth_iters']}\n"
    info_text += f"  Smooth factor: {stats['before_smooth_factor']}\n"
    info_text += f"  Vertices: {stats['before_vertices']:,}\n"
    info_text += f"  Faces: {stats['before_faces']:,}\n"
    info_text += f"  Surface area: {stats['before_surface_area']:.1f}\n"
    info_text += f"  Roughness: {stats['before_roughness']:.4f}\n\n"

    info_text += "AFTER (adaptive):\n"
    info_text += f"  Smooth iters: {stats['after_smooth_iters']}\n"
    info_text += f"  Smooth factor: {stats['after_smooth_factor']}\n"
    info_text += f"  Vertices: {stats['after_vertices']:,}\n"
    info_text += f"  Faces: {stats['after_faces']:,}\n"
    info_text += f"  Surface area: {stats['after_surface_area']:.1f}\n"
    info_text += f"  Roughness: {stats['after_roughness']:.4f}\n\n"

    # Compute change
    info_text += "=" * 30 + "\n"
    if stats['before_surface_area'] > 0:
        area_change = (stats['after_surface_area'] - stats['before_surface_area']) / stats['before_surface_area'] * 100
        info_text += f"Area change: {area_change:+.1f}%\n"
    if stats['before_roughness'] > 0:
        rough_change = (stats['after_roughness'] - stats['before_roughness']) / stats['before_roughness'] * 100
        info_text += f"Roughness change: {rough_change:+.1f}%\n"
        info_text += "(+rough = more detail preserved)"

    # More roughness (detail) is better for small tumors
    box_color = 'lightgreen' if stats['after_roughness'] > stats['before_roughness'] else 'lightyellow'
    ax3.text(0.05, 0.95, info_text, transform=ax3.transAxes,
             fontsize=9, verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor=box_color, alpha=0.8))

    # Row 2, Col 1: Mesh BEFORE
    ax4 = fig.add_subplot(2, 3, 4, projection='3d')
    render_mesh_matplotlib(
        verts_before, faces_before, ax4,
        title=f'BEFORE: {len(verts_before):,} verts, {len(faces_before):,} faces',
        color='orange',
    )

    # Row 2, Col 2: Mesh AFTER
    ax5 = fig.add_subplot(2, 3, 5, projection='3d')
    render_mesh_matplotlib(
        verts_after, faces_after, ax5,
        title=f'AFTER: {len(verts_after):,} verts, {len(faces_after):,} faces',
        color='green',
    )

    # Row 2, Col 3: Bar comparison
    ax6 = fig.add_subplot(2, 3, 6)
    metrics = ['Vertices', 'Faces']
    before_vals = [stats['before_vertices'], stats['before_faces']]
    after_vals = [stats['after_vertices'], stats['after_faces']]

    x = np.arange(len(metrics))
    width = 0.35

    bars1 = ax6.bar(x - width/2, before_vals, width, label='Before', color='orange', edgecolor='black')
    bars2 = ax6.bar(x + width/2, after_vals, width, label='After', color='green', edgecolor='black')

    ax6.set_ylabel('Count')
    ax6.set_title('Vertex/Face Comparison', fontweight='bold')
    ax6.set_xticks(x)
    ax6.set_xticklabels(metrics)
    ax6.legend()

    # Add value labels
    for bar in bars1:
        height = bar.get_height()
        ax6.annotate(f'{int(height):,}',
                     xy=(bar.get_x() + bar.get_width() / 2, height),
                     xytext=(0, 3), textcoords="offset points",
                     ha='center', va='bottom', fontsize=8)
    for bar in bars2:
        height = bar.get_height()
        ax6.annotate(f'{int(height):,}',
                     xy=(bar.get_x() + bar.get_width() / 2, height),
                     xytext=(0, 3), textcoords="offset points",
                     ha='center', va='bottom', fontsize=8)

    fig.suptitle(
        f'Small Tumor Mesh Comparison: {case_id}\n'
        f'Voxels: {stats["voxels"]:,} | Adaptive smoothing preserves detail',
        fontsize=12, fontweight='bold', y=0.99
    )

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(output_path, dpi=120, bbox_inches='tight', facecolor='white')
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description='Debug small tumor mesh generation with adaptive smoothing'
    )
    parser.add_argument(
        '--n-samples', '-n',
        type=int,
        default=5,
        help='Number of small tumor samples to show (default: 5)'
    )
    parser.add_argument(
        '--backbone',
        type=str,
        default='resnet18',
        choices=['resnet18', 'resnet50'],
        help='Model backbone for GradCAM'
    )
    parser.add_argument(
        '--percentile',
        type=int,
        default=92,
        help='Percentile for threshold (default: 92, smaller masks)'
    )
    parser.add_argument(
        '--num-slices',
        type=int,
        default=64,
        help='Number of slices in 3D volume (default: 64)'
    )
    parser.add_argument(
        '--max-voxels',
        type=int,
        default=5000,
        help='Maximum voxel count to consider as small (default: 5000)'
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
    output_dir = ROOT / 'logs' / 'small_tumor_mesh_debug' / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("Small Tumor Mesh Debug (Adaptive Smoothing)")
    print("=" * 70)
    print(f"Output directory: {output_dir}")
    print(f"Max voxels for small tumor: {args.max_voxels}")
    print(f"Percentile threshold: {args.percentile}")
    print(f"Device: {args.device}")
    print()

    # Import modules
    print("Loading modules...")
    from tumor_mask_from_gradcam import GradCAMTumorMask
    from brain_3d_reconstructor import Brain3DReconstructor
    from sdf_tumor_extruder import SDFTumorExtruder
    from flying_edges_mesh import FlyingEdgesMeshGenerator

    # Initialize models
    print("Initializing models...")
    masker = GradCAMTumorMask(backbone=args.backbone, device=args.device)
    reconstructor = Brain3DReconstructor(device=args.device)
    extruder = SDFTumorExtruder()

    # Two mesh generators: before (no adaptive) and after (with adaptive)
    generator_before = FlyingEdgesMeshGenerator(
        smooth_iterations=20,
        smooth_factor=0.1,
        adaptive_for_small_tumors=False,  # Disabled - full smoothing
        verbose=True,
    )
    generator_after = FlyingEdgesMeshGenerator(
        smooth_iterations=20,
        smooth_factor=0.1,
        adaptive_for_small_tumors=True,  # Enabled - adaptive smoothing
        small_tumor_threshold=args.max_voxels,
        verbose=True,
    )

    # Sample images and compute actual 3D voxel counts
    print(f"\nSampling images and computing 3D voxel counts...")
    all_samples = sample_test_images(100, seed=args.seed)  # Sample more to find small tumors

    candidate_cases = []

    for img_path, gt_class in all_samples:
        if len(candidate_cases) >= args.n_samples * 5:  # Get more candidates
            break

        try:
            heatmap, cam_status = masker.generate_gradcam(img_path, debug=False)
            if cam_status['status'] != 'ok':
                continue

            # Generate 2D mask with higher percentile (smaller masks)
            tumor_mask_2d = masker.heatmap_to_mask(
                heatmap,
                threshold_method='percentile',
                percentile=args.percentile,
            )

            if tumor_mask_2d.sum() == 0:
                continue

            # Generate depth map and compute actual 3D voxels
            img_array, img_tensor = reconstructor.load_and_preprocess_image(str(img_path))
            depth_map = reconstructor.estimate_depth_map(img_tensor, use_heuristic=True)

            # Resize depth map if needed
            if depth_map.shape != tumor_mask_2d.shape:
                from skimage.transform import resize
                depth_map = resize(depth_map, tumor_mask_2d.shape, preserve_range=True).astype(np.float32)

            # Compute actual 3D mask
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mask_3d, _ = extruder.extrude(
                    tumor_mask_2d,
                    depth_map,
                    num_slices=args.num_slices,
                    confidence=cam_status['confidence'],
                    tumor_type=CLASS_NAMES[cam_status['pred_class']],
                    return_stats=True,
                )

            actual_voxels = int(mask_3d.sum())

            if actual_voxels > 0 and actual_voxels < args.max_voxels:
                candidate_cases.append((
                    img_path, gt_class,
                    cam_status['confidence'],
                    heatmap, cam_status,
                    actual_voxels
                ))
                print(f"  Found: {img_path.name} (actual voxels: {actual_voxels:,})")

        except Exception as e:
            continue

    # Sort by voxel count (smallest first) and take top n_samples
    candidate_cases.sort(key=lambda x: x[5])
    small_tumor_cases = candidate_cases[:args.n_samples]
    print(f"\nFound {len(small_tumor_cases)} small tumor cases (sorted by voxel count)")

    # Process cases
    results = []

    print(f"\nProcessing {len(small_tumor_cases)} cases...")
    for i, (img_path, gt_class, confidence, heatmap, cam_status, precomputed_voxels) in enumerate(small_tumor_cases):
        print(f"\n[{i+1}/{len(small_tumor_cases)}] {img_path.name}")

        try:
            # Load image
            original_img = np.array(Image.open(img_path).convert('L'))

            # Generate depth map
            img_array, img_tensor = reconstructor.load_and_preprocess_image(str(img_path))
            depth_map = reconstructor.estimate_depth_map(img_tensor, use_heuristic=True)

            # Generate 2D tumor mask
            tumor_mask_2d = masker.heatmap_to_mask(
                heatmap,
                threshold_method='percentile',
                percentile=args.percentile,
            )

            # Resize to match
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

            # Generate 3D mask
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mask_3d, extrude_stats = extruder.extrude(
                    tumor_mask_2d,
                    depth_map_resized,
                    num_slices=args.num_slices,
                    confidence=confidence,
                    tumor_type=pred_class,
                    return_stats=True,
                )

            voxel_count = int(mask_3d.sum())
            print(f"  3D voxels: {voxel_count:,}")

            if voxel_count == 0:
                print(f"  ✗ Empty 3D mask, skipping")
                continue

            # Generate mesh BEFORE (full smoothing)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result_before = generator_before.generate_mesh_with_metadata(
                    mask_3d.astype(np.float32),
                    iso_value=0.5,
                )

            # Generate mesh AFTER (adaptive smoothing)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result_after = generator_after.generate_mesh_with_metadata(
                    mask_3d.astype(np.float32),
                    iso_value=0.5,
                )

            # Compute mesh quality metrics
            metrics_before = compute_mesh_metrics(result_before.vertices, result_before.faces)
            metrics_after = compute_mesh_metrics(result_after.vertices, result_after.faces)

            print(f"  BEFORE: {result_before.n_vertices:,} verts, {result_before.n_faces:,} faces, "
                  f"area={metrics_before['surface_area']:.1f}, rough={metrics_before['roughness']:.4f}")
            print(f"  AFTER:  {result_after.n_vertices:,} verts, {result_after.n_faces:,} faces, "
                  f"area={metrics_after['surface_area']:.1f}, rough={metrics_after['roughness']:.4f}")

            # Determine what adaptive parameters were used
            if voxel_count < 200:
                after_iters, after_factor = 5, 0.02
            elif voxel_count < 500:
                after_iters, after_factor = 10, 0.05
            elif voxel_count < 1000:
                after_iters, after_factor = 15, 0.08
            else:
                after_iters, after_factor = 20, 0.1

            stats = {
                'voxels': voxel_count,
                'before_smooth_iters': 20,
                'before_smooth_factor': 0.1,
                'before_vertices': result_before.n_vertices,
                'before_faces': result_before.n_faces,
                'before_surface_area': metrics_before['surface_area'],
                'before_roughness': metrics_before['roughness'],
                'after_smooth_iters': after_iters,
                'after_smooth_factor': after_factor,
                'after_vertices': result_after.n_vertices,
                'after_faces': result_after.n_faces,
                'after_surface_area': metrics_after['surface_area'],
                'after_roughness': metrics_after['roughness'],
            }

            # Create comparison grid
            grid_path = output_dir / f'{i+1:02d}_{img_path.stem}_mesh_compare.png'
            create_comparison_grid(
                original_img=original_img_resized,
                tumor_mask_2d=tumor_mask_2d,
                mask_3d=mask_3d,
                verts_before=result_before.vertices,
                faces_before=result_before.faces,
                verts_after=result_after.vertices,
                faces_after=result_after.faces,
                stats=stats,
                case_id=img_path.stem,
                output_path=grid_path,
            )
            print(f"  Saved: {grid_path.name}")

            results.append({
                'image': img_path.name,
                'gt_class': gt_class,
                'pred_class': pred_class,
                'confidence': float(confidence),
                'voxels': voxel_count,
                'before': {
                    'smooth_iterations': 20,
                    'smooth_factor': 0.1,
                    'vertices': result_before.n_vertices,
                    'faces': result_before.n_faces,
                    'surface_area': metrics_before['surface_area'],
                    'roughness': metrics_before['roughness'],
                },
                'after': {
                    'smooth_iterations': after_iters,
                    'smooth_factor': after_factor,
                    'vertices': result_after.n_vertices,
                    'faces': result_after.n_faces,
                    'surface_area': metrics_after['surface_area'],
                    'roughness': metrics_after['roughness'],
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
        avg_voxels = np.mean([r['voxels'] for r in results])
        avg_verts_before = np.mean([r['before']['vertices'] for r in results])
        avg_verts_after = np.mean([r['after']['vertices'] for r in results])
        avg_faces_before = np.mean([r['before']['faces'] for r in results])
        avg_faces_after = np.mean([r['after']['faces'] for r in results])
        avg_area_before = np.mean([r['before']['surface_area'] for r in results])
        avg_area_after = np.mean([r['after']['surface_area'] for r in results])
        avg_rough_before = np.mean([r['before']['roughness'] for r in results])
        avg_rough_after = np.mean([r['after']['roughness'] for r in results])

        vert_change = (avg_verts_after - avg_verts_before) / avg_verts_before * 100 if avg_verts_before > 0 else 0
        face_change = (avg_faces_after - avg_faces_before) / avg_faces_before * 100 if avg_faces_before > 0 else 0
        area_change = (avg_area_after - avg_area_before) / avg_area_before * 100 if avg_area_before > 0 else 0
        rough_change = (avg_rough_after - avg_rough_before) / avg_rough_before * 100 if avg_rough_before > 0 else 0

        print(f"\nProcessed: {len(results)} small tumor cases")
        print(f"Average voxel count: {avg_voxels:.0f}")
        print(f"\nBEFORE (full smoothing, 20 iters, 0.1 factor):")
        print(f"  Avg vertices: {avg_verts_before:.0f}")
        print(f"  Avg faces: {avg_faces_before:.0f}")
        print(f"  Avg surface area: {avg_area_before:.1f}")
        print(f"  Avg roughness: {avg_rough_before:.4f}")
        print(f"\nAFTER (adaptive smoothing):")
        print(f"  Avg vertices: {avg_verts_after:.0f}")
        print(f"  Avg faces: {avg_faces_after:.0f}")
        print(f"  Avg surface area: {avg_area_after:.1f}")
        print(f"  Avg roughness: {avg_rough_after:.4f}")
        print(f"\nCHANGE:")
        print(f"  Vertex change: {vert_change:+.1f}%")
        print(f"  Face change: {face_change:+.1f}%")
        print(f"  Surface area change: {area_change:+.1f}%")
        print(f"  Roughness change: {rough_change:+.1f}% (+ = more detail preserved)")

    # Save summary JSON
    summary = {
        'timestamp': timestamp,
        'config': {
            'n_samples': args.n_samples,
            'backbone': args.backbone,
            'percentile': args.percentile,
            'num_slices': args.num_slices,
            'max_voxels': args.max_voxels,
            'seed': args.seed,
            'device': args.device,
        },
        'summary': {
            'total_cases': len(results),
        },
        'results': results,
    }

    if results:
        summary['summary']['avg_voxels'] = float(avg_voxels)
        summary['summary']['avg_verts_before'] = float(avg_verts_before)
        summary['summary']['avg_verts_after'] = float(avg_verts_after)
        summary['summary']['vertex_change_pct'] = float(vert_change)
        summary['summary']['face_change_pct'] = float(face_change)
        summary['summary']['avg_area_before'] = float(avg_area_before)
        summary['summary']['avg_area_after'] = float(avg_area_after)
        summary['summary']['area_change_pct'] = float(area_change)
        summary['summary']['avg_roughness_before'] = float(avg_rough_before)
        summary['summary']['avg_roughness_after'] = float(avg_rough_after)
        summary['summary']['roughness_change_pct'] = float(rough_change)

    summary_path = output_dir / 'summary.json'
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary saved: {summary_path}")

    # Create HTML index
    html_path = output_dir / 'index.html'
    html = f'''<!DOCTYPE html>
<html>
<head>
    <title>Small Tumor Mesh Debug - {timestamp}</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 20px; background: #f5f5f5; }}
        h1 {{ color: #333; }}
        .summary {{ background: white; padding: 20px; border-radius: 8px; margin-bottom: 20px; }}
        .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(500px, 1fr)); gap: 20px; }}
        .card {{ background: white; border-radius: 8px; overflow: hidden; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
        .card img {{ width: 100%; height: auto; }}
        .card-info {{ padding: 10px; }}
    </style>
</head>
<body>
    <h1>Small Tumor Mesh Debug - Adaptive Smoothing</h1>
    <div class="summary">
        <h2>Summary</h2>
        <p><strong>Timestamp:</strong> {timestamp}</p>
        <p><strong>Cases processed:</strong> {len(results)}</p>
'''

    if results:
        html += f'''
        <p><strong>Avg voxels:</strong> {avg_voxels:.0f}</p>
        <p><strong>Avg vertices:</strong> {avg_verts_before:.0f} → {avg_verts_after:.0f} ({vert_change:+.1f}%)</p>
        <p><strong>Avg faces:</strong> {avg_faces_before:.0f} → {avg_faces_after:.0f} ({face_change:+.1f}%)</p>
'''

    html += '''
    </div>
    <div class="grid">
'''

    for r in results:
        grid_name = Path(r['grid_path']).name
        html += f'''
        <div class="card">
            <img src="{grid_name}" alt="{r['image']}" loading="lazy">
            <div class="card-info">
                <strong>{r['image']}</strong><br>
                Voxels: {r['voxels']:,}<br>
                Vertices: {r['before']['vertices']:,} → {r['after']['vertices']:,}<br>
                Faces: {r['before']['faces']:,} → {r['after']['faces']:,}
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
