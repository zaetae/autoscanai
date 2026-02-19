#!/usr/bin/env python3
"""
Compare Geometry Sources Demo
==============================

Compares CAM-only vs CAM-guided-intensity segmentation approaches
for 3D tumor geometry generation. Outputs both meshes/volumes
side-by-side for visual comparison.

Usage:
    python scripts/compare_geometry_sources.py --case Te-gl_0001
    python scripts/compare_geometry_sources.py --case Te-pi_0234 --export-mesh
    python scripts/compare_geometry_sources.py --input data/volume.npy --outdir logs/geometry_compare

Output:
    - comparison_panel.png: Side-by-side orthogonal projections
    - cam_only_mask.npy: CAM-only tumor mask
    - intensity_mask.npy: CAM-guided intensity mask
    - metrics.json: Comparison metrics (IoU, Dice, voxel counts)
    - Optional: Both meshes as PLY files

Author: AutoScanAI Team
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Dict, Any, Tuple
from datetime import datetime

import numpy as np

# Project root
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cam_volume import (
    compute_cam_volume,
    SliceQualityFilter,
    SpacingMetadata,
    DEFAULT_CAM_THRESHOLD,
)
from cam_guided_intensity import (
    IntensitySegmentationConfig,
    segment_3d_intensity_in_cam,
    compare_geometry_sources,
)


def find_case_image(case_id: str) -> Optional[Path]:
    """Find test image for a case ID."""
    test_dir = ROOT / "data" / "Testing"
    if not test_dir.exists():
        return None

    for class_name in ['notumor', 'glioma', 'meningioma', 'pituitary']:
        class_dir = test_dir / class_name
        if not class_dir.exists():
            continue

        for ext in ['.jpg', '.png', '.jpeg']:
            candidate = class_dir / f"{case_id}{ext}"
            if candidate.exists():
                return candidate

        matches = list(class_dir.glob(f"{case_id}*"))
        if matches:
            return matches[0]

    return None


def create_demo_volume(image_path: Path, num_slices: int = 20) -> np.ndarray:
    """Create synthetic 3D volume from single 2D image."""
    from PIL import Image

    img = Image.open(image_path).convert('L')
    img_array = np.array(img).astype(np.float32) / 255.0
    h, w = img_array.shape

    volume = np.zeros((num_slices, h, w), dtype=np.float32)
    for i in range(num_slices):
        intensity_factor = 1.0 - 0.3 * abs(i - num_slices // 2) / (num_slices // 2)
        volume[i, :, :] = img_array * intensity_factor

    return volume


def create_cam_function(device: str = 'cpu', cam_method: str = 'gradcam'):
    """Create CAM function using trained model."""
    import torch
    from PIL import Image
    import torchvision.transforms as transforms

    from model_factory import load_model, get_checkpoint_path, BACKBONE
    from cam_methods import compute_cam

    ckpt_path = get_checkpoint_path(purpose='tumor_4class', backbone=BACKBONE)
    model, temperature, backbone = load_model(
        checkpoint_path=ckpt_path,
        num_classes=4,
        device=device,
    )
    model.eval()

    layer_module = model.layer4[-1]

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485], std=[0.229])
    ])

    def cam_function(slice_2d: np.ndarray) -> np.ndarray:
        if slice_2d.max() <= 1.0:
            slice_uint8 = (slice_2d * 255).astype(np.uint8)
        else:
            slice_uint8 = slice_2d.astype(np.uint8)

        img_pil = Image.fromarray(slice_uint8, mode='L').convert('RGB')
        img_tensor = transform(img_pil).unsqueeze(0).to(device)

        activations = []
        gradients = []

        def forward_hook(module, input, output):
            activations.clear()
            activations.append(output)

        def backward_hook(module, grad_input, grad_output):
            gradients.clear()
            gradients.append(grad_output[0])

        fh = layer_module.register_forward_hook(forward_hook)
        bh = layer_module.register_full_backward_hook(backward_hook)

        output = model(img_tensor)
        pred_class = output.argmax(dim=1).item()
        model.zero_grad()
        output[0, pred_class].backward()

        fh.remove()
        bh.remove()

        activation = activations[0].detach().cpu().numpy()[0]
        gradient = gradients[0].detach().cpu().numpy()[0]
        cam, _ = compute_cam(activation, gradient, method=cam_method, debug=False)

        from skimage.transform import resize as sk_resize
        cam_resized = sk_resize(cam, slice_2d.shape, order=3, preserve_range=True)
        return np.clip(cam_resized, 0, 1).astype(np.float32)

    return cam_function


def render_comparison_panel(
    volume: np.ndarray,
    cam_3d: np.ndarray,
    cam_mask: np.ndarray,
    intensity_mask: np.ndarray,
    output_path: Path,
    case_id: str = '',
    metrics: Optional[Dict] = None,
) -> None:
    """Render side-by-side comparison panel."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 4, figsize=(20, 15))

    # Row 1: Axial view (Z projection)
    axes[0, 0].imshow(volume.max(axis=0), cmap='gray')
    axes[0, 0].set_title('Volume MIP (Axial)', fontsize=12, fontweight='bold')
    axes[0, 0].axis('off')

    im = axes[0, 1].imshow(cam_3d.max(axis=0), cmap='jet', vmin=0, vmax=1)
    axes[0, 1].set_title('CAM MIP (Axial)', fontsize=12, fontweight='bold')
    axes[0, 1].axis('off')
    plt.colorbar(im, ax=axes[0, 1], fraction=0.046, pad=0.04)

    axes[0, 2].imshow(cam_mask.max(axis=0), cmap='Reds', vmin=0, vmax=1)
    axes[0, 2].set_title(f'CAM-Only Mask (Axial)\n{cam_mask.sum():,} voxels', fontsize=11, fontweight='bold')
    axes[0, 2].axis('off')

    axes[0, 3].imshow(intensity_mask.max(axis=0), cmap='Blues', vmin=0, vmax=1)
    axes[0, 3].set_title(f'Intensity Mask (Axial)\n{intensity_mask.sum():,} voxels', fontsize=11, fontweight='bold')
    axes[0, 3].axis('off')

    # Row 2: Coronal view (Y projection)
    axes[1, 0].imshow(volume.max(axis=1), cmap='gray')
    axes[1, 0].set_title('Volume MIP (Coronal)', fontsize=12, fontweight='bold')
    axes[1, 0].axis('off')

    axes[1, 1].imshow(cam_3d.max(axis=1), cmap='jet', vmin=0, vmax=1)
    axes[1, 1].set_title('CAM MIP (Coronal)', fontsize=12, fontweight='bold')
    axes[1, 1].axis('off')

    axes[1, 2].imshow(cam_mask.max(axis=1), cmap='Reds', vmin=0, vmax=1)
    axes[1, 2].set_title('CAM-Only Mask (Coronal)', fontsize=11, fontweight='bold')
    axes[1, 2].axis('off')

    axes[1, 3].imshow(intensity_mask.max(axis=1), cmap='Blues', vmin=0, vmax=1)
    axes[1, 3].set_title('Intensity Mask (Coronal)', fontsize=11, fontweight='bold')
    axes[1, 3].axis('off')

    # Row 3: Sagittal view (X projection) + Overlay + Metrics
    axes[2, 0].imshow(volume.max(axis=2), cmap='gray')
    axes[2, 0].set_title('Volume MIP (Sagittal)', fontsize=12, fontweight='bold')
    axes[2, 0].axis('off')

    axes[2, 1].imshow(cam_3d.max(axis=2), cmap='jet', vmin=0, vmax=1)
    axes[2, 1].set_title('CAM MIP (Sagittal)', fontsize=12, fontweight='bold')
    axes[2, 1].axis('off')

    # Overlay comparison (axial middle slice)
    mid_slice = volume.shape[0] // 2
    axes[2, 2].imshow(volume[mid_slice], cmap='gray')
    # Overlay both masks with different colors
    cam_overlay = np.zeros((*volume[mid_slice].shape, 4))
    cam_overlay[cam_mask[mid_slice] > 0] = [1, 0, 0, 0.4]  # Red for CAM-only
    intensity_overlay = np.zeros((*volume[mid_slice].shape, 4))
    intensity_overlay[intensity_mask[mid_slice] > 0] = [0, 0, 1, 0.4]  # Blue for intensity
    axes[2, 2].imshow(cam_overlay)
    axes[2, 2].imshow(intensity_overlay)
    axes[2, 2].set_title(f'Overlay (Slice {mid_slice})\nRed=CAM, Blue=Intensity', fontsize=11, fontweight='bold')
    axes[2, 2].axis('off')

    # Metrics panel
    axes[2, 3].axis('off')
    if metrics:
        metrics_text = f"""Comparison Metrics:

CAM-Only:
  Voxels: {metrics['cam_voxels']:,}

CAM-Guided Intensity:
  Voxels: {metrics['intensity_voxels']:,}

Overlap:
  IoU: {metrics['iou']:.3f}
  Dice: {metrics['dice']:.3f}
  Intersection: {metrics['intersection']:,}
  Union: {metrics['union']:,}

Ratio (Intensity/CAM): {metrics['intensity_voxels'] / max(metrics['cam_voxels'], 1):.2f}
"""
        axes[2, 3].text(0.1, 0.9, metrics_text, transform=axes[2, 3].transAxes,
                       fontsize=11, verticalalignment='top', fontfamily='monospace',
                       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        axes[2, 3].set_title('Comparison Metrics', fontsize=12, fontweight='bold')

    # Main title
    title = "Geometry Source Comparison"
    if case_id:
        title += f": {case_id}"
    fig.suptitle(title, fontsize=16, fontweight='bold', y=0.98)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"Saved comparison panel: {output_path}")


def export_mesh_ply(
    mask_3d: np.ndarray,
    output_path: Path,
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> bool:
    """Export mask as PLY mesh using marching cubes."""
    try:
        from skimage import measure
    except ImportError:
        print("Warning: skimage not available for mesh export")
        return False

    if mask_3d.sum() == 0:
        print(f"Warning: No voxels to export for {output_path}")
        return False

    try:
        verts, faces, normals, values = measure.marching_cubes(
            mask_3d.astype(float),
            level=0.5,
            spacing=spacing,
        )

        with open(output_path, 'w') as f:
            f.write("ply\n")
            f.write("format ascii 1.0\n")
            f.write(f"element vertex {len(verts)}\n")
            f.write("property float x\n")
            f.write("property float y\n")
            f.write("property float z\n")
            f.write("property float nx\n")
            f.write("property float ny\n")
            f.write("property float nz\n")
            f.write(f"element face {len(faces)}\n")
            f.write("property list uchar int vertex_indices\n")
            f.write("end_header\n")

            for v, n in zip(verts, normals):
                f.write(f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f} {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}\n")

            for face in faces:
                f.write(f"3 {face[0]} {face[1]} {face[2]}\n")

        print(f"Saved mesh: {output_path} ({len(verts)} vertices, {len(faces)} faces)")
        return True

    except Exception as e:
        print(f"Error exporting mesh: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(
        description='Compare CAM-only vs CAM-guided intensity geometry sources'
    )

    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        '--case',
        type=str,
        help='Case ID for demo'
    )
    input_group.add_argument(
        '--input',
        type=Path,
        help='Path to 3D volume file (.npy)'
    )

    parser.add_argument(
        '--outdir',
        type=Path,
        default=None,
        help='Output directory (default: logs/geometry_compare)'
    )
    parser.add_argument(
        '--threshold',
        type=float,
        default=DEFAULT_CAM_THRESHOLD,
        help=f'CAM threshold (default={DEFAULT_CAM_THRESHOLD})'
    )
    parser.add_argument(
        '--intensity-method',
        type=str,
        default='otsu',
        choices=['otsu', 'adaptive', 'percentile'],
        help='Intensity thresholding method'
    )
    parser.add_argument(
        '--cam-method',
        type=str,
        default='gradcam',
        choices=['gradcam', 'gradcampp', 'layercam'],
        help='CAM method'
    )
    parser.add_argument(
        '--export-mesh',
        action='store_true',
        help='Export both meshes as PLY'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cpu',
        choices=['cpu', 'cuda'],
        help='Device to use'
    )
    parser.add_argument(
        '--demo-slices',
        type=int,
        default=20,
        help='Number of slices for demo'
    )

    args = parser.parse_args()

    # Determine output directory
    if args.outdir:
        outdir = args.outdir
    else:
        outdir = ROOT / "logs" / "geometry_compare"
    outdir.mkdir(parents=True, exist_ok=True)

    case_id = ''

    print("=" * 70)
    print("GEOMETRY SOURCE COMPARISON")
    print("=" * 70)

    # Load or create volume
    if args.case:
        case_id = args.case
        image_path = find_case_image(case_id)
        if image_path is None:
            print(f"Error: Could not find image for case '{case_id}'")
            return 1
        print(f"Creating demo volume from: {image_path}")
        volume = create_demo_volume(image_path, args.demo_slices)
    else:
        print(f"Loading volume from: {args.input}")
        volume = np.load(args.input)
        case_id = args.input.stem

    print(f"Volume shape: {volume.shape}")
    print(f"Threshold: {args.threshold}")
    print(f"CAM method: {args.cam_method}")
    print(f"Intensity method: {args.intensity_method}")
    print()

    # Create CAM function
    print("Loading model...")
    cam_function = create_cam_function(args.device, args.cam_method)

    # Compute 3D CAM volume
    print("\nComputing 3D CAM volume...")
    result = compute_cam_volume(
        volume,
        spacing=SpacingMetadata.unknown(),
        cam_function=cam_function,
        threshold=args.threshold,
        apply_morphology=True,
        print_output=True,
    )

    cam_3d = result.cam_3d
    cam_mask = result.tumor_mask_3d

    # Compute intensity-guided segmentation
    print("\n" + "=" * 70)
    print("CAM-GUIDED INTENSITY SEGMENTATION")
    print("=" * 70)

    intensity_config = IntensitySegmentationConfig(
        cam_threshold=args.threshold,
        intensity_method=args.intensity_method,
        region_growing=True,
    )

    intensity_mask, intensity_info = segment_3d_intensity_in_cam(
        volume,
        cam_3d,
        config=intensity_config,
        per_slice=True,
    )

    # Compute comparison metrics
    intersection = (cam_mask & intensity_mask).sum()
    union = (cam_mask | intensity_mask).sum()
    cam_voxels = int(cam_mask.sum())
    intensity_voxels = int(intensity_mask.sum())

    metrics = {
        'cam_voxels': cam_voxels,
        'intensity_voxels': intensity_voxels,
        'intersection': int(intersection),
        'union': int(union),
        'iou': float(intersection / max(union, 1)),
        'dice': float(2 * intersection / max(cam_voxels + intensity_voxels, 1)),
    }

    print(f"\nComparison Metrics:")
    print(f"  CAM-Only voxels: {metrics['cam_voxels']:,}")
    print(f"  Intensity voxels: {metrics['intensity_voxels']:,}")
    print(f"  IoU: {metrics['iou']:.3f}")
    print(f"  Dice: {metrics['dice']:.3f}")

    # Save outputs
    print("\n" + "=" * 70)
    print("SAVING OUTPUTS")
    print("=" * 70)

    # Save masks
    cam_mask_path = outdir / f"{case_id}_cam_only_mask.npy"
    np.save(cam_mask_path, cam_mask)
    print(f"Saved CAM-only mask: {cam_mask_path}")

    intensity_mask_path = outdir / f"{case_id}_intensity_mask.npy"
    np.save(intensity_mask_path, intensity_mask)
    print(f"Saved intensity mask: {intensity_mask_path}")

    # Save CAM volume
    cam_path = outdir / f"{case_id}_cam_3d.npy"
    np.save(cam_path, cam_3d)
    print(f"Saved CAM volume: {cam_path}")

    # Render comparison panel
    panel_path = outdir / f"{case_id}_comparison_panel.png"
    render_comparison_panel(
        volume, cam_3d, cam_mask, intensity_mask,
        panel_path, case_id, metrics
    )

    # Save metrics JSON
    metrics_path = outdir / f"{case_id}_metrics.json"
    metrics_data = {
        'timestamp': datetime.now().isoformat(),
        'case_id': case_id,
        'volume_shape': list(volume.shape),
        'threshold': args.threshold,
        'cam_method': args.cam_method,
        'intensity_method': args.intensity_method,
        'comparison_metrics': metrics,
        'intensity_segmentation_info': intensity_info,
    }
    with open(metrics_path, 'w') as f:
        json.dump(metrics_data, f, indent=2)
    print(f"Saved metrics: {metrics_path}")

    # Export meshes
    if args.export_mesh:
        print("\nExporting meshes...")
        cam_mesh_path = outdir / f"{case_id}_mesh_cam_only.ply"
        export_mesh_ply(cam_mask, cam_mesh_path)

        intensity_mesh_path = outdir / f"{case_id}_mesh_intensity.ply"
        export_mesh_ply(intensity_mask, intensity_mesh_path)

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"CAM-only: {metrics['cam_voxels']:,} voxels")
    print(f"Intensity-guided: {metrics['intensity_voxels']:,} voxels")
    print(f"Overlap (IoU): {metrics['iou']:.3f}")
    print(f"Overlap (Dice): {metrics['dice']:.3f}")
    print(f"Output directory: {outdir}")

    print("\nDone!")
    return 0


if __name__ == '__main__':
    sys.exit(main())
