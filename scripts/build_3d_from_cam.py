#!/usr/bin/env python3
"""
Build 3D Volume from CAM Slices
================================

Builds a 3D tumor volume from 2D CAM heatmaps by:
1. Loading MRI slices from a directory or NIfTI file
2. Computing GradCAM for each slice
3. Filtering slices based on quality metrics
4. Stacking into 3D volume with threshold/morphology
5. Optionally generating mesh via marching cubes

Slice filtering criteria:
- confidence >= --min-conf (default 0.8)
- peakiness >= --min-peakiness (default 2.0)
- coverage <= --max-coverage (default 0.25)
- entropy <= --max-entropy (default 12.0)

Output:
- volume.npy: 3D CAM volume
- tumor_mask.npy: Binary tumor mask
- volume_preview.png: 3 orthogonal projections
- filter_report.json: Kept/removed slices with reasons
- Optional: tumor_mesh.ply (if marching cubes available)

Usage:
    python scripts/build_3d_from_cam.py --input data/volume.npy --outdir logs/3d_output
    python scripts/build_3d_from_cam.py --input-dir data/slices/ --min-conf 0.85 --min-peakiness 2.5
    python scripts/build_3d_from_cam.py --case Te-gl_0001 --export-mesh

Author: AutoScanAI Team
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Dict, Any, Tuple, List
from datetime import datetime

import numpy as np

# Project root
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cam_volume import (
    compute_cam_volume,
    SliceQualityFilter,
    SpacingMetadata,
    DEFAULT_MIN_CONFIDENCE,
    DEFAULT_MIN_PEAKINESS,
    DEFAULT_MAX_COVERAGE,
    DEFAULT_MAX_ENTROPY,
    DEFAULT_CAM_THRESHOLD,
)
from cam_postprocess import ThresholdConfig
from cam_guided_intensity import (
    GEOMETRY_SOURCES,
    IntensitySegmentationConfig,
    segment_3d_intensity_in_cam,
    parse_intensity_config_args,
    intensity_config_from_args,
)


def find_case_slices(case_id: str) -> Optional[Path]:
    """Find test image for a case ID (for demo purposes)."""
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


def load_volume_from_slices(slice_dir: Path, z_axis: int = 0) -> Tuple[np.ndarray, int]:
    """
    Load 3D volume from directory of slice images.

    Returns:
        (volume_3d, num_slices)
    """
    from PIL import Image

    # Find all images
    extensions = ['*.png', '*.jpg', '*.jpeg', '*.tif', '*.tiff']
    slice_files = []
    for ext in extensions:
        slice_files.extend(sorted(slice_dir.glob(ext)))

    if not slice_files:
        raise ValueError(f"No image files found in {slice_dir}")

    # Load first slice to get dimensions
    first_slice = np.array(Image.open(slice_files[0]).convert('L'))
    h, w = first_slice.shape

    # Initialize volume
    num_slices = len(slice_files)
    volume = np.zeros((num_slices, h, w), dtype=np.float32)

    # Load all slices
    for i, path in enumerate(slice_files):
        img = Image.open(path).convert('L')
        volume[i, :, :] = np.array(img).astype(np.float32) / 255.0

    return volume, num_slices


def load_volume_from_npy(npy_path: Path) -> Tuple[np.ndarray, int]:
    """Load 3D volume from numpy file."""
    volume = np.load(npy_path)
    if volume.ndim != 3:
        raise ValueError(f"Expected 3D array, got {volume.ndim}D")
    return volume, volume.shape[0]


def create_demo_volume_from_image(image_path: Path, num_slices: int = 20) -> np.ndarray:
    """
    Create a synthetic 3D volume from a single 2D image for demo purposes.

    Simulates a volume by scaling the image intensity across slices.
    """
    from PIL import Image

    img = Image.open(image_path).convert('L')
    img_array = np.array(img).astype(np.float32) / 255.0
    h, w = img_array.shape

    # Create volume with varying intensity
    volume = np.zeros((num_slices, h, w), dtype=np.float32)
    for i in range(num_slices):
        # Simulate tumor being more visible in middle slices
        intensity_factor = 1.0 - 0.3 * abs(i - num_slices // 2) / (num_slices // 2)
        volume[i, :, :] = img_array * intensity_factor

    return volume


def create_cam_function(device: str = 'cpu', cam_method: str = 'gradcam'):
    """
    Create CAM function that uses the trained model.

    Returns a function: cam_function(slice_2d) -> cam_2d
    """
    import torch
    from PIL import Image
    import torchvision.transforms as transforms

    from model_factory import load_model, get_checkpoint_path, BACKBONE
    from cam_methods import compute_cam

    # Load model once
    ckpt_path = get_checkpoint_path(purpose='tumor_4class', backbone=BACKBONE)
    model, temperature, backbone = load_model(
        checkpoint_path=ckpt_path,
        num_classes=4,
        device=device,
    )
    model.eval()

    # Get target layer
    layer_module = model.layer4[-1]

    # Preprocessing transform
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485], std=[0.229])
    ])

    def cam_function(slice_2d: np.ndarray) -> np.ndarray:
        """Compute CAM for a single 2D slice."""
        # Convert to PIL and preprocess
        if slice_2d.max() <= 1.0:
            slice_uint8 = (slice_2d * 255).astype(np.uint8)
        else:
            slice_uint8 = slice_2d.astype(np.uint8)

        img_pil = Image.fromarray(slice_uint8, mode='L').convert('RGB')
        img_tensor = transform(img_pil).unsqueeze(0).to(device)

        # Setup hooks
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

        # Forward pass
        output = model(img_tensor)
        pred_class = output.argmax(dim=1).item()

        # Backward pass
        model.zero_grad()
        output[0, pred_class].backward()

        fh.remove()
        bh.remove()

        # Compute CAM
        activation = activations[0].detach().cpu().numpy()[0]
        gradient = gradients[0].detach().cpu().numpy()[0]
        cam, _ = compute_cam(activation, gradient, method=cam_method, debug=False)

        # Resize to match input slice
        from skimage.transform import resize as sk_resize
        cam_resized = sk_resize(cam, slice_2d.shape, order=3, preserve_range=True)
        cam_resized = np.clip(cam_resized, 0, 1).astype(np.float32)

        return cam_resized

    return cam_function


def create_confidence_function(device: str = 'cpu'):
    """
    Create confidence function that returns model confidence per slice.

    Returns a function: confidence_function(slice_2d) -> float
    """
    import torch
    from PIL import Image
    import torchvision.transforms as transforms

    from model_factory import load_model, get_checkpoint_path, BACKBONE

    # Load model once
    ckpt_path = get_checkpoint_path(purpose='tumor_4class', backbone=BACKBONE)
    model, temperature, backbone = load_model(
        checkpoint_path=ckpt_path,
        num_classes=4,
        device=device,
    )
    model.eval()
    temperature = temperature if temperature is not None else 1.0

    # Preprocessing transform
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485], std=[0.229])
    ])

    def confidence_function(slice_2d: np.ndarray) -> float:
        """Compute model confidence for a single slice."""
        # Convert to PIL and preprocess
        if slice_2d.max() <= 1.0:
            slice_uint8 = (slice_2d * 255).astype(np.uint8)
        else:
            slice_uint8 = slice_2d.astype(np.uint8)

        img_pil = Image.fromarray(slice_uint8, mode='L').convert('RGB')
        img_tensor = transform(img_pil).unsqueeze(0).to(device)

        with torch.no_grad():
            output = model(img_tensor)
            probs = torch.softmax(output / temperature, dim=1)
            confidence = probs.max().item()

        return confidence

    return confidence_function


def render_volume_preview(
    cam_3d: np.ndarray,
    tumor_mask_3d: np.ndarray,
    output_path: Path,
    title: str = "3D Volume Preview",
) -> None:
    """Render 3 orthogonal MIP projections."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # Row 1: CAM projections
    for i, (ax, axis_name, axis) in enumerate(zip(
        axes[0], ['Axial (Z)', 'Coronal (Y)', 'Sagittal (X)'], [0, 1, 2]
    )):
        projection = cam_3d.max(axis=axis)
        im = ax.imshow(projection, cmap='jet', vmin=0, vmax=1)
        ax.set_title(f"CAM MIP - {axis_name}", fontsize=12, fontweight='bold')
        ax.axis('off')
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Row 2: Mask projections
    for i, (ax, axis_name, axis) in enumerate(zip(
        axes[1], ['Axial (Z)', 'Coronal (Y)', 'Sagittal (X)'], [0, 1, 2]
    )):
        projection = tumor_mask_3d.max(axis=axis)
        ax.imshow(projection, cmap='gray', vmin=0, vmax=1)
        ax.set_title(f"Mask MIP - {axis_name}", fontsize=12, fontweight='bold')
        ax.axis('off')

        # Add tumor extent info
        if projection.sum() > 0:
            extent = (projection > 0).sum()
            ax.text(0.02, 0.98, f"Extent: {extent}px",
                   transform=ax.transAxes, fontsize=9, verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    fig.suptitle(title, fontsize=14, fontweight='bold', y=0.98)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"Saved preview: {output_path}")


def export_mesh_ply(
    tumor_mask_3d: np.ndarray,
    output_path: Path,
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    smooth_iterations: int = 10,
) -> bool:
    """
    Export tumor mask as PLY mesh using marching cubes.

    Returns True if successful, False otherwise.
    """
    try:
        from skimage import measure
    except ImportError:
        print("Warning: skimage not available for mesh export")
        return False

    if tumor_mask_3d.sum() == 0:
        print("Warning: No tumor voxels to export as mesh")
        return False

    try:
        # Marching cubes
        verts, faces, normals, values = measure.marching_cubes(
            tumor_mask_3d,
            level=0.5,
            spacing=spacing,
        )

        # Simple PLY export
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

            # Vertices with normals
            for v, n in zip(verts, normals):
                f.write(f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f} {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}\n")

            # Faces
            for face in faces:
                f.write(f"3 {face[0]} {face[1]} {face[2]}\n")

        print(f"Saved mesh: {output_path} ({len(verts)} vertices, {len(faces)} faces)")
        return True

    except Exception as e:
        print(f"Error exporting mesh: {e}")
        return False


def print_filter_report(result, case_id: str = '') -> None:
    """Print slice filtering report."""
    summary = result.slice_filter_summary
    if summary is None:
        print("\nNo slice filtering applied")
        return

    print("\n" + "=" * 80)
    print(f"SLICE FILTER REPORT{f': {case_id}' if case_id else ''}")
    print("=" * 80)

    print(f"\nFilter Configuration:")
    cfg = summary.filter_config
    print(f"  min_confidence: {cfg.min_confidence}")
    print(f"  min_peakiness: {cfg.min_peakiness}")
    print(f"  max_coverage: {cfg.max_coverage}")
    print(f"  max_entropy: {cfg.max_entropy}")

    print(f"\nSummary:")
    print(f"  Total slices: {summary.total_slices}")
    print(f"  Kept slices: {summary.kept_slices}")
    print(f"  Removed slices: {summary.removed_slices}")

    if summary.kept_indices:
        print(f"\nKept indices: {summary.kept_indices}")

    if summary.removed_indices:
        print(f"\nRemoved slices with reasons:")
        for fr in summary.filter_results:
            if not fr.passed:
                reasons = ', '.join(fr.rejection_reasons)
                print(f"  Slice {fr.slice_index}: {reasons}")

    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(
        description='Build 3D tumor volume from CAM slices with quality filtering'
    )

    # Input options
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        '--input',
        type=Path,
        help='Path to 3D volume file (.npy or .nii)'
    )
    input_group.add_argument(
        '--input-dir',
        type=Path,
        help='Directory containing slice images'
    )
    input_group.add_argument(
        '--case',
        type=str,
        help='Case ID for demo (creates synthetic volume from single image)'
    )

    # Output options
    parser.add_argument(
        '--outdir',
        type=Path,
        default=None,
        help='Output directory (default: logs/3d_build)'
    )
    parser.add_argument(
        '--prefix',
        type=str,
        default='tumor',
        help='Output file prefix'
    )

    # Slice filtering options
    parser.add_argument(
        '--min-conf',
        type=float,
        default=DEFAULT_MIN_CONFIDENCE,
        help=f'Minimum confidence threshold (default={DEFAULT_MIN_CONFIDENCE})'
    )
    parser.add_argument(
        '--min-peakiness',
        type=float,
        default=DEFAULT_MIN_PEAKINESS,
        help=f'Minimum peakiness threshold (default={DEFAULT_MIN_PEAKINESS})'
    )
    parser.add_argument(
        '--max-coverage',
        type=float,
        default=DEFAULT_MAX_COVERAGE,
        help=f'Maximum coverage threshold (default={DEFAULT_MAX_COVERAGE})'
    )
    parser.add_argument(
        '--max-entropy',
        type=float,
        default=DEFAULT_MAX_ENTROPY,
        help=f'Maximum entropy threshold (default={DEFAULT_MAX_ENTROPY})'
    )
    parser.add_argument(
        '--disable-filter',
        action='store_true',
        help='Disable slice quality filtering'
    )

    # Threshold options
    parser.add_argument(
        '--threshold',
        type=float,
        default=DEFAULT_CAM_THRESHOLD,
        help=f'CAM threshold (default={DEFAULT_CAM_THRESHOLD})'
    )
    parser.add_argument(
        '--threshold-mode',
        type=str,
        default='fixed',
        choices=['fixed', 'percentile', 'otsu', 'target_coverage'],
        help='Threshold mode'
    )

    # Geometry source options
    parse_intensity_config_args(parser)

    # Mesh export
    parser.add_argument(
        '--export-mesh',
        action='store_true',
        help='Export tumor mesh as PLY'
    )

    # Other options
    parser.add_argument(
        '--cam-method',
        type=str,
        default='gradcam',
        choices=['gradcam', 'gradcampp', 'layercam'],
        help='CAM method to use'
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
        help='Number of slices for demo mode (default=20)'
    )

    args = parser.parse_args()

    # Determine output directory
    if args.outdir:
        outdir = args.outdir
    else:
        outdir = ROOT / "logs" / "3d_build"
    outdir.mkdir(parents=True, exist_ok=True)

    case_id = ''

    # Load or create volume
    print("=" * 70)
    print("BUILD 3D FROM CAM")
    print("=" * 70)

    if args.input:
        print(f"Loading volume from: {args.input}")
        if args.input.suffix == '.npy':
            volume, num_slices = load_volume_from_npy(args.input)
        else:
            raise ValueError(f"Unsupported format: {args.input.suffix}")
        case_id = args.input.stem

    elif args.input_dir:
        print(f"Loading slices from: {args.input_dir}")
        volume, num_slices = load_volume_from_slices(args.input_dir)
        case_id = args.input_dir.name

    elif args.case:
        case_id = args.case
        image_path = find_case_slices(case_id)
        if image_path is None:
            print(f"Error: Could not find image for case '{case_id}'")
            return 1
        print(f"Creating demo volume from: {image_path}")
        print(f"  (Synthetic {args.demo_slices} slices)")
        volume = create_demo_volume_from_image(image_path, args.demo_slices)
        num_slices = args.demo_slices

    print(f"Volume shape: {volume.shape}")
    print(f"Num slices: {num_slices}")

    # Create slice filter
    if args.disable_filter:
        slice_filter = SliceQualityFilter.disabled()
        print("\nSlice filtering: DISABLED")
    else:
        slice_filter = SliceQualityFilter(
            min_confidence=args.min_conf,
            min_peakiness=args.min_peakiness,
            max_coverage=args.max_coverage,
            max_entropy=args.max_entropy,
            enabled=True,
        )
        print(f"\nSlice filtering: ENABLED")
        print(f"  min_confidence: {args.min_conf}")
        print(f"  min_peakiness: {args.min_peakiness}")
        print(f"  max_coverage: {args.max_coverage}")
        print(f"  max_entropy: {args.max_entropy}")

    print(f"\nThreshold: {args.threshold} (mode={args.threshold_mode})")
    print(f"CAM method: {args.cam_method}")
    print(f"Geometry source: {args.geometry_source}")
    print(f"Device: {args.device}")
    print()

    # Create CAM and confidence functions
    print("Loading model...")
    cam_function = create_cam_function(args.device, args.cam_method)
    confidence_function = create_confidence_function(args.device)

    # Compute 3D CAM volume
    print("\nComputing 3D CAM volume...")
    result = compute_cam_volume(
        volume,
        spacing=SpacingMetadata.unknown(),  # TODO: support actual spacing
        cam_function=cam_function,
        confidence_function=confidence_function,
        threshold=args.threshold,
        threshold_method=args.threshold_mode,
        slice_quality_filter=slice_filter,
        apply_morphology=True,
        output_dir=None,  # We'll save manually
        print_output=True,
    )

    # Apply alternative geometry source if requested
    intensity_info = None
    if args.geometry_source == 'cam_guided_intensity':
        print("\n" + "=" * 70)
        print("CAM-GUIDED INTENSITY SEGMENTATION")
        print("=" * 70)

        intensity_config = intensity_config_from_args(args, cam_threshold=args.threshold)
        print(f"Intensity method: {intensity_config.intensity_method}")
        print(f"Region growing: {intensity_config.region_growing}")
        print(f"Seed percentile: {intensity_config.seed_percentile}")

        # Run intensity-based segmentation using CAM as guide
        intensity_mask, intensity_info = segment_3d_intensity_in_cam(
            volume,
            result.cam_3d,
            config=intensity_config,
            per_slice=True,
        )

        # Replace CAM-only mask with intensity-guided mask
        cam_only_voxels = result.tumor_mask_3d.sum()
        intensity_voxels = intensity_mask.sum()

        print(f"\nGeometry comparison:")
        print(f"  CAM-only voxels: {cam_only_voxels:,}")
        print(f"  Intensity-guided voxels: {intensity_voxels:,}")
        print(f"  Ratio: {intensity_voxels / max(cam_only_voxels, 1):.2f}")

        # Store both masks
        cam_only_mask = result.tumor_mask_3d.copy()
        result.tumor_mask_3d = intensity_mask

    # Print filter report
    print_filter_report(result, case_id)

    # Save outputs
    print("\n" + "=" * 70)
    print("SAVING OUTPUTS")
    print("=" * 70)

    # Save CAM volume
    cam_path = outdir / f"{args.prefix}_cam_3d.npy"
    np.save(cam_path, result.cam_3d)
    print(f"Saved CAM volume: {cam_path}")

    # Save tumor mask (final - either CAM-only or intensity-guided)
    mask_path = outdir / f"{args.prefix}_mask_3d.npy"
    np.save(mask_path, result.tumor_mask_3d)
    print(f"Saved tumor mask ({args.geometry_source}): {mask_path}")

    # If using intensity-guided, also save CAM-only mask for comparison
    if args.geometry_source == 'cam_guided_intensity':
        cam_only_path = outdir / f"{args.prefix}_mask_cam_only.npy"
        np.save(cam_only_path, cam_only_mask)
        print(f"Saved CAM-only mask: {cam_only_path}")

    # Save preview
    preview_path = outdir / f"{args.prefix}_preview.png"
    title_suffix = f" ({args.geometry_source})"
    render_volume_preview(
        result.cam_3d,
        result.tumor_mask_3d,
        preview_path,
        title=f"3D Volume Preview: {case_id}{title_suffix}" if case_id else f"3D Volume Preview{title_suffix}"
    )

    # Save filter report
    report_path = outdir / f"{args.prefix}_report.json"
    report_data = {
        'timestamp': datetime.now().isoformat(),
        'case_id': case_id,
        'volume_shape': list(volume.shape),
        'threshold': args.threshold,
        'threshold_mode': args.threshold_mode,
        'cam_method': args.cam_method,
        'geometry_source': args.geometry_source,
        'total_tumor_voxels': int(result.tumor_mask_3d.sum()),
        'num_components': result.num_components,
        'slice_filter_summary': result.slice_filter_summary.to_dict() if result.slice_filter_summary else None,
    }
    if intensity_info:
        report_data['intensity_segmentation'] = intensity_info
    with open(report_path, 'w') as f:
        json.dump(report_data, f, indent=2)
    print(f"Saved report: {report_path}")

    # Export mesh
    if args.export_mesh:
        mesh_path = outdir / f"{args.prefix}_mesh.ply"
        export_mesh_ply(result.tumor_mask_3d, mesh_path)

        # Also export CAM-only mesh if using intensity-guided
        if args.geometry_source == 'cam_guided_intensity':
            cam_mesh_path = outdir / f"{args.prefix}_mesh_cam_only.ply"
            export_mesh_ply(cam_only_mask, cam_mesh_path)

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Geometry source: {args.geometry_source}")
    print(f"Total tumor voxels: {int(result.tumor_mask_3d.sum()):,}")
    print(f"Number of components: {result.num_components}")
    if result.slice_filter_summary:
        print(f"Slices kept: {result.slice_filter_summary.kept_slices}/{result.slice_filter_summary.total_slices}")
    print(f"Output directory: {outdir}")

    print("\nDone!")
    return 0


if __name__ == '__main__':
    sys.exit(main())
