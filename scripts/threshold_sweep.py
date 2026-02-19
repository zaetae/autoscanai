#!/usr/bin/env python3
"""
Threshold Mode Sweep Script
============================

Compares different threshold modes (fixed, percentile, target_coverage) on a
given case, rendering overlays side-by-side and printing metrics.

Usage:
    python scripts/threshold_sweep.py --case Te-no_0010 --modes fixed:0.3 percentile:90 target_coverage:0.10
    python scripts/threshold_sweep.py --image path/to/image.jpg --modes fixed:0.2 fixed:0.4 otsu
    python scripts/threshold_sweep.py --case Te-gl_0001 --outdir logs/threshold_sweep

Output:
    - PNG with comparison panels for each threshold mode
    - JSON with metrics for each mode
    - Console report with coverage/peakiness/entropy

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

from cam_postprocess import (
    postprocess_cam_mask,
    PostprocessConfig,
    ThresholdConfig,
    ThresholdMethod,
    compute_mask_metrics,
)
from cam_methods import compute_cam, compute_cam_metrics as compute_cam_quality_metrics, CAM_METHODS


def find_case_image(case_id: str) -> Optional[Path]:
    """Find image path from case ID."""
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


def parse_mode_spec(spec: str) -> ThresholdConfig:
    """
    Parse a mode specification string into ThresholdConfig.

    Formats:
        fixed:0.3           -> ThresholdConfig(method='fixed', threshold=0.3)
        percentile:90       -> ThresholdConfig(method='percentile', percentile=90)
        target_coverage:0.10 -> ThresholdConfig(method='target_coverage', target_coverage=0.10)
        otsu                 -> ThresholdConfig(method='otsu')

    Args:
        spec: Mode specification string

    Returns:
        ThresholdConfig instance
    """
    parts = spec.split(':')
    method = parts[0].lower()

    if method == 'fixed':
        value = float(parts[1]) if len(parts) > 1 else 0.3
        return ThresholdConfig(method='fixed', threshold=value)
    elif method == 'percentile':
        value = float(parts[1]) if len(parts) > 1 else 90.0
        return ThresholdConfig(method='percentile', percentile=value)
    elif method == 'target_coverage':
        value = float(parts[1]) if len(parts) > 1 else 0.10
        return ThresholdConfig(method='target_coverage', target_coverage=value)
    elif method == 'otsu':
        return ThresholdConfig(method='otsu')
    else:
        raise ValueError(f"Unknown threshold mode: {method}")


def mode_spec_to_label(config: ThresholdConfig) -> str:
    """Create a short label for a threshold config."""
    if config.method == 'fixed':
        return f"fixed:{config.threshold:.2f}"
    elif config.method == 'percentile':
        return f"p{config.percentile:.0f}"
    elif config.method == 'target_coverage':
        return f"cov{config.target_coverage*100:.0f}%"
    elif config.method == 'otsu':
        return "otsu"
    return config.method


def generate_cam_for_image(
    image_path: Path,
    device: str = 'cpu',
    cam_method: str = 'gradcam',
    target_layer: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Generate CAM heatmap for an image.

    Returns:
        (cam_heatmap, original_image, info_dict)
    """
    import torch
    from PIL import Image
    import torchvision.transforms as transforms
    from skimage.transform import resize as sk_resize

    from model_factory import load_model, get_checkpoint_path, BACKBONE
    from cam_layer_utils import get_layer_by_name

    # Load image
    img_pil = Image.open(image_path).convert('RGB')
    original_size = (img_pil.height, img_pil.width)
    original_array = np.array(img_pil)

    # Preprocessing transform
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485], std=[0.229])
    ])

    img_tensor = transform(img_pil).unsqueeze(0).to(device)

    # Load model
    ckpt_path = get_checkpoint_path(purpose='tumor_4class', backbone=BACKBONE)
    model, temperature, backbone = load_model(
        checkpoint_path=ckpt_path,
        num_classes=4,
        device=device,
    )
    model.eval()
    temperature = temperature if temperature is not None else 1.0

    # Forward pass for prediction
    with torch.no_grad():
        output = model(img_tensor)
        probs = torch.softmax(output / temperature, dim=1)
        confidence, predicted = torch.max(probs, 1)
        pred_class = predicted.item()
        conf_value = confidence.item()

    class_names = ['glioma', 'meningioma', 'pituitary', 'notumor']

    # Setup hooks for GradCAM
    if target_layer is not None:
        layer_module = get_layer_by_name(model, target_layer)
        layer_name = target_layer
    else:
        layer_module = model.layer4[-1]
        layer_name = "layer4[-1]"

    activations = []
    gradients = []

    def forward_hook(module, input, output):
        activations.append(output)

    def backward_hook(module, grad_input, grad_output):
        gradients.append(grad_output[0])

    fh = layer_module.register_forward_hook(forward_hook)
    bh = layer_module.register_full_backward_hook(backward_hook)

    # Forward + backward pass
    output = model(img_tensor)
    model.zero_grad()
    output[0, pred_class].backward()

    fh.remove()
    bh.remove()

    # Extract activations and gradients
    activation = activations[0].detach().cpu().numpy()[0]
    gradient = gradients[0].detach().cpu().numpy()[0]

    # Compute CAM
    cam, cam_info = compute_cam(activation, gradient, method=cam_method, debug=False)

    # Upsample to original size
    cam_upsampled = sk_resize(
        cam, original_size,
        order=3, preserve_range=True, anti_aliasing=True
    )
    cam_upsampled = np.clip(cam_upsampled, 0, 1).astype(np.float32)
    if cam_upsampled.max() > 0:
        cam_upsampled = cam_upsampled / cam_upsampled.max()

    info = {
        'image_path': str(image_path),
        'original_size': original_size,
        'cam_method': cam_method,
        'target_layer': layer_name,
        'prediction': {
            'class_idx': pred_class,
            'class_name': class_names[pred_class],
            'confidence': conf_value,
        },
        'backbone': backbone,
    }

    return cam_upsampled, original_array, info


def run_threshold_sweep(
    cam: np.ndarray,
    modes: List[ThresholdConfig],
    postprocess_config: Optional[PostprocessConfig] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Run multiple threshold modes and compare results.

    Args:
        cam: CAM heatmap (H, W) normalized to [0, 1]
        modes: List of ThresholdConfig instances
        postprocess_config: Optional post-processing config (applied after thresholding)

    Returns:
        Dict mapping mode_label -> {mask, info, metrics, config}
    """
    if postprocess_config is None:
        postprocess_config = PostprocessConfig(
            keep_largest_cc=True,
            morph_kernel=0,
            fill_holes=True,
            min_size=50,
        )

    results = {}
    for config in modes:
        label = mode_spec_to_label(config)

        mask, info = postprocess_cam_mask(
            cam,
            threshold=config.threshold,
            threshold_method=config.method,
            percentile=config.percentile,
            target_coverage=config.target_coverage,
            coverage_tolerance=config.coverage_tolerance,
            config=postprocess_config,
        )

        # Compute CAM quality metrics on the upsampled CAM
        cam_metrics = compute_cam_quality_metrics(cam, threshold=info.get('threshold_used', 0.3))
        mask_metrics = compute_mask_metrics(mask, cam)

        results[label] = {
            'mask': mask,
            'info': info,
            'cam_metrics': cam_metrics,
            'mask_metrics': mask_metrics,
            'config': {
                'method': config.method,
                'threshold': config.threshold,
                'percentile': config.percentile,
                'target_coverage': config.target_coverage,
            },
            'threshold_used': info.get('threshold_used', 0),
        }

    return results


def create_overlay(
    original: np.ndarray,
    mask: np.ndarray,
    alpha: float = 0.5,
) -> np.ndarray:
    """Create mask overlay on original image."""
    if original.max() > 1:
        original_float = original.astype(np.float32) / 255.0
    else:
        original_float = original.astype(np.float32)

    overlay = original_float.copy()
    if overlay.ndim == 2:
        overlay = np.stack([overlay] * 3, axis=-1)

    mask_bool = mask > 0
    overlay[mask_bool, 0] = np.clip(overlay[mask_bool, 0] + 0.5, 0, 1)
    overlay[mask_bool, 1] = np.clip(overlay[mask_bool, 1] * 0.5, 0, 1)
    overlay[mask_bool, 2] = np.clip(overlay[mask_bool, 2] * 0.5, 0, 1)

    return (overlay * 255).astype(np.uint8)


def render_sweep_panel(
    original: np.ndarray,
    cam: np.ndarray,
    results: Dict[str, Dict[str, Any]],
    output_path: Path,
    case_id: str = '',
    cam_info: Optional[Dict] = None,
) -> None:
    """Render comparison panel showing all threshold modes."""
    import matplotlib.pyplot as plt

    n_modes = len(results)
    n_cols = min(4, n_modes + 2)  # Original, CAM, + modes
    n_rows = (n_modes + n_cols + 1) // n_cols + 1

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 5 * n_rows))
    axes = axes.flatten() if n_rows * n_cols > 1 else [axes]

    # Panel 1: Original
    ax = axes[0]
    ax.imshow(original)
    ax.set_title('Original', fontsize=12, fontweight='bold')
    ax.axis('off')

    # Panel 2: CAM heatmap
    ax = axes[1]
    im = ax.imshow(cam, cmap='jet', vmin=0, vmax=1)
    ax.set_title('CAM Heatmap', fontsize=12, fontweight='bold')
    ax.axis('off')
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Remaining panels: Each threshold mode
    for i, (label, r) in enumerate(results.items()):
        ax = axes[i + 2]
        overlay = create_overlay(original, r['mask'])
        ax.imshow(overlay)

        thresh_used = r['threshold_used']
        coverage = r['mask_metrics']['coverage_percent']
        peakiness = r['cam_metrics']['peakiness']

        ax.set_title(f"{label}\nt={thresh_used:.3f} | cov={coverage:.1f}%\npeak={peakiness:.2f}",
                    fontsize=10, fontweight='bold')
        ax.axis('off')

    # Hide unused axes
    for i in range(len(results) + 2, len(axes)):
        axes[i].axis('off')

    # Main title
    title = "Threshold Mode Sweep"
    if case_id:
        title += f": {case_id}"
    if cam_info:
        pred = cam_info.get('prediction', {})
        title += f" | {pred.get('class_name', '')} ({pred.get('confidence', 0)*100:.0f}%)"
    fig.suptitle(title, fontsize=14, fontweight='bold', y=1.0)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)

    print(f"Saved sweep panel: {output_path}")


def print_sweep_report(
    results: Dict[str, Dict[str, Any]],
    case_id: str = '',
) -> None:
    """Print metrics comparison report."""
    print("\n" + "=" * 90)
    print(f"THRESHOLD MODE SWEEP REPORT{f': {case_id}' if case_id else ''}")
    print("=" * 90)
    print(f"Timestamp: {datetime.now().isoformat()}")
    print()

    # Table header
    print(f"{'Mode':<25} {'Thresh':>8} {'Coverage%':>10} {'Peakiness':>10} {'Entropy':>10} {'Pixels':>12}")
    print("-" * 80)

    for label, r in results.items():
        thresh = r['threshold_used']
        cov = r['mask_metrics']['coverage_percent']
        peak = r['cam_metrics']['peakiness']
        ent = r['cam_metrics']['entropy']
        pixels = r['mask_metrics']['mask_pixels']

        print(f"{label:<25} {thresh:>8.4f} {cov:>10.2f} {peak:>10.2f} {ent:>10.2f} {pixels:>12,}")

    print("-" * 80)

    # Find best by each metric
    print("\nBest by metric:")
    min_cov = min(results.items(), key=lambda x: x[1]['mask_metrics']['coverage_percent'])
    max_peak = max(results.items(), key=lambda x: x[1]['cam_metrics']['peakiness'])
    min_ent = min(results.items(), key=lambda x: x[1]['cam_metrics']['entropy'])

    print(f"  Lowest coverage (most focused): {min_cov[0]} ({min_cov[1]['mask_metrics']['coverage_percent']:.2f}%)")
    print(f"  Highest peakiness: {max_peak[0]} ({max_peak[1]['cam_metrics']['peakiness']:.2f})")
    print(f"  Lowest entropy: {min_ent[0]} ({min_ent[1]['cam_metrics']['entropy']:.2f})")

    print("=" * 90)


def main():
    parser = argparse.ArgumentParser(
        description='Compare different threshold modes on CAM heatmaps'
    )
    parser.add_argument(
        '--image',
        type=Path,
        default=None,
        help='Path to input image'
    )
    parser.add_argument(
        '--case',
        type=str,
        default=None,
        help='Case ID (e.g., Te-no_0010, Te-gl_0001)'
    )
    parser.add_argument(
        '--modes',
        nargs='+',
        default=['fixed:0.3', 'percentile:90', 'target_coverage:0.10'],
        help='Threshold modes (e.g., fixed:0.3 percentile:90 target_coverage:0.10 otsu)'
    )
    parser.add_argument(
        '--outdir',
        type=Path,
        default=None,
        help='Output directory (default: logs/threshold_sweep)'
    )
    parser.add_argument(
        '--cam-method',
        type=str,
        default='gradcam',
        choices=CAM_METHODS,
        help='CAM method to use'
    )
    parser.add_argument(
        '--target-layer',
        type=str,
        default=None,
        help='Target layer path'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cpu',
        choices=['cpu', 'cuda'],
        help='Device to use'
    )
    parser.add_argument(
        '--postprocess-largest-cc',
        type=int,
        default=1,
        choices=[0, 1],
        help='Keep largest connected component (default=1)'
    )
    parser.add_argument(
        '--morph-kernel',
        type=int,
        default=0,
        choices=[0, 3, 5, 7],
        help='Morphological closing kernel (default=0)'
    )

    args = parser.parse_args()

    # Determine image path
    image_path = None
    case_id = ''

    if args.image:
        image_path = args.image
        case_id = image_path.stem
    elif args.case:
        case_id = args.case
        image_path = find_case_image(case_id)
        if image_path is None:
            print(f"Error: Could not find image for case '{case_id}'")
            return 1
    else:
        print("Error: Must specify --image or --case")
        return 1

    if not image_path.exists():
        print(f"Error: Image not found: {image_path}")
        return 1

    # Parse modes
    try:
        mode_configs = [parse_mode_spec(m) for m in args.modes]
    except ValueError as e:
        print(f"Error parsing modes: {e}")
        return 1

    # Determine output directory
    if args.outdir:
        outdir = args.outdir
    else:
        outdir = ROOT / "logs" / "threshold_sweep"

    outdir.mkdir(parents=True, exist_ok=True)

    output_png = outdir / f"threshold_sweep_{case_id}.png"
    output_json = outdir / f"threshold_sweep_{case_id}.json"

    print(f"Input image: {image_path}")
    print(f"Output directory: {outdir}")
    print(f"Modes: {args.modes}")
    print(f"CAM method: {args.cam_method}")
    print(f"Device: {args.device}")
    print()

    # Generate CAM
    print("Generating CAM heatmap...")
    cam, original, cam_info = generate_cam_for_image(
        image_path,
        device=args.device,
        cam_method=args.cam_method,
        target_layer=args.target_layer,
    )

    print(f"Prediction: {cam_info['prediction']['class_name']} "
          f"({cam_info['prediction']['confidence']*100:.1f}%)")

    # Create post-processing config
    postprocess_config = PostprocessConfig(
        keep_largest_cc=bool(args.postprocess_largest_cc),
        morph_kernel=args.morph_kernel,
        fill_holes=True,
        min_size=50,
    )

    # Run threshold sweep
    print("\nRunning threshold sweep...")
    results = run_threshold_sweep(cam, mode_configs, postprocess_config)

    # Print report
    print_sweep_report(results, case_id)

    # Render panel
    render_sweep_panel(original, cam, results, output_png, case_id, cam_info)

    # Save JSON
    json_data = {
        'timestamp': datetime.now().isoformat(),
        'case_id': case_id,
        'image_path': str(image_path),
        'cam_method': args.cam_method,
        'target_layer': cam_info.get('target_layer'),
        'prediction': cam_info.get('prediction'),
        'modes': {}
    }

    for label, r in results.items():
        json_data['modes'][label] = {
            'config': r['config'],
            'threshold_used': r['threshold_used'],
            'cam_metrics': r['cam_metrics'],
            'mask_metrics': r['mask_metrics'],
        }

    with open(output_json, 'w') as f:
        json.dump(json_data, f, indent=2, default=str)
    print(f"Saved JSON metrics: {output_json}")

    print("\nDone!")
    return 0


if __name__ == '__main__':
    sys.exit(main())
