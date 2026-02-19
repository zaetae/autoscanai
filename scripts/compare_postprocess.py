#!/usr/bin/env python3
"""
Post-Processing Comparison Script
==================================

Compares CAM masks with and without post-processing steps:
- Largest connected component (LCC)
- Morphological closing
- Hole filling
- Small component removal

Shows before/after masks and overlays for easy visual comparison.

Usage:
    python scripts/compare_postprocess.py --case Te-pi_0234
    python scripts/compare_postprocess.py --case Te-gl_0001 --outdir logs/postprocess_compare
    python scripts/compare_postprocess.py --image path/to/image.jpg --threshold 0.25

Output:
    - PNG with comparison panels (raw vs. post-processed)
    - JSON with metrics for each configuration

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
    normalize_cam,
    compute_mask_metrics,
)
from cam_methods import compute_cam, compute_cam_metrics as compute_cam_quality_metrics, CAM_METHODS


def find_case_image(case_id: str) -> Optional[Path]:
    """
    Find image path from case ID like 'Te-no_0010' or 'Te-gl_0001'.
    """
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
    original_size = (img_pil.height, img_pil.width)  # (H, W)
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
    activation = activations[0].detach().cpu().numpy()[0]  # (C, H, W)
    gradient = gradients[0].detach().cpu().numpy()[0]      # (C, H, W)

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


def run_postprocess_comparison(
    cam: np.ndarray,
    threshold: float = 0.3,
) -> Dict[str, Dict[str, Any]]:
    """
    Run multiple post-processing configurations and compare results.

    Returns dict mapping config_name -> {mask, info, metrics}
    """
    configs = {
        'raw': PostprocessConfig(
            keep_largest_cc=False,
            morph_kernel=0,
            fill_holes=False,
            min_size=0,
        ),
        'min_size_only': PostprocessConfig(
            keep_largest_cc=False,
            morph_kernel=0,
            fill_holes=False,
            min_size=50,
        ),
        'largest_cc': PostprocessConfig(
            keep_largest_cc=True,
            morph_kernel=0,
            fill_holes=False,
            min_size=50,
        ),
        'largest_cc_fill': PostprocessConfig(
            keep_largest_cc=True,
            morph_kernel=0,
            fill_holes=True,
            min_size=50,
        ),
        'morph_3': PostprocessConfig(
            keep_largest_cc=True,
            morph_kernel=3,
            fill_holes=True,
            min_size=50,
        ),
        'morph_5': PostprocessConfig(
            keep_largest_cc=True,
            morph_kernel=5,
            fill_holes=True,
            min_size=50,
        ),
    }

    results = {}
    for name, config in configs.items():
        mask, info = postprocess_cam_mask(
            cam,
            threshold=threshold,
            threshold_method='fixed',
            config=config,
        )
        metrics = compute_mask_metrics(mask, cam)
        results[name] = {
            'mask': mask,
            'info': info,
            'metrics': metrics,
            'config': {
                'keep_largest_cc': config.keep_largest_cc,
                'morph_kernel': config.morph_kernel,
                'fill_holes': config.fill_holes,
                'min_size': config.min_size,
            },
        }

    return results


def create_overlay(
    original: np.ndarray,
    mask: np.ndarray,
    cam: np.ndarray,
    alpha: float = 0.5,
) -> np.ndarray:
    """Create an overlay visualization with mask highlighted on original image."""
    import matplotlib.pyplot as plt

    # Normalize original if needed
    if original.max() > 1:
        original_float = original.astype(np.float32) / 255.0
    else:
        original_float = original.astype(np.float32)

    # Create RGBA overlay
    overlay = original_float.copy()
    if overlay.ndim == 2:
        overlay = np.stack([overlay] * 3, axis=-1)

    # Mask regions in red
    mask_bool = mask > 0
    overlay[mask_bool, 0] = np.clip(overlay[mask_bool, 0] + 0.5, 0, 1)  # Red
    overlay[mask_bool, 1] = np.clip(overlay[mask_bool, 1] * 0.5, 0, 1)  # Reduce green
    overlay[mask_bool, 2] = np.clip(overlay[mask_bool, 2] * 0.5, 0, 1)  # Reduce blue

    return (overlay * 255).astype(np.uint8)


def render_comparison_panel(
    original: np.ndarray,
    cam: np.ndarray,
    results: Dict[str, Dict[str, Any]],
    output_path: Path,
    case_id: str = '',
    threshold: float = 0.3,
    cam_info: Optional[Dict] = None,
) -> None:
    """
    Render comparison panel showing before/after masks.

    Layout: 3x4 grid
    Row 1: Original, CAM heatmap, Raw mask, Raw overlay
    Row 2: min_size, largest_cc, largest_cc_fill, morph_3
    Row 3: morph_5, metrics comparison (table)
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    fig, axes = plt.subplots(3, 4, figsize=(20, 15))

    # Row 1: Original and CAM
    ax = axes[0, 0]
    ax.imshow(original)
    ax.set_title('Original Image', fontsize=12, fontweight='bold')
    ax.axis('off')

    ax = axes[0, 1]
    im = ax.imshow(cam, cmap='jet', vmin=0, vmax=1)
    ax.set_title(f'CAM Heatmap', fontsize=12, fontweight='bold')
    ax.axis('off')
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Row 1 continued: Raw mask and overlay
    configs_row1 = ['raw', 'raw']
    for i, (config_name, is_overlay) in enumerate(zip(['raw', 'raw'], [False, True])):
        ax = axes[0, 2 + i]
        r = results[config_name]
        if not is_overlay:
            ax.imshow(r['mask'], cmap='gray', vmin=0, vmax=1)
            ax.set_title(f"Raw Mask (t={threshold})\nPixels: {r['metrics']['mask_pixels']:,}",
                        fontsize=11, fontweight='bold')
        else:
            overlay = create_overlay(original, r['mask'], cam)
            ax.imshow(overlay)
            ax.set_title(f"Raw Overlay\nCoverage: {r['metrics']['coverage_percent']:.1f}%",
                        fontsize=11, fontweight='bold')
        ax.axis('off')

    # Row 2: min_size, largest_cc, largest_cc_fill, morph_3
    configs_row2 = ['min_size_only', 'largest_cc', 'largest_cc_fill', 'morph_3']
    for i, config_name in enumerate(configs_row2):
        ax = axes[1, i]
        r = results[config_name]
        overlay = create_overlay(original, r['mask'], cam)
        ax.imshow(overlay)

        # Build title
        cfg = r['config']
        title_parts = []
        if cfg['min_size'] > 0:
            title_parts.append(f"min={cfg['min_size']}")
        if cfg['keep_largest_cc']:
            title_parts.append("LCC")
        if cfg['fill_holes']:
            title_parts.append("fill")
        if cfg['morph_kernel'] > 0:
            title_parts.append(f"morph={cfg['morph_kernel']}")

        title = ' + '.join(title_parts) if title_parts else config_name
        ax.set_title(f"{title}\nPixels: {r['metrics']['mask_pixels']:,} | "
                    f"Coverage: {r['metrics']['coverage_percent']:.1f}%",
                    fontsize=10, fontweight='bold')
        ax.axis('off')

    # Row 3: morph_5 and comparison table
    ax = axes[2, 0]
    r = results['morph_5']
    overlay = create_overlay(original, r['mask'], cam)
    ax.imshow(overlay)
    ax.set_title(f"LCC + fill + morph=5\nPixels: {r['metrics']['mask_pixels']:,}",
                fontsize=11, fontweight='bold')
    ax.axis('off')

    # Metrics table (spanning 3 columns)
    ax = axes[2, 1]
    ax.axis('off')

    # Build metrics comparison table
    table_data = []
    headers = ['Config', 'Pixels', 'Coverage%', 'Components', 'BBox']
    for name in ['raw', 'min_size_only', 'largest_cc', 'largest_cc_fill', 'morph_3', 'morph_5']:
        r = results[name]
        m = r['metrics']
        bbox_str = f"{m.get('bbox', [0,0,0,0])[2]}x{m.get('bbox', [0,0,0,0])[3]}" if 'bbox' in m else 'N/A'
        table_data.append([
            name,
            f"{m['mask_pixels']:,}",
            f"{m['coverage_percent']:.2f}",
            str(m.get('num_components', 'N/A')),
            bbox_str,
        ])

    # Create table
    table = ax.table(
        cellText=table_data,
        colLabels=headers,
        loc='center',
        cellLoc='center',
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.2, 1.5)
    ax.set_title('Metrics Comparison', fontsize=12, fontweight='bold', pad=20)

    # Prediction info
    ax = axes[2, 2]
    ax.axis('off')
    if cam_info:
        pred = cam_info.get('prediction', {})
        info_text = f"Prediction: {pred.get('class_name', 'N/A')}\n"
        info_text += f"Confidence: {pred.get('confidence', 0)*100:.1f}%\n"
        info_text += f"CAM Method: {cam_info.get('cam_method', 'gradcam')}\n"
        info_text += f"Layer: {cam_info.get('target_layer', 'N/A')}\n"
        info_text += f"Threshold: {threshold}"
        ax.text(0.1, 0.9, info_text, transform=ax.transAxes, fontsize=11,
                verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    ax.set_title('Prediction Info', fontsize=12, fontweight='bold')

    # Summary recommendations
    ax = axes[2, 3]
    ax.axis('off')

    # Find best config by various criteria
    min_coverage = min(results.values(), key=lambda r: r['metrics']['coverage_percent'])
    single_cc = [n for n, r in results.items() if r['metrics'].get('num_components', 0) == 1]

    rec_text = "Recommendations:\n\n"
    if single_cc:
        rec_text += f"Single component: {', '.join(single_cc)}\n"
    rec_text += f"Most focused: {[k for k, v in results.items() if v == min_coverage][0]}\n"

    # Highlight differences
    raw_pixels = results['raw']['metrics']['mask_pixels']
    processed_pixels = results['morph_5']['metrics']['mask_pixels']
    if raw_pixels > 0:
        reduction = (1 - processed_pixels / raw_pixels) * 100
        rec_text += f"\nPixel reduction (raw→morph5): {reduction:.1f}%"

    ax.text(0.1, 0.9, rec_text, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
    ax.set_title('Analysis', fontsize=12, fontweight='bold')

    # Main title
    title = "CAM Post-Processing Comparison"
    if case_id:
        title += f": {case_id}"
    fig.suptitle(title, fontsize=16, fontweight='bold', y=0.98)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)

    print(f"Saved comparison panel: {output_path}")


def print_comparison_report(
    results: Dict[str, Dict[str, Any]],
    case_id: str = '',
    threshold: float = 0.3,
) -> None:
    """Print metrics comparison report to console."""
    print("\n" + "=" * 80)
    print(f"POST-PROCESSING COMPARISON REPORT{f': {case_id}' if case_id else ''}")
    print("=" * 80)
    print(f"Timestamp: {datetime.now().isoformat()}")
    print(f"Threshold: {threshold}")
    print()

    # Table header
    print(f"{'Config':<20} {'Pixels':>10} {'Coverage%':>10} {'Components':>12} {'BBox':>15}")
    print("-" * 70)

    for name in ['raw', 'min_size_only', 'largest_cc', 'largest_cc_fill', 'morph_3', 'morph_5']:
        r = results[name]
        m = r['metrics']
        components = m.get('num_components', 'N/A')
        if 'bbox' in m:
            bbox = m['bbox']
            bbox_str = f"{bbox[2]}x{bbox[3]}"
        else:
            bbox_str = 'N/A'

        print(f"{name:<20} {m['mask_pixels']:>10,} {m['coverage_percent']:>10.2f} "
              f"{str(components):>12} {bbox_str:>15}")

    print("-" * 70)

    # Summary
    print("\nConfiguration Details:")
    for name in ['raw', 'min_size_only', 'largest_cc', 'largest_cc_fill', 'morph_3', 'morph_5']:
        cfg = results[name]['config']
        flags = []
        if cfg['min_size'] > 0:
            flags.append(f"min_size={cfg['min_size']}")
        if cfg['keep_largest_cc']:
            flags.append("keep_largest_cc")
        if cfg['fill_holes']:
            flags.append("fill_holes")
        if cfg['morph_kernel'] > 0:
            flags.append(f"morph_kernel={cfg['morph_kernel']}")
        print(f"  {name}: {', '.join(flags) if flags else '(no processing)'}")

    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(
        description='Compare CAM masks with different post-processing configurations'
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
        help='Case ID (e.g., Te-pi_0234, Te-gl_0001)'
    )
    parser.add_argument(
        '--outdir',
        type=Path,
        default=None,
        help='Output directory (default: logs/postprocess_compare)'
    )
    parser.add_argument(
        '--threshold',
        type=float,
        default=0.3,
        help='CAM threshold for binary mask (default: 0.3)'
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
        help='Target layer path (e.g., layer4.1.conv2)'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cpu',
        choices=['cpu', 'cuda'],
        help='Device to use'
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
            print("Looked in data/Testing/{glioma,meningioma,notumor,pituitary}/")
            return 1
    else:
        print("Error: Must specify --image or --case")
        print("Usage:")
        print("  python scripts/compare_postprocess.py --case Te-pi_0234")
        print("  python scripts/compare_postprocess.py --image path/to/image.jpg")
        return 1

    if not image_path.exists():
        print(f"Error: Image not found: {image_path}")
        return 1

    # Determine output directory
    if args.outdir:
        outdir = args.outdir
    else:
        outdir = ROOT / "logs" / "postprocess_compare"

    outdir.mkdir(parents=True, exist_ok=True)

    output_png = outdir / f"postprocess_compare_{case_id}.png"
    output_json = outdir / f"postprocess_compare_{case_id}.json"

    print(f"Input image: {image_path}")
    print(f"Output directory: {outdir}")
    print(f"Threshold: {args.threshold}")
    print(f"CAM method: {args.cam_method}")
    print(f"Device: {args.device}")
    if args.target_layer:
        print(f"Target layer: {args.target_layer}")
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

    # Run post-processing comparison
    print("\nRunning post-processing comparison...")
    results = run_postprocess_comparison(cam, threshold=args.threshold)

    # Print report
    print_comparison_report(results, case_id, args.threshold)

    # Render comparison panel
    render_comparison_panel(
        original, cam, results, output_png,
        case_id=case_id, threshold=args.threshold, cam_info=cam_info
    )

    # Save JSON metrics
    json_data = {
        'timestamp': datetime.now().isoformat(),
        'case_id': case_id,
        'image_path': str(image_path),
        'threshold': args.threshold,
        'cam_method': args.cam_method,
        'target_layer': cam_info.get('target_layer'),
        'prediction': cam_info.get('prediction'),
        'configs': {}
    }

    for name, r in results.items():
        json_data['configs'][name] = {
            'config': r['config'],
            'metrics': r['metrics'],
            'info': {k: v for k, v in r['info'].items() if not isinstance(v, np.ndarray)},
        }

    with open(output_json, 'w') as f:
        json.dump(json_data, f, indent=2, default=str)
    print(f"Saved JSON metrics: {output_json}")

    print("\nDone!")
    return 0


if __name__ == '__main__':
    sys.exit(main())
