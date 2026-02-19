#!/usr/bin/env python3
"""
CAM Methods Comparison Script
==============================

Compares GradCAM, GradCAM++, and LayerCAM on a given case, rendering
3 overlays side-by-side and printing metrics (coverage, peakiness, entropy).

Usage:
    python scripts/compare_cam_methods.py --case Te-no_0010
    python scripts/compare_cam_methods.py --case Te-gl_0001 --outdir logs/cam_compare
    python scripts/compare_cam_methods.py --image path/to/image.jpg

Output:
    - PNG with 3 side-by-side CAM overlays
    - JSON with metrics for each method
    - Console report with metric comparison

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

from cam_methods import compute_cam, compute_cam_metrics, CAM_METHODS
from cam_layer_utils import get_layer_by_name, list_conv_layers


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


def run_cam_comparison(
    image_path: Path,
    device: str = 'cpu',
    target_layer: Optional[str] = None
) -> Dict[str, Any]:
    """
    Run all CAM methods on a single image and collect results.

    Args:
        image_path: Path to input image
        device: Device to use ('cpu' or 'cuda')
        target_layer: Target layer path (e.g., 'layer4.1.conv2'). Default: layer4[-1]

    Returns dict with:
        - original_image: numpy array
        - original_size: (H, W)
        - prediction: prediction info
        - target_layer: layer name used
        - methods: dict[method_name] -> {cam, cam_upsampled, overlay, metrics}
    """
    import torch
    from PIL import Image
    import torchvision.transforms as transforms
    from skimage.transform import resize as sk_resize
    import matplotlib.pyplot as plt

    from model_factory import load_model, get_checkpoint_path, BACKBONE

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

    # Compute CAM for each method
    results = {
        'original_image': original_array,
        'original_size': original_size,
        'prediction': {
            'class_idx': pred_class,
            'class_name': class_names[pred_class],
            'confidence': conf_value,
            'all_probs': {name: float(probs[0, i]) for i, name in enumerate(class_names)},
        },
        'backbone': backbone,
        'target_layer': layer_name,
        'methods': {}
    }

    # Colormap for overlays
    cmap = plt.colormaps.get_cmap('jet')

    for method in CAM_METHODS:
        # Compute CAM
        cam, cam_info = compute_cam(activation, gradient, method=method, debug=False)

        # Upsample to original size
        cam_upsampled = sk_resize(
            cam, original_size,
            order=3, preserve_range=True, anti_aliasing=True
        )
        cam_upsampled = np.clip(cam_upsampled, 0, 1)
        if cam_upsampled.max() > 0:
            cam_upsampled = cam_upsampled / cam_upsampled.max()

        # Create overlay
        cam_colored = (cmap(cam_upsampled)[:, :, :3] * 255).astype(np.float32)
        alpha = 0.5
        overlay = original_array.astype(np.float32) * (1 - alpha * cam_upsampled[:, :, np.newaxis]) + \
                  cam_colored * alpha * cam_upsampled[:, :, np.newaxis]
        overlay = np.clip(overlay, 0, 255).astype(np.uint8)

        # Compute metrics
        metrics = compute_cam_metrics(cam_upsampled, threshold=0.3)

        results['methods'][method] = {
            'cam_raw': cam,
            'cam_upsampled': cam_upsampled,
            'overlay': overlay,
            'metrics': metrics,
            'cam_info': cam_info,
        }

    return results


def render_comparison(
    results: Dict[str, Any],
    output_path: Path,
    case_id: str = ''
) -> None:
    """
    Render side-by-side comparison panel.
    """
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 4, figsize=(20, 10))

    pred = results['prediction']

    # Row 1: Original + 3 CAM heatmaps
    # Panel 1: Original image
    ax = axes[0, 0]
    ax.imshow(results['original_image'])
    ax.set_title(f"Original\n{results['original_size'][1]}x{results['original_size'][0]}", fontsize=11, fontweight='bold')
    ax.axis('off')

    # Panels 2-4: CAM heatmaps
    for i, method in enumerate(CAM_METHODS):
        ax = axes[0, i + 1]
        cam = results['methods'][method]['cam_upsampled']
        im = ax.imshow(cam, cmap='jet', vmin=0, vmax=1)
        metrics = results['methods'][method]['metrics']
        ax.set_title(f"{method.upper()}\nCoverage: {metrics['coverage']:.1f}%", fontsize=11, fontweight='bold')
        ax.axis('off')
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Row 2: Prediction info + 3 overlays
    # Panel 1: Prediction info
    ax = axes[1, 0]
    ax.axis('off')
    info_text = f"Prediction: {pred['class_name']}\n"
    info_text += f"Confidence: {pred['confidence']*100:.1f}%\n\n"
    info_text += "Probabilities:\n"
    for name, prob in pred['all_probs'].items():
        info_text += f"  {name}: {prob*100:.1f}%\n"
    ax.text(0.1, 0.9, info_text, transform=ax.transAxes, fontsize=10,
            verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    ax.set_title("Prediction", fontsize=11, fontweight='bold')

    # Panels 2-4: Overlays
    for i, method in enumerate(CAM_METHODS):
        ax = axes[1, i + 1]
        overlay = results['methods'][method]['overlay']
        ax.imshow(overlay)
        metrics = results['methods'][method]['metrics']
        ax.set_title(f"{method.upper()} Overlay\nPeakiness: {metrics['peakiness']:.2f}", fontsize=11, fontweight='bold')
        ax.axis('off')

    # Main title
    title = "CAM Methods Comparison"
    if case_id:
        title += f": {case_id}"
    fig.suptitle(title, fontsize=14, fontweight='bold', y=0.98)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)

    print(f"Saved comparison panel: {output_path}")


def print_metrics_report(results: Dict[str, Any], case_id: str = '') -> None:
    """Print metrics comparison report to console."""
    print("\n" + "=" * 70)
    print(f"CAM METHODS COMPARISON REPORT{f': {case_id}' if case_id else ''}")
    print("=" * 70)
    print(f"Timestamp: {datetime.now().isoformat()}")
    print(f"Target layer: {results.get('target_layer', 'layer4[-1]')}")
    print(f"Prediction: {results['prediction']['class_name']} "
          f"({results['prediction']['confidence']*100:.1f}%)")
    print()

    # Table header
    print(f"{'Method':<12} {'Coverage':<12} {'Peakiness':<12} {'Entropy':<12} {'CenterMass':<12}")
    print("-" * 60)

    for method in CAM_METHODS:
        m = results['methods'][method]['metrics']
        print(f"{method:<12} {m['coverage']:>8.2f}%   {m['peakiness']:>10.2f}   "
              f"{m['entropy']:>10.2f}   {m['center_mass']:>10.3f}")

    print("-" * 60)

    # Highlight best method for each metric
    print("\nBest by metric:")
    metrics_to_compare = [
        ('coverage', 'lower', 'More focused activation'),
        ('peakiness', 'higher', 'Sharper localization'),
        ('entropy', 'lower', 'Less diffuse'),
        ('center_mass', 'lower', 'More centered'),
    ]

    for metric, direction, description in metrics_to_compare:
        values = {m: results['methods'][m]['metrics'][metric] for m in CAM_METHODS}
        if direction == 'higher':
            best = max(values, key=values.get)
        else:
            best = min(values, key=values.get)
        print(f"  {metric}: {best} ({description})")

    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description='Compare GradCAM, GradCAM++, and LayerCAM methods'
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
        '--outdir',
        type=Path,
        default=None,
        help='Output directory (default: logs/cam_compare)'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cpu',
        choices=['cpu', 'cuda'],
        help='Device to use'
    )
    parser.add_argument(
        '--target-layer',
        type=str,
        default=None,
        help='Target layer path (e.g., layer4.1.conv2, layer3.1.conv2). Default: layer4[-1]'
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
        print("  python scripts/compare_cam_methods.py --case Te-no_0010")
        print("  python scripts/compare_cam_methods.py --image path/to/image.jpg")
        return 1

    if not image_path.exists():
        print(f"Error: Image not found: {image_path}")
        return 1

    # Determine output directory
    if args.outdir:
        outdir = args.outdir
    else:
        outdir = ROOT / "logs" / "cam_compare"

    outdir.mkdir(parents=True, exist_ok=True)

    output_png = outdir / f"cam_compare_{case_id}.png"
    output_json = outdir / f"cam_compare_{case_id}.json"

    print(f"Input image: {image_path}")
    print(f"Output directory: {outdir}")
    print(f"Device: {args.device}")
    if args.target_layer:
        print(f"Target layer: {args.target_layer}")
    print()

    # Run comparison
    print("Running CAM comparison...")
    results = run_cam_comparison(
        image_path,
        device=args.device,
        target_layer=args.target_layer
    )

    # Print metrics report
    print_metrics_report(results, case_id)

    # Render comparison panel
    render_comparison(results, output_png, case_id)

    # Save JSON metrics
    json_data = {
        'timestamp': datetime.now().isoformat(),
        'case_id': case_id,
        'image_path': str(image_path),
        'original_size': list(results['original_size']),
        'prediction': results['prediction'],
        'backbone': results['backbone'],
        'target_layer': results['target_layer'],
        'methods': {}
    }

    for method in CAM_METHODS:
        json_data['methods'][method] = {
            'metrics': results['methods'][method]['metrics'],
        }

    with open(output_json, 'w') as f:
        json.dump(json_data, f, indent=2)
    print(f"Saved JSON metrics: {output_json}")

    print("\nDone!")
    return 0


if __name__ == '__main__':
    sys.exit(main())
