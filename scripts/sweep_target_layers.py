#!/usr/bin/env python3
"""
Target Layer Sweep Script
==========================

Runs GradCAM on multiple target layers for a given case and outputs
side-by-side overlays + metrics to help visually pick the best layer.

Usage:
    python scripts/sweep_target_layers.py --case Te-no_0010 --layers layer3.1.conv2 layer4.1.conv2
    python scripts/sweep_target_layers.py --case Te-gl_0001 --layers layer3.1.conv2 layer4.0.conv2 layer4.1.conv2 --outdir logs/layer_sweep
    python scripts/sweep_target_layers.py --case Te-no_0010 --list-layers  # List available layers

Output:
    - PNG with side-by-side CAM overlays for each layer
    - JSON with metrics for each layer
    - Console report with metric comparison

Author: AutoScanAI Team
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Dict, Any, List
from datetime import datetime

import numpy as np

# Project root
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cam_methods import compute_cam, compute_cam_metrics, CAM_METHODS
from cam_layer_utils import get_layer_by_name, list_conv_layers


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


def get_default_layers(backbone: str = 'resnet18') -> List[str]:
    """Get default layers to sweep for a given backbone."""
    if backbone in ['resnet18', 'resnet34']:
        return [
            'layer3.1.conv2',
            'layer4.0.conv2',
            'layer4.1.conv2',
        ]
    elif backbone in ['resnet50', 'resnet101', 'resnet152']:
        return [
            'layer3.5.conv2',
            'layer4.0.conv2',
            'layer4.1.conv2',
            'layer4.2.conv2',
        ]
    else:
        return ['layer4.1.conv2']


def run_layer_sweep(
    image_path: Path,
    layers: List[str],
    device: str = 'cpu',
    cam_method: str = 'gradcam'
) -> Dict[str, Any]:
    """
    Run CAM on multiple target layers.

    Args:
        image_path: Path to input image
        layers: List of layer paths to sweep
        device: Device to use
        cam_method: CAM method to use

    Returns:
        Dict with results for each layer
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
        'cam_method': cam_method,
        'layers': {}
    }

    # Colormap for overlays
    cmap = plt.colormaps.get_cmap('jet')

    # Run CAM for each layer
    for layer_name in layers:
        try:
            # Get target layer
            layer_module = get_layer_by_name(model, layer_name)

            # Setup hooks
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

            # Get feature map size
            feature_map_size = activation.shape[1:]  # (H, W)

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

            results['layers'][layer_name] = {
                'cam_raw': cam,
                'cam_upsampled': cam_upsampled,
                'overlay': overlay,
                'metrics': metrics,
                'feature_map_size': list(feature_map_size),
                'num_channels': activation.shape[0],
                'status': 'ok',
            }

        except Exception as e:
            results['layers'][layer_name] = {
                'status': 'error',
                'error': str(e),
            }

    return results


def render_layer_sweep(
    results: Dict[str, Any],
    output_path: Path,
    case_id: str = ''
) -> None:
    """Render side-by-side layer comparison panel."""
    import matplotlib.pyplot as plt

    layers = [l for l in results['layers'].keys() if results['layers'][l]['status'] == 'ok']
    n_layers = len(layers)

    if n_layers == 0:
        print("No successful layer results to render")
        return

    # Create figure: 2 rows x (n_layers + 1) cols
    # Row 1: Original + CAM heatmaps
    # Row 2: Info + Overlays
    fig, axes = plt.subplots(2, n_layers + 1, figsize=(5 * (n_layers + 1), 10))

    pred = results['prediction']

    # Row 1, Col 0: Original image
    ax = axes[0, 0]
    ax.imshow(results['original_image'])
    ax.set_title(f"Original\n{results['original_size'][1]}x{results['original_size'][0]}",
                 fontsize=10, fontweight='bold')
    ax.axis('off')

    # Row 1: CAM heatmaps
    for i, layer_name in enumerate(layers):
        ax = axes[0, i + 1]
        layer_data = results['layers'][layer_name]
        cam = layer_data['cam_upsampled']
        im = ax.imshow(cam, cmap='jet', vmin=0, vmax=1)
        metrics = layer_data['metrics']
        fm_size = layer_data['feature_map_size']
        ax.set_title(f"{layer_name}\nFM: {fm_size[0]}x{fm_size[1]}, Cov: {metrics['coverage']:.1f}%",
                     fontsize=9, fontweight='bold')
        ax.axis('off')
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Row 2, Col 0: Prediction info
    ax = axes[1, 0]
    ax.axis('off')
    info_text = f"Prediction: {pred['class_name']}\n"
    info_text += f"Confidence: {pred['confidence']*100:.1f}%\n\n"
    info_text += f"CAM method: {results['cam_method']}\n"
    info_text += f"Backbone: {results['backbone']}\n\n"
    info_text += "Probabilities:\n"
    for name, prob in pred['all_probs'].items():
        info_text += f"  {name}: {prob*100:.1f}%\n"
    ax.text(0.1, 0.9, info_text, transform=ax.transAxes, fontsize=9,
            verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    ax.set_title("Info", fontsize=10, fontweight='bold')

    # Row 2: Overlays
    for i, layer_name in enumerate(layers):
        ax = axes[1, i + 1]
        layer_data = results['layers'][layer_name]
        overlay = layer_data['overlay']
        ax.imshow(overlay)
        metrics = layer_data['metrics']
        ax.set_title(f"Overlay\nPeak: {metrics['peakiness']:.2f}, Ent: {metrics['entropy']:.1f}",
                     fontsize=9, fontweight='bold')
        ax.axis('off')

    # Main title
    title = f"Target Layer Sweep"
    if case_id:
        title += f": {case_id}"
    fig.suptitle(title, fontsize=14, fontweight='bold', y=0.98)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)

    print(f"Saved layer sweep panel: {output_path}")


def print_layer_report(results: Dict[str, Any], case_id: str = '') -> None:
    """Print layer comparison report to console."""
    print("\n" + "=" * 80)
    print(f"TARGET LAYER SWEEP REPORT{f': {case_id}' if case_id else ''}")
    print("=" * 80)
    print(f"Timestamp: {datetime.now().isoformat()}")
    print(f"CAM method: {results['cam_method']}")
    print(f"Backbone: {results['backbone']}")
    print(f"Prediction: {results['prediction']['class_name']} "
          f"({results['prediction']['confidence']*100:.1f}%)")
    print()

    # Table header
    print(f"{'Layer':<20} {'FM Size':<10} {'Channels':<10} {'Coverage':<10} {'Peakiness':<10} {'Entropy':<10}")
    print("-" * 70)

    ok_layers = []
    for layer_name, layer_data in results['layers'].items():
        if layer_data['status'] == 'ok':
            m = layer_data['metrics']
            fm = layer_data['feature_map_size']
            ch = layer_data['num_channels']
            print(f"{layer_name:<20} {fm[0]}x{fm[1]:<6} {ch:<10} {m['coverage']:>7.2f}%  "
                  f"{m['peakiness']:>9.2f}  {m['entropy']:>9.2f}")
            ok_layers.append(layer_name)
        else:
            print(f"{layer_name:<20} ERROR: {layer_data.get('error', 'unknown')}")

    print("-" * 70)

    if ok_layers:
        # Highlight best layer for each metric
        print("\nBest by metric:")
        metrics_to_compare = [
            ('coverage', 'lower', 'More focused'),
            ('peakiness', 'higher', 'Sharper peaks'),
            ('entropy', 'lower', 'Less diffuse'),
        ]

        for metric, direction, description in metrics_to_compare:
            values = {l: results['layers'][l]['metrics'][metric] for l in ok_layers}
            if direction == 'higher':
                best = max(values, key=values.get)
            else:
                best = min(values, key=values.get)
            print(f"  {metric}: {best} ({description})")

    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(
        description='Sweep multiple target layers for CAM visualization'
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
        '--layers',
        nargs='+',
        type=str,
        default=None,
        help='Target layers to sweep (e.g., layer3.1.conv2 layer4.1.conv2)'
    )
    parser.add_argument(
        '--outdir',
        type=Path,
        default=None,
        help='Output directory (default: logs/layer_sweep)'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cpu',
        choices=['cpu', 'cuda'],
        help='Device to use'
    )
    parser.add_argument(
        '--cam-method',
        type=str,
        default='gradcam',
        choices=['gradcam', 'gradcampp', 'layercam'],
        help='CAM method to use (default: gradcam)'
    )
    parser.add_argument(
        '--list-layers',
        action='store_true',
        help='List available conv layers and exit'
    )

    args = parser.parse_args()

    # List layers mode
    if args.list_layers:
        import torch
        from model_factory import load_model, get_checkpoint_path, BACKBONE

        print(f"Loading model (backbone: {BACKBONE})...")
        ckpt_path = get_checkpoint_path(purpose='tumor_4class', backbone=BACKBONE)
        model, _, backbone = load_model(
            checkpoint_path=ckpt_path,
            num_classes=4,
            device='cpu',
        )

        layers = list_conv_layers(model)
        print(f"\nAvailable conv layers ({len(layers)} total):")
        print(f"{'#':<4} {'Layer Name':<40} {'Out Ch':<8} {'Kernel'}")
        print("-" * 65)
        for i, layer in enumerate(layers):
            kernel = f"{layer['kernel_size'][0]}x{layer['kernel_size'][1]}"
            print(f"{i+1:<4} {layer['name']:<40} {layer['out_channels']:<8} {kernel}")
        print()
        print("Suggested layers for CAM:")
        for layer in get_default_layers(backbone):
            print(f"  - {layer}")
        return 0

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
        print("Usage:")
        print("  python scripts/sweep_target_layers.py --case Te-no_0010 --layers layer3.1.conv2 layer4.1.conv2")
        print("  python scripts/sweep_target_layers.py --list-layers")
        return 1

    if not image_path.exists():
        print(f"Error: Image not found: {image_path}")
        return 1

    # Determine layers
    if args.layers:
        layers = args.layers
    else:
        # Use defaults
        from model_factory import BACKBONE
        layers = get_default_layers(BACKBONE)
        print(f"Using default layers for {BACKBONE}: {layers}")

    # Determine output directory
    if args.outdir:
        outdir = args.outdir
    else:
        outdir = ROOT / "logs" / "layer_sweep"

    outdir.mkdir(parents=True, exist_ok=True)

    output_png = outdir / f"layer_sweep_{case_id}.png"
    output_json = outdir / f"layer_sweep_{case_id}.json"

    print(f"Input image: {image_path}")
    print(f"Layers: {layers}")
    print(f"CAM method: {args.cam_method}")
    print(f"Output directory: {outdir}")
    print(f"Device: {args.device}")
    print()

    # Run layer sweep
    print("Running layer sweep...")
    results = run_layer_sweep(
        image_path,
        layers=layers,
        device=args.device,
        cam_method=args.cam_method
    )

    # Print report
    print_layer_report(results, case_id)

    # Render panel
    render_layer_sweep(results, output_png, case_id)

    # Save JSON metrics
    json_data = {
        'timestamp': datetime.now().isoformat(),
        'case_id': case_id,
        'image_path': str(image_path),
        'original_size': list(results['original_size']),
        'prediction': results['prediction'],
        'backbone': results['backbone'],
        'cam_method': results['cam_method'],
        'layers': {}
    }

    for layer_name, layer_data in results['layers'].items():
        if layer_data['status'] == 'ok':
            json_data['layers'][layer_name] = {
                'feature_map_size': layer_data['feature_map_size'],
                'num_channels': layer_data['num_channels'],
                'metrics': layer_data['metrics'],
            }
        else:
            json_data['layers'][layer_name] = {
                'status': 'error',
                'error': layer_data.get('error'),
            }

    with open(output_json, 'w') as f:
        json.dump(json_data, f, indent=2)
    print(f"Saved JSON metrics: {output_json}")

    print("\nDone!")
    return 0


if __name__ == '__main__':
    sys.exit(main())
