#!/usr/bin/env python3
"""
GradCAM Case Picker
===================

Automatically picks GradCAM examples for each category based on
computed metrics like coverage%, peakiness, and edge activation.

Categories:
- looks_ok: Focused activation on tumor (2 samples)
- problematic_diffuse: Scattered activation (2 samples)
- skull_background: Edge/skull lighting (1 sample)
- fixed: Before/after improvement (2 samples)

Usage:
    python scripts/pick_gradcam_cases.py
    python scripts/pick_gradcam_cases.py --num-samples 100
    python scripts/pick_gradcam_cases.py --output demo_assets/gradcam_cases

Author: AutoScanAI Team
Date: February 2025
"""

import sys
import json
import argparse
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, asdict
import shutil

import numpy as np
from PIL import Image

# Add src to path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


@dataclass
class CAMMetrics:
    """Metrics computed from a GradCAM heatmap."""
    coverage_percent: float  # % of pixels with activation > threshold
    peakiness: float  # max / mean of active regions (higher = more focused)
    edge_activation_ratio: float  # activation at edges vs total
    entropy: float  # spatial entropy (higher = more diffuse)
    max_activation: float
    mean_activation: float
    center_activation_ratio: float  # activation in center vs total


def compute_cam_metrics(
    heatmap: np.ndarray,
    threshold: float = 0.3,
    edge_margin: float = 0.15,
) -> CAMMetrics:
    """
    Compute metrics from a GradCAM heatmap.

    Args:
        heatmap: 2D array with values 0-1
        threshold: Activation threshold for coverage
        edge_margin: Fraction of image considered "edge" (0.15 = outer 15%)

    Returns:
        CAMMetrics dataclass with computed values
    """
    # Normalize if needed
    if heatmap.max() > 1:
        heatmap = heatmap / heatmap.max()

    h, w = heatmap.shape

    # Coverage: % of pixels above threshold
    active_mask = heatmap > threshold
    coverage_percent = active_mask.sum() / heatmap.size * 100

    # Peakiness: max / mean of active regions
    active_values = heatmap[active_mask]
    if len(active_values) > 0:
        peakiness = heatmap.max() / (active_values.mean() + 1e-8)
    else:
        peakiness = 0.0

    # Edge activation ratio
    margin_h = int(h * edge_margin)
    margin_w = int(w * edge_margin)

    edge_mask = np.zeros_like(heatmap, dtype=bool)
    edge_mask[:margin_h, :] = True  # Top
    edge_mask[-margin_h:, :] = True  # Bottom
    edge_mask[:, :margin_w] = True  # Left
    edge_mask[:, -margin_w:] = True  # Right

    edge_activation = heatmap[edge_mask].sum()
    total_activation = heatmap.sum() + 1e-8
    edge_activation_ratio = edge_activation / total_activation

    # Center activation ratio (complement of edge)
    center_mask = ~edge_mask
    center_activation = heatmap[center_mask].sum()
    center_activation_ratio = center_activation / total_activation

    # Entropy: spatial distribution entropy
    # Flatten and normalize as probability distribution
    flat = heatmap.flatten()
    if flat.sum() > 0:
        prob = flat / flat.sum()
        # Filter zeros for log
        prob_nonzero = prob[prob > 1e-10]
        entropy = -np.sum(prob_nonzero * np.log2(prob_nonzero))
    else:
        entropy = 0.0

    return CAMMetrics(
        coverage_percent=float(coverage_percent),
        peakiness=float(peakiness),
        edge_activation_ratio=float(edge_activation_ratio),
        entropy=float(entropy),
        max_activation=float(heatmap.max()),
        mean_activation=float(heatmap.mean()),
        center_activation_ratio=float(center_activation_ratio),
    )


def classify_cam(metrics: CAMMetrics, confidence: float) -> str:
    """
    Classify a CAM into a category based on metrics.

    Returns:
        Category string: 'looks_ok', 'problematic_diffuse', 'skull_background', or 'unknown'
    """
    # Skull/background: high edge activation
    if metrics.edge_activation_ratio > 0.35:
        return 'skull_background'

    # Diffuse: high coverage, low peakiness
    if metrics.coverage_percent > 40 and metrics.peakiness < 2.0:
        return 'problematic_diffuse'

    # Also diffuse if very high entropy
    if metrics.entropy > 12 and metrics.coverage_percent > 30:
        return 'problematic_diffuse'

    # Looks OK: moderate coverage, reasonable focus, centered, high confidence
    # Relaxed criteria to find more examples
    if (5 <= metrics.coverage_percent <= 40 and
        metrics.peakiness > 1.8 and
        metrics.center_activation_ratio > 0.55 and
        confidence > 0.85):
        return 'looks_ok'

    # Also OK if good peakiness and lower coverage (focused)
    if (metrics.peakiness > 2.0 and
        metrics.coverage_percent < 30 and
        metrics.edge_activation_ratio < 0.25 and
        confidence > 0.8):
        return 'looks_ok'

    # Also OK if very focused
    if metrics.peakiness > 3.0 and metrics.coverage_percent < 25:
        return 'looks_ok'

    return 'unknown'


def generate_gradcam_for_image(
    image_path: Path,
    output_dir: Path,
    device: str = 'cpu',
    _masker_cache: Dict = {},
) -> Tuple[Optional[np.ndarray], Optional[Dict]]:
    """
    Generate GradCAM for an image using the default model.

    Returns:
        Tuple of (heatmap, info_dict) or (None, None) if failed
    """
    try:
        # Import with proper path setup
        import sys
        src_path = str(ROOT / "src")
        if src_path not in sys.path:
            sys.path.insert(0, src_path)

        # Lazy import and cache the masker
        if device not in _masker_cache:
            # Import model_factory directly
            from model_factory import load_model, get_checkpoint_path, BACKBONE
            import torch
            import torch.nn.functional as F
            from PIL import Image
            import torchvision.transforms as transforms

            # Load model
            ckpt_path = get_checkpoint_path(purpose='tumor_4class', backbone=BACKBONE)
            model, temperature, backbone = load_model(
                checkpoint_path=ckpt_path,
                num_classes=4,
                device=device,
            )
            model.eval()

            # Store in cache
            _masker_cache[device] = {
                'model': model,
                'temperature': temperature or 1.0,
                'backbone': backbone,
            }

        cached = _masker_cache[device]
        model = cached['model']

        # Load and preprocess image
        import torch
        import torch.nn.functional as F
        from PIL import Image
        import torchvision.transforms as transforms

        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.Grayscale(num_output_channels=1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485], std=[0.229])
        ])

        img = Image.open(image_path).convert('RGB')
        original_size = img.size
        img_tensor = transform(img).unsqueeze(0).to(device)

        # Forward pass
        with torch.no_grad():
            output = model(img_tensor)
            probs = torch.softmax(output, dim=1)
            confidence, predicted = torch.max(probs, 1)
            pred_class = predicted.item()
            conf_value = confidence.item()

        # Generate GradCAM
        # Get target layer (layer4 for ResNet)
        target_layer = model.layer4[-1]

        activations = []
        gradients = []

        def forward_hook(module, input, output):
            activations.append(output)

        def backward_hook(module, grad_input, grad_output):
            gradients.append(grad_output[0])

        fh = target_layer.register_forward_hook(forward_hook)
        bh = target_layer.register_full_backward_hook(backward_hook)

        # Forward + backward
        output = model(img_tensor)
        model.zero_grad()
        output[0, pred_class].backward()

        fh.remove()
        bh.remove()

        # Compute CAM
        activation = activations[0].detach().cpu().numpy()[0]
        gradient = gradients[0].detach().cpu().numpy()[0]

        weights = np.mean(gradient, axis=(1, 2))
        cam = np.zeros(activation.shape[1:], dtype=np.float32)
        for i, w in enumerate(weights):
            cam += w * activation[i]

        cam = np.maximum(cam, 0)
        if cam.max() > 0:
            cam = cam / cam.max()

        # Resize to original
        from skimage.transform import resize
        heatmap = resize(cam, (original_size[1], original_size[0]), order=1)

        return heatmap, {
            'pred_class': pred_class,
            'confidence': conf_value,
            'class_name': ['glioma', 'meningioma', 'pituitary', 'notumor'][pred_class],
        }

    except Exception as e:
        import traceback
        print(f"  Error generating GradCAM: {e}")
        traceback.print_exc()
        return None, None


def save_gradcam_overlay(
    image_path: Path,
    heatmap: np.ndarray,
    output_path: Path,
    info: Dict,
):
    """Save GradCAM overlay visualization."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    img = Image.open(image_path).convert('L')
    img_array = np.array(img)

    # Resize heatmap to match image
    from skimage.transform import resize
    heatmap_resized = resize(heatmap, img_array.shape, order=1)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(img_array, cmap='gray')
    ax.imshow(heatmap_resized, cmap='jet', alpha=0.5)
    ax.set_title(f"{info['class_name']} ({info['confidence']*100:.1f}%)", fontsize=12)
    ax.axis('off')

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def pick_cases(
    test_dir: Path,
    output_dir: Path,
    num_samples: int = 50,
    device: str = 'cpu',
) -> Dict:
    """
    Analyze test images and pick representative cases for each category.

    Args:
        test_dir: Directory with test images (e.g., data/Testing)
        output_dir: Output directory for cases.json and images
        num_samples: Max number of images to analyze
        device: 'cuda', 'mps', or 'cpu'

    Returns:
        Dict with picked cases for each category
    """
    print("=" * 70)
    print("GradCAM Case Picker")
    print("=" * 70)
    print(f"Test directory: {test_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Max samples: {num_samples}")
    print(f"Device: {device}")
    print("=" * 70)

    # Find test images
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
    all_images = []

    for ext in image_extensions:
        all_images.extend(test_dir.rglob(f'*{ext}'))
        all_images.extend(test_dir.rglob(f'*{ext.upper()}'))

    if not all_images:
        print(f"No images found in {test_dir}")
        return {}

    # Sample if too many
    if len(all_images) > num_samples:
        import random
        random.seed(42)
        all_images = random.sample(all_images, num_samples)

    print(f"\nAnalyzing {len(all_images)} images...")

    # Categorized results
    categories = {
        'looks_ok': [],
        'problematic_diffuse': [],
        'skull_background': [],
        'unknown': [],
    }

    # Process each image
    for i, img_path in enumerate(all_images):
        print(f"\n[{i+1}/{len(all_images)}] {img_path.name}...", end=' ')

        # Generate GradCAM
        heatmap, info = generate_gradcam_for_image(img_path, output_dir, device)

        if heatmap is None:
            print("FAILED")
            continue

        # Compute metrics
        metrics = compute_cam_metrics(heatmap)

        # Classify
        category = classify_cam(metrics, info['confidence'])
        print(f"{category.upper()} (cov={metrics.coverage_percent:.1f}%, peak={metrics.peakiness:.2f})")

        # Store result
        case_data = {
            'id': img_path.stem,
            'image_path': str(img_path.relative_to(ROOT)),
            'class_predicted': info['class_name'],
            'confidence': info['confidence'],
            'metrics': asdict(metrics),
            'heatmap': heatmap,  # Keep for saving later
            'source_path': img_path,
        }

        categories[category].append(case_data)

    # Select best cases for each category
    print("\n" + "=" * 70)
    print("Selecting Best Cases")
    print("=" * 70)

    selected = {
        'looks_ok': {'samples': [], 'target_count': 2},
        'problematic_diffuse': {'samples': [], 'target_count': 2},
        'skull_background': {'samples': [], 'target_count': 1},
        'fixed': {'samples': [], 'target_count': 2},  # Placeholder
    }

    # Sort and pick best for 'looks_ok' (highest peakiness + confidence)
    looks_ok = sorted(
        categories['looks_ok'],
        key=lambda x: x['metrics']['peakiness'] * x['confidence'],
        reverse=True
    )
    selected['looks_ok']['samples'] = looks_ok[:2]

    # Sort and pick for 'problematic_diffuse' (highest coverage, lowest peakiness)
    diffuse = sorted(
        categories['problematic_diffuse'],
        key=lambda x: x['metrics']['coverage_percent'] / (x['metrics']['peakiness'] + 1),
        reverse=True
    )
    selected['problematic_diffuse']['samples'] = diffuse[:2]

    # Sort and pick for 'skull_background' (highest edge ratio)
    skull = sorted(
        categories['skull_background'],
        key=lambda x: x['metrics']['edge_activation_ratio'],
        reverse=True
    )
    selected['skull_background']['samples'] = skull[:1]

    # Save selected cases
    output_dir.mkdir(parents=True, exist_ok=True)
    cases_json = {
        '_description': 'Auto-picked GradCAM cases for demo/presentation',
        '_generated': datetime.now().isoformat(),
        '_total_analyzed': len(all_images),
        'categories': {},
    }

    for cat_name, cat_data in selected.items():
        cases_json['categories'][cat_name] = {
            'description': {
                'looks_ok': 'Good GradCAM - focused activation on tumor region',
                'problematic_diffuse': 'Problematic - scattered/diffuse activation',
                'skull_background': 'Problematic - activation on skull/background',
                'fixed': 'Fixed - improved after preprocessing (manual)',
            }.get(cat_name, ''),
            'samples': [],
        }

        for sample in cat_data['samples']:
            # Save GradCAM overlay
            gradcam_filename = f"{cat_name}_{sample['id']}_gradcam.png"
            gradcam_path = output_dir / gradcam_filename

            save_gradcam_overlay(
                sample['source_path'],
                sample['heatmap'],
                gradcam_path,
                {'class_name': sample['class_predicted'], 'confidence': sample['confidence']},
            )

            # Copy original image
            orig_filename = f"{cat_name}_{sample['id']}_original{sample['source_path'].suffix}"
            orig_path = output_dir / orig_filename
            shutil.copy(sample['source_path'], orig_path)

            # Add to JSON (without numpy arrays)
            sample_json = {
                'id': sample['id'],
                'image_path': str(orig_path.relative_to(ROOT)),
                'gradcam_path': str(gradcam_path.relative_to(ROOT)),
                'class_predicted': sample['class_predicted'],
                'confidence': round(sample['confidence'], 4),
                'metrics': {k: round(v, 4) for k, v in sample['metrics'].items()},
            }
            cases_json['categories'][cat_name]['samples'].append(sample_json)

            print(f"  {cat_name}: {sample['id']} -> {gradcam_filename}")

    # Add placeholder for 'fixed' category
    cases_json['categories']['fixed']['samples'] = [
        {
            'id': 'placeholder_before_after_1',
            'note': 'Add manually - requires before/after comparison',
            'before_path': None,
            'after_path': None,
        },
        {
            'id': 'placeholder_before_after_2',
            'note': 'Add manually - requires before/after comparison',
            'before_path': None,
            'after_path': None,
        },
    ]

    # Save JSON
    json_path = output_dir / 'cases.json'
    with open(json_path, 'w') as f:
        json.dump(cases_json, f, indent=2)

    print(f"\nSaved manifest: {json_path}")

    # Summary
    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)
    for cat_name, cat_data in selected.items():
        count = len(cat_data['samples'])
        target = cat_data['target_count']
        status = 'OK' if count >= target else f'NEED {target - count} MORE'
        print(f"  {cat_name}: {count}/{target} samples [{status}]")

    print("\nDone!")

    return cases_json


def main():
    parser = argparse.ArgumentParser(description='Pick GradCAM cases for demo')

    parser.add_argument(
        '--test-dir',
        type=str,
        default=None,
        help='Test images directory (default: data/Testing)'
    )

    parser.add_argument(
        '--output',
        type=str,
        default='demo_assets/gradcam_cases',
        help='Output directory (default: demo_assets/gradcam_cases)'
    )

    parser.add_argument(
        '--num-samples',
        type=int,
        default=50,
        help='Max images to analyze (default: 50)'
    )

    parser.add_argument(
        '--device',
        type=str,
        default='cpu',
        choices=['cpu', 'cuda', 'mps'],
        help='Device for model inference'
    )

    args = parser.parse_args()

    # Resolve paths
    if args.test_dir:
        test_dir = Path(args.test_dir)
    else:
        test_dir = ROOT / 'data' / 'Testing'
        if not test_dir.exists():
            test_dir = ROOT / 'data' / 'maxwell_brain_tumor'

    output_dir = ROOT / args.output

    if not test_dir.exists():
        print(f"Error: Test directory not found: {test_dir}")
        return 1

    # Auto-detect device
    device = args.device
    if device == 'cuda':
        import torch
        if not torch.cuda.is_available():
            print("CUDA not available, falling back to CPU")
            device = 'cpu'

    # Run picker
    pick_cases(
        test_dir=test_dir,
        output_dir=output_dir,
        num_samples=args.num_samples,
        device=device,
    )

    return 0


if __name__ == '__main__':
    sys.exit(main())
