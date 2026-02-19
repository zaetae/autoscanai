#!/usr/bin/env python3
"""
GradCAM Mapping Debug Visualization
====================================

Generates a multi-panel PNG showing each stage of the GradCAM pipeline:
1. Original image (e.g., 512x512)
2. Model input tensor visualized (224x224)
3. Raw CAM at feature map resolution (e.g., 7x7) upsampled to 224
4. CAM upsampled to original resolution (512)
5. Overlay on original resolution (512)

Also outputs JSON with size metadata.

Usage:
    python scripts/render_gradcam_mapping_debug.py --image path/to/image.jpg
    python scripts/render_gradcam_mapping_debug.py --case Te-no_0010
    python scripts/render_gradcam_mapping_debug.py --case Te-gl_0001 --output out.png

Author: AutoScanAI Team
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Tuple, Dict, Any

import numpy as np

# Project root
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def find_case_image(case_id: str) -> Optional[Path]:
    """
    Find image path from case ID like 'Te-no_0010' or 'Te-gl_0001'.

    Searches in data/Testing/{class}/ directories.
    """
    # Parse case ID to determine class
    prefix_to_class = {
        'Te-no': 'notumor',
        'Te-gl': 'glioma',
        'Te-me': 'meningioma',
        'Te-pi': 'pituitary',
    }

    test_dir = ROOT / "data" / "Testing"
    if not test_dir.exists():
        return None

    # Try direct filename match
    for class_name in ['notumor', 'glioma', 'meningioma', 'pituitary']:
        class_dir = test_dir / class_name
        if not class_dir.exists():
            continue

        # Try exact match
        for ext in ['.jpg', '.png', '.jpeg']:
            candidate = class_dir / f"{case_id}{ext}"
            if candidate.exists():
                return candidate

        # Try glob match (handles variations)
        matches = list(class_dir.glob(f"{case_id}*"))
        if matches:
            return matches[0]

    return None


def run_gradcam_pipeline(
    image_path: Path,
    device: str = 'cpu'
) -> Dict[str, Any]:
    """
    Run GradCAM and capture all intermediate stages.

    Returns dict with:
        - original_image: numpy array at original size
        - model_input: numpy array of preprocessed tensor (224x224)
        - cam_raw: raw CAM at feature map size (e.g., 7x7)
        - cam_224: CAM upsampled to 224x224
        - cam_original: CAM upsampled to original size
        - overlay: overlay on original image
        - sizes: dict with all size info
        - prediction: prediction info
    """
    import torch
    import torch.nn.functional as F
    from PIL import Image
    import torchvision.transforms as transforms
    from skimage.transform import resize as sk_resize

    # Import model utilities (reuse existing code)
    from model_factory import load_model, get_checkpoint_path, BACKBONE

    # Load original image
    img_pil = Image.open(image_path).convert('RGB')
    original_size = img_pil.size  # (W, H)
    original_array = np.array(img_pil)

    # Preprocessing transform (same as app)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485], std=[0.229])
    ])

    img_tensor = transform(img_pil).unsqueeze(0).to(device)

    # Visualize model input (denormalize for display)
    model_input_tensor = img_tensor[0, 0].cpu().numpy()
    # Denormalize: x * std + mean
    model_input_vis = model_input_tensor * 0.229 + 0.485
    model_input_vis = np.clip(model_input_vis, 0, 1)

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

    # GradCAM computation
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
    activation = activations[0].detach().cpu().numpy()[0]  # (C, H, W)
    gradient = gradients[0].detach().cpu().numpy()[0]      # (C, H, W)

    # Raw CAM size (feature map resolution)
    cam_raw_size = (activation.shape[1], activation.shape[2])  # (H, W)

    # GAP of gradients -> weights
    weights = np.mean(gradient, axis=(1, 2))

    # Weighted sum
    cam_raw = np.zeros(activation.shape[1:], dtype=np.float32)
    for i, w in enumerate(weights):
        cam_raw += w * activation[i]

    # ReLU + normalize
    cam_raw = np.maximum(cam_raw, 0)
    if cam_raw.max() > 0:
        cam_raw_norm = cam_raw / cam_raw.max()
    else:
        cam_raw_norm = cam_raw

    # Upsample to 224x224
    cam_224 = sk_resize(cam_raw_norm, (224, 224), order=3, preserve_range=True)
    cam_224 = np.clip(cam_224, 0, 1)
    if cam_224.max() > 0:
        cam_224 = cam_224 / cam_224.max()

    # Upsample to original size (using guided upsampling from our module)
    try:
        from tumor_mask_from_gradcam import guided_upsample_cam
        guide_img = np.array(img_pil.convert('L')).astype(np.float32)
        cam_original = guided_upsample_cam(
            cam_low=cam_raw_norm,
            guide_image=guide_img,
            target_size=(original_size[1], original_size[0]),  # (H, W)
            sigma_spatial=8.0,
            sigma_intensity=0.1
        )
        resize_method = 'guided_upsample'
    except ImportError:
        # Fallback to bicubic
        cam_original = sk_resize(
            cam_raw_norm,
            (original_size[1], original_size[0]),
            order=3, preserve_range=True
        )
        cam_original = np.clip(cam_original, 0, 1)
        if cam_original.max() > 0:
            cam_original = cam_original / cam_original.max()
        resize_method = 'bicubic'

    # Create overlay
    import matplotlib.pyplot as plt
    cmap = plt.colormaps.get_cmap('jet')
    cam_colored = (cmap(cam_original)[:, :, :3] * 255).astype(np.float32)

    alpha = 0.5
    overlay = original_array.astype(np.float32) * (1 - alpha * cam_original[:, :, np.newaxis]) + \
              cam_colored * alpha * cam_original[:, :, np.newaxis]
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)

    # Size info
    sizes = {
        'original_size': list(original_size),  # [W, H]
        'original_shape': list(original_array.shape),  # [H, W, C]
        'model_input_size': [224, 224],
        'cam_raw_size': list(cam_raw_size),  # [H, W] e.g., [7, 7]
        'resize_method': resize_method,
        'backbone': backbone,
    }

    prediction = {
        'class_idx': pred_class,
        'class_name': class_names[pred_class],
        'confidence': conf_value,
        'all_probs': {name: float(probs[0, i]) for i, name in enumerate(class_names)},
    }

    return {
        'original_image': original_array,
        'model_input': model_input_vis,
        'cam_raw': cam_raw_norm,
        'cam_224': cam_224,
        'cam_original': cam_original,
        'overlay': overlay,
        'sizes': sizes,
        'prediction': prediction,
    }


def render_panel(
    result: Dict[str, Any],
    output_path: Path,
    case_id: str = ''
) -> None:
    """
    Render multi-panel PNG visualization.
    """
    import matplotlib.pyplot as plt
    from skimage.transform import resize as sk_resize

    fig, axes = plt.subplots(1, 5, figsize=(25, 5))

    sizes = result['sizes']
    pred = result['prediction']

    # Panel 1: Original image
    ax = axes[0]
    ax.imshow(result['original_image'])
    ax.set_title(f"1. Original Image\n{sizes['original_shape'][1]}x{sizes['original_shape'][0]}",
                 fontsize=11, fontweight='bold')
    ax.axis('off')

    # Panel 2: Model input (224x224)
    ax = axes[1]
    ax.imshow(result['model_input'], cmap='gray', vmin=0, vmax=1)
    ax.set_title(f"2. Model Input\n{sizes['model_input_size'][0]}x{sizes['model_input_size'][1]}",
                 fontsize=11, fontweight='bold')
    ax.axis('off')

    # Panel 3: Raw CAM upsampled to 224
    ax = axes[2]
    # Upsample raw CAM to 224 for display
    cam_raw_224 = sk_resize(result['cam_raw'], (224, 224), order=0, preserve_range=True)
    im = ax.imshow(cam_raw_224, cmap='jet', vmin=0, vmax=1)
    ax.set_title(f"3. Raw CAM ({sizes['cam_raw_size'][0]}x{sizes['cam_raw_size'][1]})\nupsampled to 224",
                 fontsize=11, fontweight='bold')
    ax.axis('off')
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Panel 4: CAM at original resolution
    ax = axes[3]
    im = ax.imshow(result['cam_original'], cmap='jet', vmin=0, vmax=1)
    ax.set_title(f"4. CAM at Original\n{sizes['original_shape'][1]}x{sizes['original_shape'][0]}\n({sizes['resize_method']})",
                 fontsize=11, fontweight='bold')
    ax.axis('off')
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # Panel 5: Overlay
    ax = axes[4]
    ax.imshow(result['overlay'])
    ax.set_title(f"5. Overlay\nPred: {pred['class_name']} ({pred['confidence']*100:.1f}%)",
                 fontsize=11, fontweight='bold')
    ax.axis('off')

    # Main title
    title = f"GradCAM Mapping Debug"
    if case_id:
        title += f": {case_id}"
    fig.suptitle(title, fontsize=14, fontweight='bold', y=1.02)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)

    print(f"Saved visualization: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Generate GradCAM mapping debug visualization'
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
        '--output',
        type=Path,
        default=None,
        help='Output PNG path (default: reports/gradcam_mapping_debug_{case}.png)'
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
        print("  python scripts/render_gradcam_mapping_debug.py --case Te-no_0010")
        print("  python scripts/render_gradcam_mapping_debug.py --image path/to/image.jpg")
        return 1

    if not image_path.exists():
        print(f"Error: Image not found: {image_path}")
        return 1

    # Determine output path
    if args.output:
        output_path = args.output
    else:
        reports_dir = ROOT / "reports"
        reports_dir.mkdir(exist_ok=True)
        output_path = reports_dir / f"gradcam_mapping_debug_{case_id}.png"

    json_output_path = output_path.with_suffix('.json')

    print(f"Input image: {image_path}")
    print(f"Output PNG: {output_path}")
    print(f"Output JSON: {json_output_path}")
    print(f"Device: {args.device}")
    print()

    # Run pipeline
    print("Running GradCAM pipeline...")
    result = run_gradcam_pipeline(image_path, device=args.device)

    # Print size info
    sizes = result['sizes']
    pred = result['prediction']

    print()
    print("=" * 60)
    print("SIZE METADATA")
    print("=" * 60)
    print(f"  original_size:    {sizes['original_size'][0]} x {sizes['original_size'][1]} (W x H)")
    print(f"  model_input_size: {sizes['model_input_size'][0]} x {sizes['model_input_size'][1]}")
    print(f"  cam_raw_size:     {sizes['cam_raw_size'][0]} x {sizes['cam_raw_size'][1]}")
    print(f"  resize_method:    {sizes['resize_method']}")
    print(f"  backbone:         {sizes['backbone']}")
    print()
    print("PREDICTION")
    print(f"  class: {pred['class_name']} ({pred['class_idx']})")
    print(f"  confidence: {pred['confidence']*100:.2f}%")
    print("=" * 60)

    # Render panel
    render_panel(result, output_path, case_id)

    # Save JSON
    json_data = {
        'case_id': case_id,
        'image_path': str(image_path),
        'original_size': sizes['original_size'],
        'model_input_size': sizes['model_input_size'],
        'cam_raw_size': sizes['cam_raw_size'],
        'resize_method': sizes['resize_method'],
        'backbone': sizes['backbone'],
        'prediction': pred,
    }

    with open(json_output_path, 'w') as f:
        json.dump(json_data, f, indent=2)
    print(f"Saved JSON: {json_output_path}")

    print()
    print("Done!")

    return 0


if __name__ == '__main__':
    sys.exit(main())
