#!/usr/bin/env python3
"""
Demo: Brain Mask Applied to CAM
================================

Demonstrates the effect of brain masking on GradCAM heatmaps using
a real MRI image from the uploads folder.

Creates before/after comparison visualizations.

Usage:
    python scripts/demo_brain_mask_cam.py

Author: AutoScanAI Team
Date: January 2025
"""

import sys
from pathlib import Path
import numpy as np
from PIL import Image
import torch

# Add src to path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from brain_mask import (
    extract_brain_mask,
    apply_brain_mask_to_cam,
    create_brain_mask_comparison,
    process_cam_with_brain_mask,
)
from model_factory import load_model, MODELS_DIR
from transforms_config import get_inference_transforms, IMG_SIZE

# Optional: GradCAM
try:
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    HAS_GRADCAM = True
except ImportError:
    HAS_GRADCAM = False


def load_mri_image(image_path: Path) -> tuple:
    """Load and preprocess an MRI image."""
    img = Image.open(image_path)

    # Keep original for display
    if img.mode != 'L':
        img_gray = img.convert('L')
    else:
        img_gray = img

    original_array = np.array(img_gray)

    # Transform for model
    transform = get_inference_transforms()
    tensor = transform(img_gray).unsqueeze(0)

    return original_array, tensor, img_gray


def generate_gradcam(model, input_tensor, target_class, device='cpu'):
    """Generate GradCAM heatmap."""
    if not HAS_GRADCAM:
        # Return fake CAM for demo
        size = input_tensor.shape[-1]
        cam = np.random.rand(size, size).astype(np.float32) * 0.5
        # Add hotspot
        y, x = np.ogrid[:size, :size]
        center = size // 2
        hotspot = ((x - center + 20) ** 2 + (y - center - 10) ** 2) < 900
        cam[hotspot] = 0.8
        return cam

    model = model.to(device)
    model.eval()

    for p in model.parameters():
        p.requires_grad_(True)

    input_tensor = input_tensor.to(device).requires_grad_(True)

    target_layers = [model.layer4[-1]]
    targets = [ClassifierOutputTarget(target_class)]

    with GradCAM(model=model, target_layers=target_layers) as cam:
        grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0]

    return grayscale_cam


def main():
    print("=" * 70)
    print("BRAIN MASK + CAM DEMO")
    print("=" * 70)

    # Find a test image
    uploads_dir = ROOT / "uploads"
    test_images = list(uploads_dir.glob("*.jpg")) + list(uploads_dir.glob("*.png"))

    # Filter to likely MRI images
    mri_images = [p for p in test_images if "MRI" in p.name or "Te-" in p.name or "glioma" in p.name]

    if not mri_images:
        mri_images = test_images[:5]

    if not mri_images:
        print("No test images found. Using synthetic data.")
        # Create synthetic
        size = 224
        mri_array = np.zeros((size, size), dtype=np.float32)
        y, x = np.ogrid[:size, :size]
        center = size // 2
        brain = ((x - center) ** 2 / (0.4 * size) ** 2 +
                 (y - center) ** 2 / (0.45 * size) ** 2) < 1
        mri_array[brain] = 0.5 + np.random.rand(brain.sum()) * 0.3
        mri_array = (mri_array * 255).astype(np.uint8)

        cam = np.zeros((size, size), dtype=np.float32)
        tumor = ((x - center - 20) ** 2 + (y - center + 10) ** 2) < 400
        cam[tumor] = 0.8
        outside = ((x - 30) ** 2 + (y - 30) ** 2) < 200
        cam[outside] = 0.6

        image_name = "synthetic"
    else:
        # Use real image
        image_path = mri_images[0]
        print(f"\nUsing test image: {image_path.name}")

        mri_array, input_tensor, _ = load_mri_image(image_path)
        image_name = image_path.stem

        # Try to load model and generate real CAM
        model_path = MODELS_DIR / "autoscanai_resnet18_maxwell_aug_ft_calibrated.pth"

        if model_path.exists() and HAS_GRADCAM:
            print("Loading model for GradCAM...")
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            model, _, _ = load_model(model_path, num_classes=4, device=device)

            # Get prediction
            model.eval()
            with torch.no_grad():
                output = model(input_tensor.to(device))
                pred_class = output.argmax(dim=1).item()
                probs = torch.softmax(output, dim=1)[0]
                print(f"Predicted class: {pred_class} (prob: {probs[pred_class]:.2%})")

            # Generate GradCAM
            print("Generating GradCAM...")
            cam = generate_gradcam(model, input_tensor, pred_class, device)

            # Resize CAM to original image size
            from skimage.transform import resize as sk_resize
            cam = sk_resize(cam, mri_array.shape, order=1, preserve_range=True)
        else:
            print("Model not found or GradCAM not available. Using synthetic CAM.")
            # Create synthetic CAM
            cam = np.zeros(mri_array.shape, dtype=np.float32)
            h, w = mri_array.shape
            y, x = np.ogrid[:h, :w]
            # Hotspot based on bright region in image
            bright_mask = mri_array > np.percentile(mri_array, 70)
            if bright_mask.sum() > 0:
                bright_y, bright_x = np.where(bright_mask)
                center_y, center_x = bright_y.mean(), bright_x.mean()
            else:
                center_y, center_x = h // 2, w // 2

            hotspot = ((x - center_x) ** 2 + (y - center_y) ** 2) < (min(h, w) // 8) ** 2
            cam[hotspot] = 0.8

            # Add spurious activation in corner
            corner = ((x - w * 0.1) ** 2 + (y - h * 0.1) ** 2) < (min(h, w) // 10) ** 2
            cam[corner] = 0.5

    print(f"\nMRI shape: {mri_array.shape}")
    print(f"CAM shape: {cam.shape}")

    # Extract brain mask
    print("\nExtracting brain mask...")
    brain_mask = extract_brain_mask(mri_array, method="otsu")
    print(f"Brain mask coverage: {brain_mask.sum()/brain_mask.size:.1%}")

    # Apply mask to CAM
    print("Applying brain mask to CAM...")
    masked_cam = apply_brain_mask_to_cam(cam, brain_mask, soft_edge=True)

    # Statistics
    orig_sum = cam.sum()
    masked_sum = masked_cam.sum()
    reduction = (orig_sum - masked_sum) / orig_sum * 100 if orig_sum > 0 else 0

    print(f"\nResults:")
    print(f"  Original CAM sum: {orig_sum:.1f}")
    print(f"  Masked CAM sum: {masked_sum:.1f}")
    print(f"  Reduction: {reduction:.1f}%")

    # Create comparison visualization
    output_dir = ROOT / "reports" / "brain_mask_demo"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / f"brain_mask_comparison_{image_name}.png"

    print(f"\nCreating visualization...")
    create_brain_mask_comparison(
        mri_array, cam, masked_cam, brain_mask,
        output_path=str(output_path),
        title=f"Brain Mask Effect on CAM - {image_name}"
    )

    print(f"\n{'=' * 70}")
    print(f"Visualization saved to: {output_path}")
    print(f"{'=' * 70}")

    # Also process multiple images if available
    if len(mri_images) > 1:
        print(f"\nProcessing {min(3, len(mri_images))} more images...")

        for img_path in mri_images[1:4]:
            try:
                mri_arr, _, _ = load_mri_image(img_path)

                # Synthetic CAM for quick demo
                cam_synth = np.zeros(mri_arr.shape, dtype=np.float32)
                h, w = mri_arr.shape
                y, x = np.ogrid[:h, :w]
                center_y, center_x = h // 2, w // 2
                hotspot = ((x - center_x + np.random.randint(-30, 30)) ** 2 +
                          (y - center_y + np.random.randint(-30, 30)) ** 2) < (min(h, w) // 8) ** 2
                cam_synth[hotspot] = 0.7 + np.random.rand() * 0.3

                # Corner artifact
                cam_synth[:h//6, :w//6] = 0.4

                result = process_cam_with_brain_mask(mri_arr, cam_synth, return_all=True)

                out_path = output_dir / f"brain_mask_comparison_{img_path.stem}.png"
                create_brain_mask_comparison(
                    mri_arr, cam_synth, result['masked_cam'], result['brain_mask'],
                    output_path=str(out_path),
                    title=f"Brain Mask Effect - {img_path.stem}"
                )
                print(f"  Saved: {img_path.stem} (reduction: {result['cam_reduction']:.1%})")

            except Exception as e:
                print(f"  Error processing {img_path.name}: {e}")

    print(f"\nAll visualizations saved to: {output_dir}")


if __name__ == "__main__":
    main()
