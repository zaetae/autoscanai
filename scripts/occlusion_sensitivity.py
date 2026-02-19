#!/usr/bin/env python3
"""
Occlusion Sensitivity Testing for Brain MRI Classification

This script:
1. Slides a black square across the image
2. Measures drop in predicted probability
3. Generates an occlusion heatmap
4. Compares with GradCAM
5. Saves side-by-side comparison images

Author: AutoScanAI Team
"""

import sys
from pathlib import Path
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
from tqdm import tqdm

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / 'src'))

from model_factory import load_model

CLASS_NAMES = ['glioma', 'meningioma', 'notumor', 'pituitary']


class OcclusionSensitivity:
    """
    Occlusion sensitivity analysis for CNN interpretability.

    Slides a black square across the image and measures the drop
    in predicted probability to identify important regions.
    """

    def __init__(self, model, device, temperature=1.0, patch_size=32, stride=8):
        """
        Args:
            model: PyTorch model
            device: torch device
            temperature: Temperature for softmax calibration
            patch_size: Size of the occlusion patch (default 32x32)
            stride: Step size for sliding window (default 8)
        """
        self.model = model
        self.device = device
        self.temperature = temperature
        self.patch_size = patch_size
        self.stride = stride

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.Grayscale(num_output_channels=1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])

    def generate_heatmap(self, image_array, target_class=None, use_histeq=True):
        """
        Generate occlusion sensitivity heatmap.

        Args:
            image_array: Grayscale image as numpy array (H, W)
            target_class: Class index to analyze (None = predicted class)
            use_histeq: Whether to apply histogram equalization

        Returns:
            heatmap: Occlusion sensitivity map (normalized 0-1)
            pred_class: Predicted class index
            base_prob: Baseline probability for target class
        """
        # Preprocess image
        if use_histeq:
            image_array = cv2.equalizeHist(image_array.astype(np.uint8))

        img_resized = cv2.resize(image_array, (224, 224))

        # Get baseline prediction
        img_rgb = np.stack([img_resized] * 3, axis=-1)
        pil_img = Image.fromarray(img_rgb.astype(np.uint8))
        img_tensor = self.transform(pil_img).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(img_tensor)
            probs = F.softmax(logits / self.temperature, dim=1)
            pred_class = probs.argmax(dim=1).item()

            if target_class is None:
                target_class = pred_class

            base_prob = probs[0, target_class].item()

        # Calculate heatmap dimensions
        h, w = 224, 224
        heatmap_h = (h - self.patch_size) // self.stride + 1
        heatmap_w = (w - self.patch_size) // self.stride + 1

        heatmap = np.zeros((heatmap_h, heatmap_w))

        # Slide occlusion patch
        for i, y in enumerate(range(0, h - self.patch_size + 1, self.stride)):
            for j, x in enumerate(range(0, w - self.patch_size + 1, self.stride)):
                # Create occluded image
                occluded = img_resized.copy()
                occluded[y:y+self.patch_size, x:x+self.patch_size] = 0  # Black patch

                # Get prediction for occluded image
                occ_rgb = np.stack([occluded] * 3, axis=-1)
                occ_pil = Image.fromarray(occ_rgb.astype(np.uint8))
                occ_tensor = self.transform(occ_pil).unsqueeze(0).to(self.device)

                with torch.no_grad():
                    occ_logits = self.model(occ_tensor)
                    occ_probs = F.softmax(occ_logits / self.temperature, dim=1)
                    occ_prob = occ_probs[0, target_class].item()

                # Store probability drop (higher = more important region)
                heatmap[i, j] = base_prob - occ_prob

        # Resize heatmap to image size
        heatmap_resized = cv2.resize(heatmap, (224, 224))

        # Normalize to 0-1
        heatmap_min = heatmap_resized.min()
        heatmap_max = heatmap_resized.max()
        if heatmap_max > heatmap_min:
            heatmap_normalized = (heatmap_resized - heatmap_min) / (heatmap_max - heatmap_min)
        else:
            heatmap_normalized = np.zeros_like(heatmap_resized)

        return heatmap_normalized, pred_class, base_prob


class GradCAM:
    """
    Gradient-weighted Class Activation Mapping (GradCAM).
    """

    def __init__(self, model, device, temperature=1.0):
        self.model = model
        self.device = device
        self.temperature = temperature

        self.gradients = None
        self.activations = None

        # Register hooks on the last conv layer
        self._register_hooks()

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.Grayscale(num_output_channels=1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])

    def _register_hooks(self):
        """Register forward and backward hooks on the target layer."""
        # Find the last convolutional layer
        target_layer = None
        for name, module in self.model.named_modules():
            if isinstance(module, torch.nn.Conv2d):
                target_layer = module

        if target_layer is None:
            raise ValueError("No Conv2d layer found in model")

        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        target_layer.register_forward_hook(forward_hook)
        target_layer.register_full_backward_hook(backward_hook)

    def generate_heatmap(self, image_array, target_class=None, use_histeq=True):
        """
        Generate GradCAM heatmap.

        Args:
            image_array: Grayscale image as numpy array
            target_class: Class to visualize (None = predicted class)
            use_histeq: Whether to apply histogram equalization

        Returns:
            heatmap: GradCAM heatmap (normalized 0-1)
            pred_class: Predicted class index
            confidence: Prediction confidence
        """
        # Preprocess
        if use_histeq:
            image_array = cv2.equalizeHist(image_array.astype(np.uint8))

        img_resized = cv2.resize(image_array, (224, 224))
        img_rgb = np.stack([img_resized] * 3, axis=-1)
        pil_img = Image.fromarray(img_rgb.astype(np.uint8))
        img_tensor = self.transform(pil_img).unsqueeze(0).to(self.device)
        img_tensor.requires_grad = True

        # Forward pass
        self.model.zero_grad()
        logits = self.model(img_tensor)
        probs = F.softmax(logits / self.temperature, dim=1)

        pred_class_idx = probs.argmax(dim=1).item()
        confidence = probs[0, pred_class_idx].item()

        if target_class is None:
            target_class = pred_class_idx

        # Backward pass
        one_hot = torch.zeros_like(logits)
        one_hot[0, target_class] = 1
        logits.backward(gradient=one_hot)

        # Generate heatmap
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)

        # Resize and normalize
        cam = F.interpolate(cam, size=(224, 224), mode='bilinear', align_corners=False)
        cam = cam.squeeze().cpu().numpy()

        cam_min = cam.min()
        cam_max = cam.max()
        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        return cam, pred_class_idx, confidence


def create_comparison_figure(image, occlusion_map, gradcam_map,
                              pred_class, confidence, filename, save_path):
    """Create side-by-side comparison figure."""

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # Row 1: Original, Occlusion, GradCAM
    # Original image
    axes[0, 0].imshow(image, cmap='gray')
    axes[0, 0].set_title(f'Original Image\nPrediction: {CLASS_NAMES[pred_class]} ({confidence:.1%})',
                         fontsize=11)
    axes[0, 0].axis('off')

    # Occlusion heatmap
    axes[0, 1].imshow(occlusion_map, cmap='jet')
    axes[0, 1].set_title('Occlusion Sensitivity\n(brighter = more important)', fontsize=11)
    axes[0, 1].axis('off')

    # GradCAM heatmap
    axes[0, 2].imshow(gradcam_map, cmap='jet')
    axes[0, 2].set_title('GradCAM\n(brighter = more important)', fontsize=11)
    axes[0, 2].axis('off')

    # Row 2: Overlays
    # Original with occlusion overlay
    axes[1, 0].imshow(image, cmap='gray')
    axes[1, 0].imshow(occlusion_map, cmap='jet', alpha=0.5)
    axes[1, 0].set_title('Occlusion Overlay', fontsize=11)
    axes[1, 0].axis('off')

    # Original with GradCAM overlay
    axes[1, 1].imshow(image, cmap='gray')
    axes[1, 1].imshow(gradcam_map, cmap='jet', alpha=0.5)
    axes[1, 1].set_title('GradCAM Overlay', fontsize=11)
    axes[1, 1].axis('off')

    # Comparison: Difference between methods
    diff = np.abs(occlusion_map - gradcam_map)

    # Calculate overlap (correlation)
    occ_flat = occlusion_map.flatten()
    grad_flat = gradcam_map.flatten()
    correlation = np.corrcoef(occ_flat, grad_flat)[0, 1]

    axes[1, 2].imshow(diff, cmap='RdBu_r')
    axes[1, 2].set_title(f'Difference Map\nCorrelation: {correlation:.3f}', fontsize=11)
    axes[1, 2].axis('off')

    plt.suptitle(f'Occlusion vs GradCAM Comparison: {filename}', fontsize=14, fontweight='bold')
    plt.tight_layout()

    plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()

    return correlation


def main():
    import argparse

    parser = argparse.ArgumentParser(description='Occlusion Sensitivity Analysis')
    parser.add_argument('--model', type=str,
                        default='models/autoscanai_resnet18_finetuned.pth',
                        help='Model checkpoint')
    parser.add_argument('--data-dir', type=str, default='data/Testing',
                        help='Directory with test images')
    parser.add_argument('--output-dir', type=str,
                        default='docs/dicom_pipeline/occlusion_analysis',
                        help='Output directory')
    parser.add_argument('--num-samples', type=int, default=10,
                        help='Number of samples to analyze')
    parser.add_argument('--patch-size', type=int, default=32,
                        help='Occlusion patch size')
    parser.add_argument('--stride', type=int, default=8,
                        help='Stride for sliding window')
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    print("=" * 70)
    print("Occlusion Sensitivity Analysis")
    print("=" * 70)

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")

    # Create output directory
    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load model
    model_path = ROOT / args.model
    print(f"Loading model: {model_path.name}")
    model, temperature, _ = load_model(str(model_path), num_classes=4, device=str(device))
    model.eval()
    temperature = temperature if temperature else 1.0

    # Initialize analyzers
    print(f"Patch size: {args.patch_size}x{args.patch_size}, Stride: {args.stride}")
    occlusion = OcclusionSensitivity(model, device, temperature,
                                      patch_size=args.patch_size, stride=args.stride)
    gradcam = GradCAM(model, device, temperature)

    # Get test images
    data_dir = ROOT / args.data_dir
    samples = []

    for cls in CLASS_NAMES:
        cls_dir = data_dir / cls
        if cls_dir.exists():
            images = list(cls_dir.glob('*.jpg'))[:3]  # 3 per class
            for img_path in images:
                samples.append((img_path, cls))

    # Limit to requested number
    samples = samples[:args.num_samples]

    print(f"\nAnalyzing {len(samples)} samples...")
    print("-" * 70)

    correlations = []

    for i, (img_path, true_class) in enumerate(samples):
        print(f"\n[{i+1}/{len(samples)}] {img_path.name} (true: {true_class})")

        # Load image
        img = np.array(Image.open(img_path).convert('L'))
        img_resized = cv2.resize(img, (224, 224))

        # Generate occlusion heatmap (this takes time)
        print("  Generating occlusion map...", end=" ", flush=True)
        occ_map, pred_class, base_prob = occlusion.generate_heatmap(img)
        print(f"done (pred: {CLASS_NAMES[pred_class]}, conf: {base_prob:.1%})")

        # Generate GradCAM heatmap
        print("  Generating GradCAM...", end=" ", flush=True)
        grad_map, _, confidence = gradcam.generate_heatmap(img)
        print("done")

        # Create comparison figure
        save_path = output_dir / f'comparison_{i+1:02d}_{true_class}_{img_path.stem}.png'
        corr = create_comparison_figure(
            img_resized, occ_map, grad_map,
            pred_class, confidence, img_path.name, save_path
        )
        correlations.append(corr)
        print(f"  Saved: {save_path.name} (correlation: {corr:.3f})")

    # Create summary figure
    print("\n" + "=" * 70)
    print("Creating summary figure...")

    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    fig.suptitle('Occlusion Sensitivity vs GradCAM Summary\n(10 samples from test dataset)',
                 fontsize=14, fontweight='bold')

    for i, (img_path, true_class) in enumerate(samples[:10]):
        row = i // 5
        col = i % 5

        img = np.array(Image.open(img_path).convert('L'))
        img_resized = cv2.resize(img, (224, 224))

        # Quick occlusion (larger stride for speed)
        quick_occ = OcclusionSensitivity(model, device, temperature,
                                          patch_size=32, stride=16)
        occ_map, pred_class, _ = quick_occ.generate_heatmap(img)

        ax = axes[row, col]
        ax.imshow(img_resized, cmap='gray')
        ax.imshow(occ_map, cmap='jet', alpha=0.5)
        ax.set_title(f'{true_class}\n→ {CLASS_NAMES[pred_class]}', fontsize=9)
        ax.axis('off')

    plt.tight_layout()
    summary_path = output_dir / 'occlusion_summary.png'
    plt.savefig(summary_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {summary_path}")

    # Print statistics
    print("\n" + "=" * 70)
    print("SUMMARY STATISTICS")
    print("=" * 70)
    print(f"\nOcclusion vs GradCAM Correlation:")
    print(f"  Mean: {np.mean(correlations):.3f}")
    print(f"  Std:  {np.std(correlations):.3f}")
    print(f"  Min:  {np.min(correlations):.3f}")
    print(f"  Max:  {np.max(correlations):.3f}")

    print(f"\nOutput directory: {output_dir}")
    print(f"Generated {len(samples)} comparison images + 1 summary")

    return 0


if __name__ == '__main__':
    sys.exit(main())
