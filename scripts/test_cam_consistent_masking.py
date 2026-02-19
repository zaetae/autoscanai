#!/usr/bin/env python3
"""
Brain Masking Test for CAM-Consistent Model

Tests whether the CAM-consistent model properly focuses on brain structures.
"""

import sys
from pathlib import Path
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / 'src'))

CLASS_NAMES = ['glioma', 'meningioma', 'notumor', 'pituitary']


class CAMConsistencyModel(nn.Module):
    """Same model architecture as training."""

    def __init__(self, num_classes=4):
        super().__init__()
        self.backbone = models.resnet18(weights=None)
        self.backbone.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(num_features, num_classes)
        self.temperature = nn.Parameter(torch.ones(1))
        self.target_layer = self.backbone.layer4[-1].conv2

    def forward(self, x):
        return self.backbone(x) / self.temperature


def create_brain_mask(image):
    """Create mask identifying brain region."""
    if image.dtype != np.uint8:
        image = (image * 255).astype(np.uint8)

    blurred = cv2.GaussianBlur(image, (5, 5), 0)
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        mask = np.zeros_like(mask)
        cv2.drawContours(mask, [largest], -1, 255, -1)

    return mask


def mask_brain_region(image, mask):
    """Remove brain region."""
    masked = image.copy()
    masked[mask > 127] = 0
    return masked


def preprocess_image(img_array, use_histeq=True):
    """Preprocess image."""
    if use_histeq:
        img_array = cv2.equalizeHist(img_array.astype(np.uint8))

    img_rgb = np.stack([img_array] * 3, axis=-1)
    pil_img = Image.fromarray(img_rgb.astype(np.uint8))

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    return transform(pil_img).unsqueeze(0)


def classify(model, img_tensor, device):
    """Run classification."""
    img_tensor = img_tensor.to(device)

    with torch.no_grad():
        logits = model(img_tensor)
        probs = F.softmax(logits, dim=1)[0].cpu().numpy()

    pred_idx = probs.argmax()
    return {
        'prediction': CLASS_NAMES[pred_idx],
        'confidence': float(probs[pred_idx]),
    }


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='models/autoscanai_cam_consistent.pth')
    parser.add_argument('--data-dir', type=str, default='data/Testing')
    parser.add_argument('--num-samples', type=int, default=20)
    parser.add_argument('--threshold', type=float, default=0.4)
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    print("=" * 70)
    print("BRAIN MASKING TEST - CAM CONSISTENT MODEL")
    print("=" * 70)

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Load model
    model_path = ROOT / args.model
    print(f"Loading: {model_path.name}")

    model = CAMConsistencyModel(num_classes=4)
    checkpoint = torch.load(str(model_path), map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    print(f"Loaded model from epoch {checkpoint.get('epoch', 'N/A')}")

    # Collect samples
    data_dir = ROOT / args.data_dir
    samples = []
    for cls in CLASS_NAMES:
        cls_dir = data_dir / cls
        if cls_dir.exists():
            images = list(cls_dir.glob('*.jpg'))[:5]
            for img_path in images:
                samples.append((img_path, cls))
    samples = samples[:args.num_samples]

    print(f"\nTesting {len(samples)} samples...")
    print(f"Threshold: {args.threshold:.0%}")
    print("-" * 70)

    passed = 0
    failed = 0
    results = []

    for i, (img_path, true_class) in enumerate(samples):
        img = np.array(Image.open(img_path).convert('L'))
        img_resized = cv2.resize(img, (224, 224))

        mask = create_brain_mask(img_resized)
        masked_img = mask_brain_region(img_resized, mask)

        orig_tensor = preprocess_image(img_resized, use_histeq=True)
        masked_tensor = preprocess_image(masked_img, use_histeq=True)

        orig_result = classify(model, orig_tensor, device)
        masked_result = classify(model, masked_tensor, device)

        conf_drop = orig_result['confidence'] - masked_result['confidence']
        test_passed = masked_result['confidence'] < args.threshold

        if test_passed:
            passed += 1
            status = "✓ PASS"
        else:
            failed += 1
            status = "✗ FAIL"

        results.append({
            'image': img_path.name,
            'orig_conf': orig_result['confidence'],
            'masked_conf': masked_result['confidence'],
            'passed': test_passed
        })

        print(f"[{i+1:2d}/{len(samples)}] {img_path.name[:25]:<25} "
              f"Orig: {orig_result['confidence']:.1%} → Masked: {masked_result['confidence']:.1%} "
              f"(drop: {conf_drop:+.1%}) {status}")

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"  Passed: {passed}/{len(samples)} ({passed/len(samples):.0%})")
    print(f"  Failed: {failed}/{len(samples)} ({failed/len(samples):.0%})")

    avg_orig = np.mean([r['orig_conf'] for r in results])
    avg_masked = np.mean([r['masked_conf'] for r in results])
    print(f"\n  Average original confidence: {avg_orig:.1%}")
    print(f"  Average masked confidence: {avg_masked:.1%}")
    print(f"  Average confidence drop: {avg_orig - avg_masked:+.1%}")

    # Create visualization
    output_dir = ROOT / 'docs' / 'dicom_pipeline' / 'masking_test_cam_consistent'
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(4, 5, figsize=(20, 16))

    for i, (img_path, true_class) in enumerate(samples[:20]):
        row = i // 5
        col = i % 5

        img = np.array(Image.open(img_path).convert('L'))
        img_resized = cv2.resize(img, (224, 224))
        mask = create_brain_mask(img_resized)
        masked_img = mask_brain_region(img_resized, mask)

        orig_tensor = preprocess_image(img_resized, use_histeq=True)
        masked_tensor = preprocess_image(masked_img, use_histeq=True)
        orig_result = classify(model, orig_tensor, device)
        masked_result = classify(model, masked_tensor, device)

        # Show masked image with overlay
        ax = axes[row, col]
        ax.imshow(masked_img, cmap='gray')
        status = "PASS" if masked_result['confidence'] < args.threshold else "FAIL"
        color = 'green' if status == "PASS" else 'red'
        ax.set_title(f"{true_class}\n{orig_result['confidence']:.0%}→{masked_result['confidence']:.0%}\n{status}",
                    fontsize=9, color=color)
        ax.axis('off')

    plt.suptitle(f'Brain Masking Test - CAM Consistent Model\n'
                 f'Pass rate: {passed/len(samples):.0%} (threshold: {args.threshold:.0%})',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_dir / 'masking_test_results.png', dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"\nVisualization saved: {output_dir / 'masking_test_results.png'}")

    return 0 if passed / len(samples) >= 0.5 else 1


if __name__ == '__main__':
    sys.exit(main())
