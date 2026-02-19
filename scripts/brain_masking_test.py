#!/usr/bin/env python3
"""
Brain Region Masking Test

This test validates that the model is actually looking at brain structures
rather than background artifacts by:
1. Masking out the brain region (keeping only background/skull)
2. Running classification on masked images
3. Asserting confidence drops below threshold (default 0.4)
4. Logging any failures where model remains confident on background-only images

A well-trained model should become uncertain when the brain is removed.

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
from datetime import datetime

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / 'src'))

from model_factory import load_model

CLASS_NAMES = ['glioma', 'meningioma', 'notumor', 'pituitary']


def create_brain_mask(image, method='otsu'):
    """
    Create a mask that identifies the brain region.

    Args:
        image: Grayscale image (H, W)
        method: 'otsu', 'adaptive', or 'morphological'

    Returns:
        Binary mask where 1 = brain region, 0 = background
    """
    # Ensure uint8
    if image.dtype != np.uint8:
        image = (image * 255).astype(np.uint8)

    if method == 'otsu':
        # Otsu's thresholding
        _, mask = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    elif method == 'adaptive':
        # Adaptive thresholding
        mask = cv2.adaptiveThreshold(image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                      cv2.THRESH_BINARY, 21, 5)
    else:
        # Morphological approach - more robust
        # Apply Gaussian blur
        blurred = cv2.GaussianBlur(image, (5, 5), 0)

        # Otsu threshold
        _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Morphological operations to clean up
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

        # Fill holes - find contours and fill largest one
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest = max(contours, key=cv2.contourArea)
            mask = np.zeros_like(mask)
            cv2.drawContours(mask, [largest], -1, 255, -1)

    return mask


def mask_brain_region(image, mask):
    """
    Remove brain region, keeping only background/skull.

    Args:
        image: Original grayscale image
        mask: Binary mask (255 = brain, 0 = background)

    Returns:
        Image with brain region set to black (0)
    """
    masked = image.copy()
    masked[mask > 127] = 0  # Set brain region to black
    return masked


def preprocess_image(img_array, use_histeq=True):
    """Preprocess image for model input."""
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


def classify(model, img_tensor, temperature, device):
    """Run classification."""
    img_tensor = img_tensor.to(device)

    with torch.no_grad():
        logits = model(img_tensor)
        probs = F.softmax(logits / temperature, dim=1)[0].cpu().numpy()

    pred_idx = probs.argmax()

    return {
        'prediction': CLASS_NAMES[pred_idx],
        'confidence': float(probs[pred_idx]),
        'probabilities': {CLASS_NAMES[i]: float(probs[i]) for i in range(4)},
    }


def run_masking_test(model, device, temperature, samples, confidence_threshold=0.4,
                     output_dir=None, use_histeq=True):
    """
    Run the brain masking test on a set of samples.

    Args:
        model: PyTorch model
        device: torch device
        temperature: Temperature scaling factor
        samples: List of (image_path, true_class) tuples
        confidence_threshold: Max acceptable confidence on masked images
        output_dir: Directory to save visualization (optional)
        use_histeq: Whether to apply histogram equalization

    Returns:
        Dictionary with test results
    """
    results = {
        'passed': 0,
        'failed': 0,
        'total': len(samples),
        'failures': [],
        'all_results': [],
        'confidence_threshold': confidence_threshold,
    }

    print(f"\nRunning Brain Masking Test")
    print(f"Confidence threshold: {confidence_threshold:.0%}")
    print(f"Samples: {len(samples)}")
    print("-" * 70)

    for i, (img_path, true_class) in enumerate(samples):
        # Load image
        img = np.array(Image.open(img_path).convert('L'))
        img_resized = cv2.resize(img, (224, 224))

        # Create brain mask
        mask = create_brain_mask(img_resized, method='morphological')

        # Mask out brain region
        masked_img = mask_brain_region(img_resized, mask)

        # Get predictions for both original and masked
        orig_tensor = preprocess_image(img_resized, use_histeq=use_histeq)
        masked_tensor = preprocess_image(masked_img, use_histeq=use_histeq)

        orig_result = classify(model, orig_tensor, temperature, device)
        masked_result = classify(model, masked_tensor, temperature, device)

        # Check if test passes (confidence should drop below threshold)
        masked_conf = masked_result['confidence']
        test_passed = masked_conf < confidence_threshold

        # Calculate confidence drop
        conf_drop = orig_result['confidence'] - masked_conf

        sample_result = {
            'image': img_path.name,
            'true_class': true_class,
            'original_pred': orig_result['prediction'],
            'original_conf': orig_result['confidence'],
            'masked_pred': masked_result['prediction'],
            'masked_conf': masked_conf,
            'confidence_drop': conf_drop,
            'passed': test_passed,
        }
        results['all_results'].append(sample_result)

        if test_passed:
            results['passed'] += 1
            status = "✓ PASS"
        else:
            results['failed'] += 1
            results['failures'].append(sample_result)
            status = "✗ FAIL"

        print(f"[{i+1:2d}/{len(samples)}] {img_path.name[:25]:<25} "
              f"Orig: {orig_result['confidence']:.1%} → Masked: {masked_conf:.1%} "
              f"(drop: {conf_drop:+.1%}) {status}")

    # Summary
    print("\n" + "=" * 70)
    print("TEST SUMMARY")
    print("=" * 70)
    print(f"  Total samples: {results['total']}")
    print(f"  Passed: {results['passed']} ({results['passed']/results['total']:.1%})")
    print(f"  Failed: {results['failed']} ({results['failed']/results['total']:.1%})")

    if results['failures']:
        print(f"\n  FAILURES (confidence remained >= {confidence_threshold:.0%}):")
        for f in results['failures']:
            print(f"    - {f['image']}: masked confidence = {f['masked_conf']:.1%}")

    return results


def create_visualization(samples, model, device, temperature, output_path, use_histeq=True):
    """Create visualization showing original vs masked images."""
    n_samples = min(10, len(samples))

    fig, axes = plt.subplots(n_samples, 4, figsize=(16, 4 * n_samples))

    for i, (img_path, true_class) in enumerate(samples[:n_samples]):
        # Load and process
        img = np.array(Image.open(img_path).convert('L'))
        img_resized = cv2.resize(img, (224, 224))
        mask = create_brain_mask(img_resized, method='morphological')
        masked_img = mask_brain_region(img_resized, mask)

        # Get predictions
        orig_tensor = preprocess_image(img_resized, use_histeq=use_histeq)
        masked_tensor = preprocess_image(masked_img, use_histeq=use_histeq)
        orig_result = classify(model, orig_tensor, temperature, device)
        masked_result = classify(model, masked_tensor, temperature, device)

        # Plot
        ax_row = axes[i] if n_samples > 1 else axes

        # Original image
        ax_row[0].imshow(img_resized, cmap='gray')
        ax_row[0].set_title(f'Original\n{true_class}', fontsize=10)
        ax_row[0].axis('off')

        # Brain mask
        ax_row[1].imshow(mask, cmap='gray')
        ax_row[1].set_title('Brain Mask', fontsize=10)
        ax_row[1].axis('off')

        # Masked image (brain removed)
        ax_row[2].imshow(masked_img, cmap='gray')
        ax_row[2].set_title('Brain Removed\n(Background Only)', fontsize=10)
        ax_row[2].axis('off')

        # Confidence comparison
        classes = CLASS_NAMES
        orig_probs = [orig_result['probabilities'][c] for c in classes]
        masked_probs = [masked_result['probabilities'][c] for c in classes]

        x = np.arange(len(classes))
        width = 0.35

        ax_row[3].bar(x - width/2, orig_probs, width, label='Original', color='steelblue')
        ax_row[3].bar(x + width/2, masked_probs, width, label='Masked', color='coral')
        ax_row[3].axhline(y=0.4, color='red', linestyle='--', alpha=0.7, label='Threshold')
        ax_row[3].set_xticks(x)
        ax_row[3].set_xticklabels([c[:4] for c in classes], fontsize=8)
        ax_row[3].set_ylim(0, 1)
        ax_row[3].set_ylabel('Probability', fontsize=9)
        ax_row[3].legend(fontsize=8)

        status = "PASS" if masked_result['confidence'] < 0.4 else "FAIL"
        ax_row[3].set_title(f"Orig: {orig_result['confidence']:.0%} → Masked: {masked_result['confidence']:.0%}\n{status}",
                           fontsize=10)

    plt.suptitle('Brain Masking Test: Model should become uncertain when brain is removed',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"\nVisualization saved: {output_path}")


def main():
    import argparse

    parser = argparse.ArgumentParser(description='Brain Region Masking Test')
    parser.add_argument('--model', type=str,
                        default='models/autoscanai_resnet18_finetuned.pth',
                        help='Model checkpoint')
    parser.add_argument('--data-dir', type=str, default='data/Testing',
                        help='Directory with test images')
    parser.add_argument('--output-dir', type=str,
                        default='docs/dicom_pipeline/masking_test',
                        help='Output directory')
    parser.add_argument('--num-samples', type=int, default=20,
                        help='Number of samples to test')
    parser.add_argument('--threshold', type=float, default=0.4,
                        help='Confidence threshold')
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    print("=" * 70)
    print("BRAIN REGION MASKING TEST")
    print("=" * 70)
    print("\nThis test validates the model focuses on brain structures,")
    print("not background artifacts. When the brain is masked out,")
    print(f"model confidence should drop below {args.threshold:.0%}.")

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

    # Collect test samples
    data_dir = ROOT / args.data_dir
    samples = []

    for cls in CLASS_NAMES:
        cls_dir = data_dir / cls
        if cls_dir.exists():
            images = list(cls_dir.glob('*.jpg'))[:5]  # 5 per class
            for img_path in images:
                samples.append((img_path, cls))

    samples = samples[:args.num_samples]
    print(f"Collected {len(samples)} test samples")

    # Run test
    results = run_masking_test(
        model, device, temperature, samples,
        confidence_threshold=args.threshold,
        output_dir=output_dir,
        use_histeq=True
    )

    # Create visualization
    viz_path = output_dir / 'brain_masking_visualization.png'
    create_visualization(samples[:10], model, device, temperature, viz_path, use_histeq=True)

    # Save detailed results
    results_path = output_dir / 'masking_test_results.txt'
    with open(results_path, 'w') as f:
        f.write("BRAIN REGION MASKING TEST RESULTS\n")
        f.write("=" * 60 + "\n")
        f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Model: {args.model}\n")
        f.write(f"Confidence threshold: {args.threshold}\n")
        f.write(f"Total samples: {results['total']}\n")
        f.write(f"Passed: {results['passed']} ({results['passed']/results['total']:.1%})\n")
        f.write(f"Failed: {results['failed']} ({results['failed']/results['total']:.1%})\n")
        f.write("\n" + "-" * 60 + "\n")
        f.write("DETAILED RESULTS:\n")
        f.write("-" * 60 + "\n")

        for r in results['all_results']:
            status = "PASS" if r['passed'] else "FAIL"
            f.write(f"\n{r['image']}:\n")
            f.write(f"  True class: {r['true_class']}\n")
            f.write(f"  Original: {r['original_pred']} ({r['original_conf']:.1%})\n")
            f.write(f"  Masked: {r['masked_pred']} ({r['masked_conf']:.1%})\n")
            f.write(f"  Confidence drop: {r['confidence_drop']:+.1%}\n")
            f.write(f"  Status: {status}\n")

        if results['failures']:
            f.write("\n" + "=" * 60 + "\n")
            f.write("FAILURES:\n")
            for fail in results['failures']:
                f.write(f"  - {fail['image']}: masked conf = {fail['masked_conf']:.1%}\n")

    print(f"\nResults saved: {results_path}")

    # Final assertion
    pass_rate = results['passed'] / results['total']
    print(f"\n{'=' * 70}")
    if pass_rate >= 0.8:
        print(f"✓ TEST PASSED: {pass_rate:.0%} of samples show appropriate uncertainty")
        print("  Model correctly focuses on brain structures.")
        return 0
    else:
        print(f"✗ TEST FAILED: Only {pass_rate:.0%} of samples show appropriate uncertainty")
        print("  Model may be relying on background artifacts.")
        return 1


if __name__ == '__main__':
    sys.exit(main())
