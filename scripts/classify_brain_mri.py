#!/usr/bin/env python3
"""
AutoScanAI Brain MRI Classifier (Production-Ready)

Features:
1. Histogram equalization for domain robustness
2. Confidence-based uncertainty flagging
3. Support for DICOM and standard image formats
4. Detailed output with probabilities

Usage:
    # Basic usage
    python scripts/classify_brain_mri.py path/to/image.png

    # With DICOM file
    python scripts/classify_brain_mri.py path/to/scan.dcm

    # Adjust confidence threshold
    python scripts/classify_brain_mri.py image.png --threshold 0.7

    # Batch processing
    python scripts/classify_brain_mri.py --batch path/to/folder/

Author: AutoScanAI Team
"""

import sys
from pathlib import Path
import argparse
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / 'src'))

from model_factory import load_model

CLASS_NAMES = ['glioma', 'meningioma', 'notumor', 'pituitary']
CLASS_DESCRIPTIONS = {
    'glioma': 'Glioma - tumor arising from glial cells',
    'meningioma': 'Meningioma - tumor from meninges',
    'notumor': 'No tumor detected - normal brain',
    'pituitary': 'Pituitary tumor - tumor in pituitary gland',
}


def load_dicom_image(filepath):
    """Load DICOM image and convert to numpy array."""
    try:
        from dicom_loader import DICOMLoader
        loader = DICOMLoader(verbose=False)
        image, metadata = loader.load_file(filepath)
        img_uint8 = (image * 255).astype(np.uint8)
        if img_uint8.ndim == 3:
            img_uint8 = img_uint8[:, :, 0]
        return img_uint8, metadata
    except ImportError:
        import pydicom
        ds = pydicom.dcmread(str(filepath))
        pixel_array = ds.pixel_array.astype(np.float32)
        pixel_array = (pixel_array - pixel_array.min()) / (pixel_array.max() - pixel_array.min() + 1e-8)
        return (pixel_array * 255).astype(np.uint8), None


def load_image(filepath):
    """Load image from various formats."""
    filepath = Path(filepath)

    # Check if DICOM
    is_dicom = False
    try:
        with open(filepath, 'rb') as f:
            f.seek(128)
            if f.read(4) == b'DICM':
                is_dicom = True
    except:
        pass

    if is_dicom:
        img, metadata = load_dicom_image(filepath)
        return img, 'dicom', metadata
    else:
        img = np.array(Image.open(filepath).convert('L'))
        return img, 'standard', None


def preprocess_image(img_array, use_histeq=True):
    """Preprocess image with optional histogram equalization."""
    if use_histeq:
        img_array = cv2.equalizeHist(img_array)

    img_rgb = np.stack([img_array] * 3, axis=-1)
    pil_img = Image.fromarray(img_rgb)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    return transform(pil_img).unsqueeze(0)


def classify(model, img_tensor, temperature, device):
    """Run classification and return results."""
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


def print_result(result, threshold=0.6, verbose=True):
    """Print classification result."""
    pred = result['prediction']
    conf = result['confidence']
    is_uncertain = conf < threshold

    print("\n" + "=" * 60)
    print("CLASSIFICATION RESULT")
    print("=" * 60)

    if is_uncertain:
        status = "⚠ UNCERTAIN"
        status_msg = f"Confidence ({conf:.1%}) below threshold ({threshold:.1%})"
    else:
        status = "✓ CONFIDENT"
        status_msg = f"Confidence: {conf:.1%}"

    print(f"\n  Prediction: {pred.upper()}")
    print(f"  {CLASS_DESCRIPTIONS[pred]}")
    print(f"\n  Status: {status}")
    print(f"  {status_msg}")

    if verbose:
        print("\n  All probabilities:")
        for cls, prob in sorted(result['probabilities'].items(), key=lambda x: -x[1]):
            bar = "█" * int(prob * 30)
            marker = " ◄" if cls == pred else ""
            print(f"    {cls:12}: {prob:5.1%} {bar}{marker}")

    if is_uncertain:
        print("\n  ⚠ Recommendation: Manual review suggested due to low confidence")

    return not is_uncertain


def process_batch(folder, model, temperature, device, threshold=0.6):
    """Process all images in a folder."""
    folder = Path(folder)
    extensions = ['.png', '.jpg', '.jpeg', '.dcm', '.dicom']

    files = []
    for ext in extensions:
        files.extend(folder.glob(f'*{ext}'))
        files.extend(folder.glob(f'*{ext.upper()}'))

    # Also check for DICOM files without extension
    for f in folder.iterdir():
        if f.is_file() and f.suffix == '':
            try:
                with open(f, 'rb') as fp:
                    fp.seek(128)
                    if fp.read(4) == b'DICM':
                        files.append(f)
            except:
                pass

    if not files:
        print(f"No image files found in {folder}")
        return

    print(f"\nProcessing {len(files)} files from {folder}\n")
    print(f"{'File':<40} {'Prediction':<12} {'Confidence':<10} {'Status'}")
    print("-" * 75)

    results = {'correct': 0, 'uncertain': 0, 'total': 0}

    for filepath in sorted(files):
        try:
            img, img_type, _ = load_image(filepath)
            img_tensor = preprocess_image(img, use_histeq=True)
            result = classify(model, img_tensor, temperature, device)

            pred = result['prediction']
            conf = result['confidence']
            is_uncertain = conf < threshold

            status = "⚠ UNCERTAIN" if is_uncertain else "✓"

            print(f"{filepath.name:<40} {pred:<12} {conf:>8.1%}   {status}")

            results['total'] += 1
            if is_uncertain:
                results['uncertain'] += 1

        except Exception as e:
            print(f"{filepath.name:<40} ERROR: {str(e)[:30]}")

    print("\n" + "=" * 75)
    print(f"Total: {results['total']} | Uncertain: {results['uncertain']}")


def main():
    parser = argparse.ArgumentParser(
        description='AutoScanAI Brain MRI Classifier',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s scan.png                    # Classify a single image
  %(prog)s scan.dcm                    # Classify a DICOM file
  %(prog)s --batch folder/             # Batch process folder
  %(prog)s scan.png --threshold 0.7    # Custom confidence threshold
        """
    )
    parser.add_argument('image', type=str, nargs='?', help='Path to image file')
    parser.add_argument('--batch', type=str, help='Batch process folder')
    parser.add_argument('--model', type=str,
                        default='models/autoscanai_resnet18_finetuned.pth',
                        help='Path to model checkpoint')
    parser.add_argument('--threshold', type=float, default=0.6,
                        help='Confidence threshold (default: 0.6)')
    parser.add_argument('--no-histeq', action='store_true',
                        help='Disable histogram equalization')
    parser.add_argument('--quiet', action='store_true',
                        help='Minimal output')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device (cuda/cpu)')
    args = parser.parse_args()

    if not args.image and not args.batch:
        parser.print_help()
        return 1

    # Setup
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    # Load model
    model_path = ROOT / args.model
    if not model_path.exists():
        print(f"Error: Model not found at {model_path}")
        return 1

    model, temperature, _ = load_model(str(model_path), num_classes=4, device=str(device))
    model.eval()
    temperature = temperature if temperature else 1.0

    if not args.quiet:
        print(f"Model: {model_path.name}")
        print(f"Device: {device}")
        print(f"Histogram EQ: {'OFF' if args.no_histeq else 'ON'}")
        print(f"Confidence threshold: {args.threshold:.0%}")

    # Process
    if args.batch:
        process_batch(args.batch, model, temperature, device, args.threshold)
    else:
        img, img_type, metadata = load_image(args.image)

        if not args.quiet and img_type == 'dicom':
            print(f"Format: DICOM")
            if metadata:
                print(f"Modality: {getattr(metadata, 'modality', 'N/A')}")

        img_tensor = preprocess_image(img, use_histeq=not args.no_histeq)
        result = classify(model, img_tensor, temperature, device)
        print_result(result, args.threshold, verbose=not args.quiet)

    return 0


if __name__ == '__main__':
    sys.exit(main())
