#!/usr/bin/env python3
"""
Test Brain Tumor Classification with DICOM Samples

Runs brain MRI DICOM samples through the tumor classification models.
"""

import sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

DICOM_DIR = Path(__file__).parent / 'sample_data' / 'dicom_samples'
OUTPUT_DIR = Path(__file__).parent / 'sample_data' / 'pipeline_output'
MODEL_DIR = Path(__file__).parent / 'models'

CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]


def test_classification(num_samples=10):
    """Test classification on DICOM samples."""
    print("\n" + "#"*60)
    print("# Brain Tumor Classification Test")
    print("#"*60)

    # Import modules
    try:
        import pydicom
        import cv2
        from torchvision import transforms
        from dicom_loader import DICOMLoader
        from model_factory import get_model, load_model
        print("\n✓ All imports successful")
    except ImportError as e:
        print(f"✗ Import error: {e}")
        return 1

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"  Device: {device}")

    # Load models - use same paths as app_flask.py
    models = {}
    model_paths = {
        'mri': MODEL_DIR / 'autoscanai_resnet18_best.pth',
        'mixed': MODEL_DIR / 'autoscanai_mixed_resnet18_best.pth',
        'maxwell': MODEL_DIR / 'autoscanai_resnet18_maxwell_aug_ft_calibrated.pth',
    }

    print("\nLoading models...")
    for name, path in model_paths.items():
        if path.exists():
            try:
                model, T_cal, backbone = load_model(str(path), num_classes=4, device=str(device))
                model.eval()
                models[name] = (model, T_cal)
                print(f"  ✓ {name}: {path.name} (T={T_cal:.3f})")
            except Exception as e:
                print(f"  ✗ {name}: {e}")
        else:
            print(f"  ✗ {name}: not found at {path}")

    if not models:
        print("\n✗ No models loaded!")
        return 1

    # Setup preprocessing - model expects grayscale (1 channel) input
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    # Get DICOM samples
    loader = DICOMLoader(verbose=False)

    def is_dicom_file(filepath):
        try:
            with open(filepath, 'rb') as f:
                f.seek(128)
                return f.read(4) == b'DICM'
        except:
            return False

    # Find MR files
    mr_files = []
    for f in DICOM_DIR.rglob('*'):
        if f.is_file() and is_dicom_file(f):
            try:
                ds = pydicom.dcmread(str(f), stop_before_pixels=True)
                if getattr(ds, 'Modality', '') == 'MR':
                    mr_files.append(f)
            except:
                pass

    print(f"\nFound {len(mr_files)} MR DICOM files")

    # Select samples - prioritize diverse sources
    samples = []
    seen_dirs = set()

    # Priority files
    priority = ['MRBRAIN.DCM', 'MR000000.dcm', 'MR_SIEMENS_WithOverlays.dcm']
    for name in priority:
        for f in mr_files:
            if f.name == name:
                samples.append(f)
                seen_dirs.add(f.parent)
                break

    # Add from different directories
    for f in mr_files:
        if len(samples) >= num_samples:
            break
        if f.parent not in seen_dirs and f not in samples:
            samples.append(f)
            seen_dirs.add(f.parent)

    print(f"Testing {len(samples)} diverse samples\n")

    # Process samples
    results = []
    for i, dcm_path in enumerate(samples, 1):
        print(f"{'='*60}")
        print(f"[{i}/{len(samples)}] {dcm_path.name}")
        print(f"    Path: {dcm_path.relative_to(DICOM_DIR)}")

        try:
            # Load DICOM
            image, metadata = loader.load_file(dcm_path)
            print(f"    Shape: {image.shape}, Spacing: {metadata.pixel_spacing}")

            # Convert to RGB PIL Image for transforms
            img_uint8 = (image * 255).astype(np.uint8)
            if img_uint8.ndim == 2:
                img_rgb = np.stack([img_uint8] * 3, axis=-1)
            else:
                img_rgb = img_uint8
            pil_img = Image.fromarray(img_rgb)

            # Transform
            img_tensor = transform(pil_img).unsqueeze(0).to(device)

            # Run ensemble prediction
            all_probs = []
            model_preds = {}

            with torch.no_grad():
                for name, (model, T_cal) in models.items():
                    logits = model(img_tensor)
                    # Handle None temperature (use 1.0 as default)
                    T = T_cal if T_cal is not None else 1.0
                    probs = torch.softmax(logits / T, dim=1)
                    all_probs.append(probs)

                    pred_idx = probs.argmax(dim=1).item()
                    conf = probs[0, pred_idx].item()
                    model_preds[name] = (CLASS_NAMES[pred_idx], conf)

            # Ensemble average
            ensemble_probs = torch.stack(all_probs).mean(dim=0)
            pred_idx = ensemble_probs.argmax(dim=1).item()
            pred_class = CLASS_NAMES[pred_idx]
            confidence = ensemble_probs[0, pred_idx].item()

            print(f"\n    ENSEMBLE: {pred_class.upper()} ({confidence:.1%})")
            for name, (cls, conf) in model_preds.items():
                print(f"      {name}: {cls} ({conf:.1%})")

            results.append({
                'file': dcm_path.name,
                'path': str(dcm_path.relative_to(DICOM_DIR)),
                'prediction': pred_class,
                'confidence': confidence,
                'model_predictions': model_preds,
                'status': 'success'
            })

        except Exception as e:
            print(f"    ✗ Error: {e}")
            results.append({
                'file': dcm_path.name,
                'status': 'error',
                'error': str(e)
            })

    # Summary
    print("\n" + "#"*60)
    print("# CLASSIFICATION SUMMARY")
    print("#"*60)

    success = [r for r in results if r['status'] == 'success']
    print(f"\nProcessed: {len(success)}/{len(results)} samples\n")

    # Group by prediction
    by_class = {}
    for r in success:
        cls = r['prediction']
        by_class.setdefault(cls, []).append(r)

    print("Results by class:")
    for cls in CLASS_NAMES:
        count = len(by_class.get(cls, []))
        if count > 0:
            files = [r['file'] for r in by_class[cls]]
            avg_conf = np.mean([r['confidence'] for r in by_class[cls]])
            print(f"  {cls}: {count} samples (avg conf: {avg_conf:.1%})")
            for f in files[:3]:  # Show first 3
                print(f"    - {f}")
            if len(files) > 3:
                print(f"    ... and {len(files)-3} more")

    print("\nNote: These are NORMAL brain MRIs (not tumor datasets)")
    print("Expected: 'notumor' classification for most samples")

    return 0


if __name__ == '__main__':
    sys.exit(test_classification(num_samples=10))
