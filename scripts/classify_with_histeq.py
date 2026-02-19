#!/usr/bin/env python3
"""
Classify DICOM/images with histogram equalization preprocessing.

This fixes the intensity bias issue by normalizing brightness before classification.
"""

import sys
from pathlib import Path
import numpy as np
import cv2
import torch
from PIL import Image
from torchvision import transforms

# Add src to path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / 'src'))

from model_factory import load_model

CLASS_NAMES = ['glioma', 'meningioma', 'notumor', 'pituitary']


def preprocess_with_histeq(image_array):
    """
    Preprocess image with histogram equalization.
    
    This normalizes the intensity distribution, removing brightness bias
    that can cause misclassification.
    """
    if image_array.ndim == 3:
        # Convert to grayscale if RGB
        image_array = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
    
    # Ensure uint8
    if image_array.dtype != np.uint8:
        image_array = (image_array * 255).astype(np.uint8)
    
    # Apply histogram equalization
    equalized = cv2.equalizeHist(image_array)
    
    return equalized


def classify_image(model, image_path, device, temperature=1.0, use_histeq=True):
    """
    Classify a single image.
    
    Args:
        model: Loaded PyTorch model
        image_path: Path to image file
        device: torch device
        temperature: Temperature for calibration
        use_histeq: Whether to apply histogram equalization
    
    Returns:
        dict with prediction, confidence, and probabilities
    """
    # Load image
    img = np.array(Image.open(image_path).convert('L'))
    
    # Apply histogram equalization if enabled
    if use_histeq:
        img = preprocess_with_histeq(img)
    
    # Convert to RGB for transforms
    img_rgb = np.stack([img] * 3, axis=-1)
    pil_img = Image.fromarray(img_rgb)
    
    # Transform
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])
    
    img_tensor = transform(pil_img).unsqueeze(0).to(device)
    
    # Predict
    with torch.no_grad():
        logits = model(img_tensor)
        probs = torch.softmax(logits / temperature, dim=1)
        pred_idx = probs.argmax(dim=1).item()
        confidence = probs[0, pred_idx].item()
    
    return {
        'prediction': CLASS_NAMES[pred_idx],
        'confidence': confidence,
        'probabilities': {CLASS_NAMES[i]: probs[0, i].item() for i in range(4)}
    }


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Classify brain MRI with histogram equalization')
    parser.add_argument('image', type=str, help='Path to image file')
    parser.add_argument('--model', type=str, 
                        default='models/autoscanai_resnet18_finetuned.pth',
                        help='Path to model checkpoint')
    parser.add_argument('--no-histeq', action='store_true',
                        help='Disable histogram equalization')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device (cuda/cpu)')
    args = parser.parse_args()
    
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    
    # Load model
    model_path = ROOT / args.model
    model, temperature, _ = load_model(str(model_path), num_classes=4, device=str(device))
    model.eval()
    temperature = temperature if temperature else 1.0
    
    # Classify
    result = classify_image(
        model, 
        args.image, 
        device, 
        temperature=temperature,
        use_histeq=not args.no_histeq
    )
    
    print(f"\nClassification Result:")
    print(f"  Prediction: {result['prediction'].upper()}")
    print(f"  Confidence: {result['confidence']:.1%}")
    print(f"\nAll probabilities:")
    for cls, prob in sorted(result['probabilities'].items(), key=lambda x: -x[1]):
        print(f"  {cls}: {prob:.1%}")
    
    if not args.no_histeq:
        print(f"\n[Using histogram equalization preprocessing]")


if __name__ == '__main__':
    main()
