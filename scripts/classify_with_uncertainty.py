#!/usr/bin/env python3
"""
Classify Brain MRI with Uncertainty Estimation

Features:
1. Histogram equalization preprocessing
2. MC Dropout for uncertainty estimation
3. Uncertainty threshold to flag unreliable predictions
4. Calibrated confidence scores

Usage:
    python scripts/classify_with_uncertainty.py path/to/image.png
    python scripts/classify_with_uncertainty.py path/to/image.png --mc-samples 20
    python scripts/classify_with_uncertainty.py path/to/image.png --threshold 0.1

Author: AutoScanAI Team
"""

import sys
from pathlib import Path
import argparse
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / 'src'))

CLASS_NAMES = ['glioma', 'meningioma', 'notumor', 'pituitary']


class MCDropout(nn.Module):
    """Monte Carlo Dropout - keeps dropout active during inference."""
    def __init__(self, p=0.3):
        super().__init__()
        self.p = p

    def forward(self, x):
        return F.dropout(x, p=self.p, training=True)


class RobustResNet(nn.Module):
    """ResNet with MC Dropout for uncertainty estimation."""

    def __init__(self, num_classes=4, backbone='resnet18', dropout_p=0.3):
        super().__init__()

        if backbone == 'resnet18':
            self.backbone = models.resnet18(weights=None)
        else:
            self.backbone = models.resnet18(weights=None)

        self.backbone.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)

        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()

        self.mc_dropout = MCDropout(p=dropout_p)
        self.classifier = nn.Linear(num_features, num_classes)
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, x, mc_samples=1):
        features = self.backbone(x)

        if mc_samples == 1:
            features = self.mc_dropout(features)
            logits = self.classifier(features)
            return logits / self.temperature

        all_probs = []
        for _ in range(mc_samples):
            dropped = self.mc_dropout(features)
            logits = self.classifier(dropped)
            probs = F.softmax(logits / self.temperature, dim=1)
            all_probs.append(probs)

        all_probs = torch.stack(all_probs, dim=0)
        mean_probs = all_probs.mean(dim=0)
        uncertainty = all_probs.std(dim=0).mean(dim=1)

        return mean_probs, uncertainty, all_probs


def preprocess_image(image_path, use_histeq=True):
    """Load and preprocess image with optional histogram equalization."""
    img = np.array(Image.open(image_path).convert('L'))

    if use_histeq:
        img = cv2.equalizeHist(img)

    img_rgb = np.stack([img] * 3, axis=-1)
    pil_img = Image.fromarray(img_rgb)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    return transform(pil_img).unsqueeze(0)


def load_robust_model(checkpoint_path, device):
    """Load the robust model with MC Dropout."""
    checkpoint = torch.load(checkpoint_path, map_location=device)

    dropout_p = checkpoint.get('dropout_p', 0.3)
    model = RobustResNet(num_classes=4, backbone='resnet18', dropout_p=dropout_p)

    # Handle state dict format
    state_dict = checkpoint['model_state_dict']
    model.load_state_dict(state_dict)

    model = model.to(device)
    model.train()  # Keep dropout active

    return model, checkpoint


def load_standard_model(checkpoint_path, device):
    """Load a standard model (fallback)."""
    from model_factory import load_model
    model, temp, _ = load_model(checkpoint_path, num_classes=4, device=str(device))
    return model, temp


def classify_with_uncertainty(image_path, model, device, mc_samples=20, use_histeq=True):
    """
    Classify image with uncertainty estimation.

    Returns:
        dict with prediction, confidence, uncertainty, and detailed probabilities
    """
    img_tensor = preprocess_image(image_path, use_histeq=use_histeq).to(device)

    with torch.no_grad():
        mean_probs, uncertainty, all_probs = model(img_tensor, mc_samples=mc_samples)

    mean_probs = mean_probs[0].cpu().numpy()
    uncertainty = uncertainty[0].item()

    pred_idx = mean_probs.argmax()
    confidence = mean_probs[pred_idx]

    # Per-class statistics
    all_probs_np = all_probs[:, 0, :].cpu().numpy()
    class_stats = {}
    for i, cls in enumerate(CLASS_NAMES):
        class_stats[cls] = {
            'mean': mean_probs[i],
            'std': all_probs_np[:, i].std(),
            'min': all_probs_np[:, i].min(),
            'max': all_probs_np[:, i].max(),
        }

    return {
        'prediction': CLASS_NAMES[pred_idx],
        'confidence': confidence,
        'uncertainty': uncertainty,
        'probabilities': {CLASS_NAMES[i]: mean_probs[i] for i in range(4)},
        'class_stats': class_stats,
        'mc_samples': mc_samples,
    }


def main():
    parser = argparse.ArgumentParser(description='Classify brain MRI with uncertainty estimation')
    parser.add_argument('image', type=str, help='Path to image file')
    parser.add_argument('--model', type=str, default='models/autoscanai_robust.pth',
                        help='Path to model checkpoint')
    parser.add_argument('--fallback-model', type=str,
                        default='models/autoscanai_resnet18_finetuned.pth',
                        help='Fallback model if robust model not found')
    parser.add_argument('--mc-samples', type=int, default=20,
                        help='Number of MC dropout samples')
    parser.add_argument('--threshold', type=float, default=0.15,
                        help='Uncertainty threshold for flagging predictions')
    parser.add_argument('--no-histeq', action='store_true',
                        help='Disable histogram equalization')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device (cuda/cpu)')
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    # Load model
    model_path = ROOT / args.model
    fallback_path = ROOT / args.fallback_model

    use_robust = False

    if model_path.exists():
        try:
            model, checkpoint = load_robust_model(str(model_path), device)
            use_robust = True
            print(f"Loaded robust model: {model_path.name}")
        except Exception as e:
            print(f"Failed to load robust model: {e}")

    if not use_robust and fallback_path.exists():
        print(f"Using fallback model: {fallback_path.name}")
        # For fallback, we'll simulate uncertainty with multiple passes
        model, temp = load_standard_model(str(fallback_path), device)
        # Can't do proper MC dropout with standard model
        args.mc_samples = 1

    elif not use_robust:
        print("Error: No model found!")
        return 1

    # Classify
    if use_robust:
        result = classify_with_uncertainty(
            args.image,
            model,
            device,
            mc_samples=args.mc_samples,
            use_histeq=not args.no_histeq
        )
    else:
        # Simple classification for fallback
        img_tensor = preprocess_image(args.image, use_histeq=not args.no_histeq).to(device)
        model.eval()
        with torch.no_grad():
            logits = model(img_tensor)
            probs = F.softmax(logits / (temp if temp else 1.0), dim=1)[0].cpu().numpy()

        pred_idx = probs.argmax()
        result = {
            'prediction': CLASS_NAMES[pred_idx],
            'confidence': probs[pred_idx],
            'uncertainty': 0.0,  # Unknown for non-MC model
            'probabilities': {CLASS_NAMES[i]: probs[i] for i in range(4)},
            'mc_samples': 1,
        }

    # Print results
    print("\n" + "=" * 60)
    print("CLASSIFICATION RESULT")
    print("=" * 60)

    pred = result['prediction']
    conf = result['confidence']
    unc = result['uncertainty']

    # Determine if prediction is reliable
    is_uncertain = unc > args.threshold
    is_low_confidence = conf < 0.5

    if is_uncertain or is_low_confidence:
        status = "UNCERTAIN"
        status_color = "\033[93m"  # Yellow
    else:
        status = "CONFIDENT"
        status_color = "\033[92m"  # Green

    print(f"\n  Prediction: {pred.upper()}")
    print(f"  Confidence: {conf:.1%}")
    print(f"  Uncertainty: {unc:.1%} (threshold: {args.threshold:.1%})")
    print(f"\n  Status: {status_color}{status}\033[0m")

    if is_uncertain:
        print(f"\n  ⚠ HIGH UNCERTAINTY: Model is not confident in this prediction.")
        print(f"    Consider manual review or additional imaging.")

    print("\n  All probabilities:")
    for cls, prob in sorted(result['probabilities'].items(), key=lambda x: -x[1]):
        bar = "█" * int(prob * 20)
        print(f"    {cls:12}: {prob:5.1%} {bar}")

    if 'class_stats' in result:
        print("\n  Uncertainty per class (MC Dropout):")
        for cls, stats in result['class_stats'].items():
            print(f"    {cls:12}: {stats['mean']:.1%} ± {stats['std']:.1%} "
                  f"[{stats['min']:.1%} - {stats['max']:.1%}]")

    print(f"\n  [MC samples: {result['mc_samples']}, "
          f"Histogram eq: {'ON' if not args.no_histeq else 'OFF'}]")

    return 0


if __name__ == '__main__':
    sys.exit(main())
