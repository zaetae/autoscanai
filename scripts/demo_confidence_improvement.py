#!/usr/bin/env python3
"""
Demo: Confidence Improvement Techniques
=======================================

Demonstrates how TTA, MC Dropout, and Ensemble methods
can improve prediction confidence and reliability.

Usage:
    python scripts/demo_confidence_improvement.py --case Te-no_0010
    python scripts/demo_confidence_improvement.py --case Te-gl_0001 --methods tta mc_dropout ensemble
"""

import sys
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

import torch
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
from datetime import datetime
import json

from model_factory import get_model, get_checkpoint_path
from confidence_improvement import (
    EnhancedPredictor,
    TestTimeAugmentation,
    MonteCarloDropout,
    EnsembleConsensus,
    CLASS_NAMES,
)


def find_case_image(case_id: str) -> Path:
    """Find image file for a case ID."""
    test_dir = ROOT / "data" / "Testing"

    # Determine category from case_id
    if case_id.startswith('Te-gl') or case_id.startswith('Tr-gl'):
        category = 'glioma'
    elif case_id.startswith('Te-me') or case_id.startswith('Tr-me'):
        category = 'meningioma'
    elif case_id.startswith('Te-no') or case_id.startswith('Tr-no'):
        category = 'notumor'
    elif case_id.startswith('Te-pi') or case_id.startswith('Tr-pi'):
        category = 'pituitary'
    else:
        category = None

    # Search in category folder
    if category:
        cat_dir = test_dir / category
        if cat_dir.exists():
            for ext in ['*.jpg', '*.png', '*.jpeg']:
                for f in cat_dir.glob(ext):
                    if case_id in f.name:
                        return f

    # Search all categories
    for cat_dir in test_dir.iterdir():
        if cat_dir.is_dir():
            for ext in ['*.jpg', '*.png', '*.jpeg']:
                for f in cat_dir.glob(ext):
                    if case_id in f.name:
                        return f

    return None


def load_image(image_path: Path, size: int = 224) -> torch.Tensor:
    """Load and preprocess image."""
    transform = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
    ])

    img = Image.open(image_path)
    tensor = transform(img)
    return tensor


def load_models(device: str = 'cpu'):
    """Load both ResNet models."""
    models = {}
    temperatures = {}

    for backbone in ['resnet18', 'resnet50']:
        try:
            ckpt_path = get_checkpoint_path(purpose='tumor_4class', backbone=backbone)
            if not ckpt_path.exists():
                print(f"  Checkpoint not found for {backbone}, skipping")
                continue

            model = get_model(
                num_classes=4,
                backbone=backbone,
                in_channels=1,
                dropout=0.3,
            )

            # Load weights
            checkpoint = torch.load(ckpt_path, map_location=device)
            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
                T = checkpoint.get('temperature', 1.0)
            elif 'state_dict' in checkpoint:
                model.load_state_dict(checkpoint['state_dict'])
                T = checkpoint.get('temperature', 1.0)
            else:
                model.load_state_dict(checkpoint)
                T = 1.0

            model.to(device)
            model.eval()
            models[backbone] = model
            temperatures[backbone] = T
            print(f"  Loaded {backbone} (T={T:.4f})")

        except Exception as e:
            print(f"  Failed to load {backbone}: {e}")

    return models, temperatures


def print_comparison(baseline_result, enhanced_result, methods_used):
    """Print comparison between baseline and enhanced results."""
    print("\n" + "=" * 70)
    print("COMPARISON: Baseline vs Enhanced")
    print("=" * 70)

    # Baseline
    print("\n[BASELINE - Single Forward Pass]")
    print(f"  Prediction:  {baseline_result['prediction']}")
    print(f"  Confidence:  {baseline_result['confidence']*100:.1f}%")
    print(f"  Entropy:     {baseline_result['entropy']:.4f}")

    # Enhanced
    print(f"\n[ENHANCED - {', '.join(methods_used)}]")
    print(f"  Prediction:  {enhanced_result.prediction}")
    print(f"  Confidence:  {enhanced_result.confidence*100:.1f}%")
    print(f"  Entropy:     {enhanced_result.entropy:.4f}")
    print(f"  Reliability: {enhanced_result.reliability_label.upper()} ({enhanced_result.reliability_score:.2f})")

    # Improvement
    improvement = enhanced_result.improvement_over_baseline
    if improvement is not None:
        direction = "+" if improvement > 0 else ""
        print(f"\n  Confidence Change: {direction}{improvement*100:.1f}%")

    # Method details
    if enhanced_result.tta_variance is not None:
        print(f"\n  TTA Variance: {enhanced_result.tta_variance:.4f}")
    if enhanced_result.mc_dropout_variance is not None:
        print(f"  MC Dropout Variance: {enhanced_result.mc_dropout_variance:.4f}")
    if enhanced_result.ensemble_agreement is not None:
        print(f"  Ensemble Agreement: {enhanced_result.ensemble_agreement*100:.0f}%")


def print_detailed_analysis(result, method_details):
    """Print detailed method-by-method analysis."""
    print("\n" + "=" * 70)
    print("DETAILED ANALYSIS")
    print("=" * 70)

    if 'tta' in method_details:
        tta = method_details['tta']
        print("\n[Test-Time Augmentation]")
        print(f"  Augmentations: {tta['n_augmentations']}")
        print(f"  Agreement: {tta['prediction_agreement']*100:.0f}%")
        print(f"  Predictions: {', '.join(tta['all_predictions'])}")
        print(f"  Variance: {tta['variance']:.4f}")

    if 'mc_dropout' in method_details:
        mc = method_details['mc_dropout']
        print("\n[Monte Carlo Dropout]")
        print(f"  Samples: {mc['n_samples']}")
        print(f"  Predictive Entropy: {mc['predictive_entropy']:.4f}")
        print(f"  Epistemic Uncertainty: {mc['epistemic_uncertainty']:.4f}")
        print(f"  Aleatoric Uncertainty: {mc['aleatoric_uncertainty']:.4f}")
        print(f"  Std per class:")
        for cls, std in mc['std_per_class'].items():
            print(f"    {cls}: {std:.4f}")

    if 'ensemble' in method_details:
        ens = method_details['ensemble']
        print("\n[Ensemble Consensus]")
        print(f"  Models: {', '.join(ens['model_names'])}")
        print(f"  Agreement: {'Unanimous' if ens['unanimous'] else f'{ens[\"agreement\"]*100:.0f}%'}")
        print(f"  Individual predictions:")
        for model, pred in ens['individual_predictions'].items():
            conf = ens['individual_confidences'][model]
            print(f"    {model}: {pred} ({conf*100:.1f}%)")


def main():
    parser = argparse.ArgumentParser(
        description='Demo confidence improvement techniques'
    )
    parser.add_argument(
        '--case', '-c',
        type=str,
        default='Te-no_0010',
        help='Case ID to analyze'
    )
    parser.add_argument(
        '--image',
        type=Path,
        default=None,
        help='Direct path to image (overrides --case)'
    )
    parser.add_argument(
        '--methods', '-m',
        nargs='+',
        default=['tta', 'mc_dropout', 'ensemble'],
        choices=['tta', 'mc_dropout', 'ensemble', 'all'],
        help='Enhancement methods to use'
    )
    parser.add_argument(
        '--device',
        type=str,
        default='cpu',
        choices=['cpu', 'cuda'],
        help='Device to use'
    )
    parser.add_argument(
        '--n-tta',
        type=int,
        default=8,
        help='Number of TTA augmentations'
    )
    parser.add_argument(
        '--n-mc',
        type=int,
        default=30,
        help='Number of MC dropout samples'
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=None,
        help='Save results to JSON file'
    )

    args = parser.parse_args()

    print("=" * 70)
    print("Confidence Improvement Demo")
    print("=" * 70)
    print(f"\nCase: {args.case}")
    print(f"Methods: {args.methods}")
    print(f"Device: {args.device}")

    # Find image
    if args.image:
        image_path = args.image
    else:
        image_path = find_case_image(args.case)

    if image_path is None or not image_path.exists():
        print(f"\nError: Could not find image for case '{args.case}'")
        return 1

    print(f"Image: {image_path}")

    # Load image
    print("\nLoading image...")
    image = load_image(image_path)
    print(f"  Shape: {image.shape}")

    # Load models
    print("\nLoading models...")
    models, temperatures = load_models(args.device)

    if len(models) == 0:
        print("Error: No models loaded")
        return 1

    # Create enhanced predictor
    print("\nInitializing enhanced predictor...")
    predictor = EnhancedPredictor(
        models=models,
        device=args.device,
        temperatures=temperatures,
        tta_config={'n_augmentations': args.n_tta},
        mc_dropout_config={'n_samples': args.n_mc},
        ensemble_config={'consensus_mode': 'average'},
    )

    # Get baseline prediction
    print("\nRunning baseline prediction...")
    baseline_probs, baseline_details = predictor.predict_baseline(image)
    baseline_result = {
        'prediction': CLASS_NAMES[baseline_probs.argmax().item()],
        'confidence': baseline_probs.max().item(),
        'entropy': -torch.sum(baseline_probs * torch.log(baseline_probs + 1e-10)).item(),
        'probabilities': {
            CLASS_NAMES[i]: baseline_probs[0, i].item()
            for i in range(len(CLASS_NAMES))
        },
    }

    # Get enhanced prediction
    print(f"\nRunning enhanced prediction ({', '.join(args.methods)})...")
    enhanced_result = predictor.predict_enhanced(
        image,
        methods=args.methods,
        return_all_details=True,
    )

    # Print comparison
    print_comparison(baseline_result, enhanced_result, args.methods)

    # Print detailed analysis
    if enhanced_result.details:
        print_detailed_analysis(enhanced_result, enhanced_result.details)

    # Recommendations
    print("\n" + "=" * 70)
    print("RECOMMENDATIONS")
    print("=" * 70)

    if enhanced_result.reliability_score < 0.5:
        print("\n  !! LOW RELIABILITY - Recommend manual review")
        print("     - Consider additional slices if available")
        print("     - Check image quality")
        print("     - Compare with prior scans")
    elif enhanced_result.reliability_score < 0.7:
        print("\n  ! MODERATE RELIABILITY - Use with caution")
        print("     - Enhanced methods improved confidence")
        print("     - Consider specialist verification")
    else:
        print("\n  OK HIGH RELIABILITY")
        print("     - Prediction is robust across methods")
        print("     - Multiple validation approaches agree")

    # Save results
    if args.output:
        output_data = {
            'case_id': args.case,
            'image_path': str(image_path),
            'timestamp': datetime.now().isoformat(),
            'methods_used': args.methods,
            'baseline': baseline_result,
            'enhanced': {
                'prediction': enhanced_result.prediction,
                'confidence': enhanced_result.confidence,
                'entropy': enhanced_result.entropy,
                'probabilities': enhanced_result.probabilities,
                'reliability_score': enhanced_result.reliability_score,
                'reliability_label': enhanced_result.reliability_label,
                'improvement_over_baseline': enhanced_result.improvement_over_baseline,
                'tta_variance': enhanced_result.tta_variance,
                'mc_dropout_variance': enhanced_result.mc_dropout_variance,
                'ensemble_agreement': enhanced_result.ensemble_agreement,
            },
        }

        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, 'w') as f:
            json.dump(output_data, f, indent=2)
        print(f"\nResults saved: {args.output}")

    print("\n" + "=" * 70)
    print("Done!")
    print("=" * 70)

    return 0


if __name__ == '__main__':
    sys.exit(main())
