#!/usr/bin/env python3
"""
Model Comparison Evaluation Script
==================================

Compares performance of:
1. ResNet18 baseline
2. ResNet50
3. ResNet18 distilled

Computes:
- Accuracy (overall and per-class)
- Macro-F1 score
- Confusion matrix
- Expected Calibration Error (ECE)
- Entropy distribution statistics

Saves results to reports/model_comparison.json

Usage:
    python eval_model_comparison.py
    python eval_model_comparison.py --test_dir data/Testing
    python eval_model_comparison.py --output reports/custom_comparison.json

Author: AutoScanAI Team
Date: January 2025
"""

import sys
import argparse
import json
import logging
from pathlib import Path
from datetime import datetime
from collections import defaultdict

import torch
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader
import torchvision.transforms as T
from torchvision.datasets import ImageFolder
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    classification_report,
)

# Add src to path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from model_factory import load_model, get_checkpoint_path, MODELS_DIR

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)

# Device setup
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else ("mps" if torch.backends.mps.is_available() else "cpu")
)

# Class names
CLASS_NAMES = ['glioma', 'meningioma', 'notumor', 'pituitary']


# ==================== Calibration Metrics ====================

def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> dict:
    """
    Compute Expected Calibration Error (ECE).

    ECE measures how well the predicted probabilities match actual accuracy.
    A perfectly calibrated model has ECE = 0.

    Args:
        probs: Predicted probabilities (N, C)
        labels: Ground truth labels (N,)
        n_bins: Number of bins for calibration

    Returns:
        dict with ECE, MCE (max calibration error), and bin statistics
    """
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(float)

    # Bin boundaries
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]

    ece = 0.0
    mce = 0.0
    bin_stats = []

    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        # Find samples in this bin
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = in_bin.mean()

        if prop_in_bin > 0:
            # Average accuracy and confidence in this bin
            avg_confidence = confidences[in_bin].mean()
            avg_accuracy = accuracies[in_bin].mean()

            # Calibration error for this bin
            bin_error = abs(avg_accuracy - avg_confidence)
            ece += prop_in_bin * bin_error
            mce = max(mce, bin_error)

            bin_stats.append({
                'bin_lower': float(bin_lower),
                'bin_upper': float(bin_upper),
                'count': int(in_bin.sum()),
                'proportion': float(prop_in_bin),
                'avg_confidence': float(avg_confidence),
                'avg_accuracy': float(avg_accuracy),
                'calibration_error': float(bin_error),
            })

    return {
        'ece': float(ece),
        'mce': float(mce),
        'n_bins': n_bins,
        'bin_stats': bin_stats,
    }


def compute_entropy_stats(probs: np.ndarray) -> dict:
    """
    Compute entropy distribution statistics.

    Entropy measures prediction uncertainty. Lower entropy = more confident.

    Args:
        probs: Predicted probabilities (N, C)

    Returns:
        dict with entropy statistics
    """
    # Compute entropy: -sum(p * log(p))
    eps = 1e-10
    entropy = -np.sum(probs * np.log(probs + eps), axis=1)

    # Max entropy for 4 classes = log(4) ≈ 1.386
    max_entropy = np.log(len(CLASS_NAMES))

    # Normalized entropy (0 = certain, 1 = uniform)
    normalized_entropy = entropy / max_entropy

    return {
        'mean': float(np.mean(entropy)),
        'std': float(np.std(entropy)),
        'min': float(np.min(entropy)),
        'max': float(np.max(entropy)),
        'median': float(np.median(entropy)),
        'normalized_mean': float(np.mean(normalized_entropy)),
        'normalized_std': float(np.std(normalized_entropy)),
        # Percentiles
        'p10': float(np.percentile(entropy, 10)),
        'p25': float(np.percentile(entropy, 25)),
        'p75': float(np.percentile(entropy, 75)),
        'p90': float(np.percentile(entropy, 90)),
        # Confidence levels
        'low_entropy_ratio': float((normalized_entropy < 0.1).mean()),  # Very confident
        'high_entropy_ratio': float((normalized_entropy > 0.5).mean()),  # Uncertain
    }


# ==================== Model Evaluation ====================

def evaluate_model(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    model_name: str = "Model",
) -> dict:
    """
    Evaluate a model on the test set.

    Args:
        model: PyTorch model
        dataloader: Test data loader
        device: Device to run on
        model_name: Name for logging

    Returns:
        dict with all evaluation metrics
    """
    model.eval()

    all_preds = []
    all_labels = []
    all_probs = []

    logger.info(f"Evaluating {model_name}...")

    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc=f"  {model_name}", leave=False):
            images = images.to(device)

            logits = model(images)
            probs = F.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    # Basic metrics
    accuracy = accuracy_score(all_labels, all_preds)
    balanced_acc = balanced_accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average='macro')
    macro_precision = precision_score(all_labels, all_preds, average='macro')
    macro_recall = recall_score(all_labels, all_preds, average='macro')

    # Per-class metrics
    per_class_f1 = f1_score(all_labels, all_preds, average=None)
    per_class_precision = precision_score(all_labels, all_preds, average=None)
    per_class_recall = recall_score(all_labels, all_preds, average=None)

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    per_class_accuracy = cm.diagonal() / cm.sum(axis=1)

    # Calibration (ECE)
    calibration = compute_ece(all_probs, all_labels)

    # Entropy statistics
    entropy_stats = compute_entropy_stats(all_probs)

    # Confidence statistics
    confidences = np.max(all_probs, axis=1)
    confidence_stats = {
        'mean': float(np.mean(confidences)),
        'std': float(np.std(confidences)),
        'min': float(np.min(confidences)),
        'max': float(np.max(confidences)),
        'median': float(np.median(confidences)),
    }

    # Correct vs incorrect confidence
    correct_mask = all_preds == all_labels
    if correct_mask.sum() > 0:
        confidence_stats['mean_when_correct'] = float(np.mean(confidences[correct_mask]))
    if (~correct_mask).sum() > 0:
        confidence_stats['mean_when_incorrect'] = float(np.mean(confidences[~correct_mask]))

    return {
        'accuracy': float(accuracy),
        'balanced_accuracy': float(balanced_acc),
        'macro_f1': float(macro_f1),
        'macro_precision': float(macro_precision),
        'macro_recall': float(macro_recall),
        'per_class': {
            cls: {
                'accuracy': float(per_class_accuracy[i]),
                'f1': float(per_class_f1[i]),
                'precision': float(per_class_precision[i]),
                'recall': float(per_class_recall[i]),
                'support': int(cm.sum(axis=1)[i]),
            }
            for i, cls in enumerate(CLASS_NAMES)
        },
        'confusion_matrix': cm.tolist(),
        'calibration': calibration,
        'entropy': entropy_stats,
        'confidence': confidence_stats,
        'n_samples': len(all_labels),
    }


def load_test_data(test_dir: Path, img_size: int = 224, batch_size: int = 32) -> DataLoader:
    """Load test dataset."""
    transform = T.Compose([
        T.Grayscale(num_output_channels=1),
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(mean=[0.485], std=[0.229]),
    ])

    dataset = ImageFolder(str(test_dir), transform=transform)
    logger.info(f"Test dataset: {len(dataset)} samples from {test_dir}")

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True if DEVICE.type == "cuda" else False,
    )

    return dataloader


def get_model_configs() -> dict:
    """Define model configurations to evaluate."""
    return {
        'resnet18_baseline': {
            'name': 'ResNet18 Baseline',
            'backbone': 'resnet18',
            'checkpoints': [
                MODELS_DIR / "autoscanai_resnet18_maxwell_aug_ft_calibrated.pth",
                MODELS_DIR / "autoscanai_resnet18_unified_ft.pth",
                MODELS_DIR / "autoscanai_resnet18_best.pth",
            ],
        },
        'resnet50': {
            'name': 'ResNet50',
            'backbone': 'resnet50',
            'checkpoints': [
                MODELS_DIR / "autoscanai_resnet50_multidomain_aug_ft_calibrated.pth",
                MODELS_DIR / "autoscanai_resnet50_maxwell_aug_ft_calibrated.pth",
                MODELS_DIR / "autoscanai_resnet50_unified_ft.pth",
            ],
        },
        'resnet18_distilled': {
            'name': 'ResNet18 Distilled',
            'backbone': 'resnet18',
            'checkpoints': [
                MODELS_DIR / "autoscanai_resnet18_distilled.pth",
            ],
        },
    }


def run_comparison(args):
    """Run full model comparison."""

    print("\n" + "=" * 70)
    print("  MODEL COMPARISON EVALUATION")
    print("  ResNet18 Baseline vs ResNet50 vs ResNet18 Distilled")
    print("=" * 70)

    # Setup paths
    test_dir = Path(args.test_dir)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not test_dir.exists():
        logger.error(f"Test directory not found: {test_dir}")
        return

    # Load test data
    test_loader = load_test_data(test_dir, batch_size=args.batch_size)

    # Get model configs
    model_configs = get_model_configs()

    # Results storage
    results = {
        'metadata': {
            'timestamp': datetime.now().isoformat(),
            'test_dir': str(test_dir),
            'device': str(DEVICE),
            'n_test_samples': len(test_loader.dataset),
        },
        'models': {},
    }

    # Evaluate each model
    for model_key, config in model_configs.items():
        print(f"\n{'─' * 50}")
        print(f"  {config['name']}")
        print(f"{'─' * 50}")

        # Find existing checkpoint
        checkpoint_path = None
        for ckpt in config['checkpoints']:
            if ckpt.exists():
                checkpoint_path = ckpt
                break

        if checkpoint_path is None:
            logger.warning(f"  No checkpoint found for {config['name']}")
            results['models'][model_key] = {
                'name': config['name'],
                'status': 'checkpoint_not_found',
                'searched_paths': [str(p) for p in config['checkpoints']],
            }
            continue

        logger.info(f"  Checkpoint: {checkpoint_path.name}")

        try:
            # Load model
            model, temperature, detected_backbone = load_model(
                checkpoint_path=checkpoint_path,
                num_classes=4,
                backbone=config['backbone'],
                device=str(DEVICE),
            )

            # Evaluate
            metrics = evaluate_model(model, test_loader, DEVICE, config['name'])

            # Add model info
            metrics['checkpoint'] = checkpoint_path.name
            metrics['backbone'] = detected_backbone
            metrics['temperature'] = temperature
            metrics['name'] = config['name']
            metrics['status'] = 'success'

            # Count parameters
            num_params = sum(p.numel() for p in model.parameters())
            metrics['num_parameters'] = num_params

            results['models'][model_key] = metrics

            # Print summary
            print(f"  Accuracy:          {metrics['accuracy']*100:.2f}%")
            print(f"  Balanced Accuracy: {metrics['balanced_accuracy']*100:.2f}%")
            print(f"  Macro F1:          {metrics['macro_f1']*100:.2f}%")
            print(f"  ECE:               {metrics['calibration']['ece']:.4f}")
            print(f"  Mean Entropy:      {metrics['entropy']['mean']:.4f}")

        except Exception as e:
            logger.error(f"  Failed to evaluate {config['name']}: {e}")
            import traceback
            traceback.print_exc()
            results['models'][model_key] = {
                'name': config['name'],
                'status': 'error',
                'error': str(e),
            }

    # Compute comparison summary
    results['comparison'] = compute_comparison_summary(results['models'])

    # Save results
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    logger.info(f"\nResults saved to: {output_path}")

    # Print comparison table
    print_comparison_table(results)

    return results


def compute_comparison_summary(models: dict) -> dict:
    """Compute comparison summary across models."""
    summary = {
        'metrics_ranking': {},
        'best_model': {},
    }

    metrics_to_compare = [
        ('accuracy', 'higher_better'),
        ('balanced_accuracy', 'higher_better'),
        ('macro_f1', 'higher_better'),
        ('calibration.ece', 'lower_better'),
        ('entropy.mean', 'lower_better'),
    ]

    for metric_path, direction in metrics_to_compare:
        values = {}
        for model_key, model_data in models.items():
            if model_data.get('status') != 'success':
                continue

            # Navigate nested path
            value = model_data
            for key in metric_path.split('.'):
                value = value.get(key, {})

            if isinstance(value, (int, float)):
                values[model_key] = value

        if values:
            # Sort by value
            if direction == 'higher_better':
                sorted_models = sorted(values.items(), key=lambda x: x[1], reverse=True)
            else:
                sorted_models = sorted(values.items(), key=lambda x: x[1])

            summary['metrics_ranking'][metric_path] = [
                {'model': m, 'value': v} for m, v in sorted_models
            ]
            summary['best_model'][metric_path] = sorted_models[0][0]

    return summary


def print_comparison_table(results: dict):
    """Print a formatted comparison table."""

    print("\n" + "=" * 70)
    print("  COMPARISON SUMMARY")
    print("=" * 70)

    models = results['models']
    successful_models = {k: v for k, v in models.items() if v.get('status') == 'success'}

    if not successful_models:
        print("No models successfully evaluated.")
        return

    # Header
    model_names = [m['name'] for m in successful_models.values()]
    header = f"{'Metric':<25}" + "".join(f"{name:>18}" for name in model_names)
    print(header)
    print("-" * len(header))

    # Metrics to display
    metrics = [
        ('Accuracy', 'accuracy', lambda x: f"{x*100:.2f}%"),
        ('Balanced Accuracy', 'balanced_accuracy', lambda x: f"{x*100:.2f}%"),
        ('Macro F1', 'macro_f1', lambda x: f"{x*100:.2f}%"),
        ('Macro Precision', 'macro_precision', lambda x: f"{x*100:.2f}%"),
        ('Macro Recall', 'macro_recall', lambda x: f"{x*100:.2f}%"),
        ('ECE', 'calibration.ece', lambda x: f"{x:.4f}"),
        ('Mean Entropy', 'entropy.mean', lambda x: f"{x:.4f}"),
        ('Mean Confidence', 'confidence.mean', lambda x: f"{x:.4f}"),
        ('Parameters', 'num_parameters', lambda x: f"{x/1e6:.1f}M"),
    ]

    for label, metric_path, formatter in metrics:
        row = f"{label:<25}"
        for model_data in successful_models.values():
            value = model_data
            for key in metric_path.split('.'):
                value = value.get(key, None) if isinstance(value, dict) else None

            if value is not None:
                row += f"{formatter(value):>18}"
            else:
                row += f"{'N/A':>18}"
        print(row)

    # Per-class accuracy
    print("\n" + "-" * 70)
    print("Per-Class Accuracy:")
    for cls in CLASS_NAMES:
        row = f"  {cls:<23}"
        for model_data in successful_models.values():
            acc = model_data.get('per_class', {}).get(cls, {}).get('accuracy')
            if acc is not None:
                row += f"{acc*100:>17.2f}%"
            else:
                row += f"{'N/A':>18}"
        print(row)

    # Confusion matrices
    print("\n" + "-" * 70)
    print("Confusion Matrices:")
    for model_key, model_data in successful_models.items():
        print(f"\n  {model_data['name']}:")
        cm = np.array(model_data['confusion_matrix'])
        print(f"    {'':>12}" + "".join(f"{cls[:4]:>8}" for cls in CLASS_NAMES))
        for i, cls in enumerate(CLASS_NAMES):
            row = f"    {cls:<12}" + "".join(f"{cm[i,j]:>8}" for j in range(len(CLASS_NAMES)))
            print(row)

    # Best model summary
    print("\n" + "-" * 70)
    print("Best Model by Metric:")
    comparison = results.get('comparison', {}).get('best_model', {})
    for metric, best in comparison.items():
        best_name = models.get(best, {}).get('name', best)
        print(f"  {metric:<25} → {best_name}")

    print("\n" + "=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description="Compare ResNet18 baseline, ResNet50, and ResNet18 distilled models"
    )

    parser.add_argument(
        "--test_dir", type=str,
        default=str(ROOT / "data" / "Testing"),
        help="Path to test data directory"
    )
    parser.add_argument(
        "--output", type=str,
        default=str(ROOT / "reports" / "model_comparison.json"),
        help="Output JSON file path"
    )
    parser.add_argument(
        "--batch_size", type=int, default=32,
        help="Batch size for evaluation"
    )

    args = parser.parse_args()

    run_comparison(args)


if __name__ == "__main__":
    main()
