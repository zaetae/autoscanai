#!/usr/bin/env python3
"""
Uncertainty Evaluation Script for AutoScanAI

Computes calibration and uncertainty quality metrics:
1. Expected Calibration Error (ECE)
2. Reliability diagram data (bin statistics)
3. Coverage vs Accuracy curve for selective prediction
4. Brier score

Usage:
    python scripts/eval_uncertainty.py --data-dir data/test_images
    python scripts/eval_uncertainty.py --data-dir data/kaggle_sartaj/Testing --output results/calibration

Author: AutoScanAI Team
"""

import sys
import argparse
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional
import numpy as np
from collections import defaultdict

# Add src to path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

import torch
from PIL import Image
from tqdm import tqdm


# =============================================================================
# CALIBRATION METRICS
# =============================================================================

def compute_ece(
    confidences: np.ndarray,
    predictions: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15
) -> Tuple[float, Dict]:
    """
    Compute Expected Calibration Error (ECE).

    ECE = sum_b (|B_b|/N) * |acc(B_b) - conf(B_b)|

    Args:
        confidences: [N] array of confidence scores (max prob)
        predictions: [N] array of predicted class indices
        labels: [N] array of true class indices
        n_bins: Number of bins for calibration

    Returns:
        ece: Expected Calibration Error
        bin_stats: Dictionary with per-bin statistics
    """
    confidences = np.asarray(confidences)
    predictions = np.asarray(predictions)
    labels = np.asarray(labels)

    N = len(confidences)
    if N == 0:
        return 0.0, {}

    # Create bins
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_stats = {
        'bin_boundaries': bin_boundaries.tolist(),
        'bins': []
    }

    ece = 0.0

    for i in range(n_bins):
        lower = bin_boundaries[i]
        upper = bin_boundaries[i + 1]

        # Find samples in this bin
        if i == n_bins - 1:
            # Include upper bound for last bin
            in_bin = (confidences >= lower) & (confidences <= upper)
        else:
            in_bin = (confidences >= lower) & (confidences < upper)

        bin_size = in_bin.sum()

        if bin_size > 0:
            bin_accuracy = (predictions[in_bin] == labels[in_bin]).mean()
            bin_confidence = confidences[in_bin].mean()
            gap = abs(bin_accuracy - bin_confidence)
            ece += (bin_size / N) * gap
        else:
            bin_accuracy = 0.0
            bin_confidence = (lower + upper) / 2
            gap = 0.0

        bin_stats['bins'].append({
            'bin_idx': i,
            'lower': float(lower),
            'upper': float(upper),
            'count': int(bin_size),
            'accuracy': float(bin_accuracy),
            'confidence': float(bin_confidence),
            'gap': float(gap)
        })

    return float(ece), bin_stats


def compute_mce(
    confidences: np.ndarray,
    predictions: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15
) -> float:
    """
    Compute Maximum Calibration Error (MCE).

    MCE = max_b |acc(B_b) - conf(B_b)|

    Args:
        confidences: [N] array of confidence scores
        predictions: [N] array of predicted class indices
        labels: [N] array of true class indices
        n_bins: Number of bins

    Returns:
        mce: Maximum Calibration Error
    """
    _, bin_stats = compute_ece(confidences, predictions, labels, n_bins)

    max_gap = 0.0
    for bin_info in bin_stats['bins']:
        if bin_info['count'] > 0:
            max_gap = max(max_gap, bin_info['gap'])

    return float(max_gap)


def compute_brier_score(
    probs: np.ndarray,
    labels: np.ndarray
) -> float:
    """
    Compute Brier score (mean squared error of probabilities).

    Brier = (1/N) * sum_i sum_c (p_ic - y_ic)^2

    Args:
        probs: [N, C] array of predicted probabilities
        labels: [N] array of true class indices

    Returns:
        brier: Brier score (lower is better)
    """
    N, C = probs.shape

    # One-hot encode labels
    y_onehot = np.zeros((N, C))
    y_onehot[np.arange(N), labels] = 1

    # Compute Brier score
    brier = np.mean(np.sum((probs - y_onehot) ** 2, axis=1))

    return float(brier)


# =============================================================================
# SELECTIVE PREDICTION (Coverage vs Accuracy)
# =============================================================================

def compute_coverage_accuracy_curve(
    confidences: np.ndarray,
    predictions: np.ndarray,
    labels: np.ndarray,
    n_points: int = 20
) -> Dict:
    """
    Compute coverage vs accuracy curve for selective prediction.

    At each threshold, compute:
    - Coverage: fraction of samples with confidence >= threshold
    - Accuracy: accuracy on covered samples

    Args:
        confidences: [N] array of confidence scores
        predictions: [N] array of predicted class indices
        labels: [N] array of true class indices
        n_points: Number of threshold points

    Returns:
        Dictionary with curve data
    """
    confidences = np.asarray(confidences)
    predictions = np.asarray(predictions)
    labels = np.asarray(labels)

    N = len(confidences)
    if N == 0:
        return {'thresholds': [], 'coverages': [], 'accuracies': []}

    # Sort by confidence descending
    sorted_idx = np.argsort(-confidences)
    sorted_correct = (predictions == labels)[sorted_idx]
    sorted_conf = confidences[sorted_idx]

    thresholds = []
    coverages = []
    accuracies = []

    # Compute at various coverage levels
    for coverage_target in np.linspace(0.05, 1.0, n_points):
        n_covered = int(coverage_target * N)
        if n_covered == 0:
            continue

        # Get threshold at this coverage
        threshold = sorted_conf[n_covered - 1]

        # Compute accuracy on covered samples
        covered_correct = sorted_correct[:n_covered]
        accuracy = covered_correct.mean()

        thresholds.append(float(threshold))
        coverages.append(float(n_covered / N))
        accuracies.append(float(accuracy))

    # Also compute AUC for coverage-accuracy
    if len(coverages) >= 2:
        # Use scipy.integrate.trapezoid or numpy's trapezoid (newer) / trapz (older)
        try:
            from scipy.integrate import trapezoid
            auc = trapezoid(accuracies, coverages)
        except ImportError:
            # Fallback for older scipy/numpy
            try:
                auc = np.trapezoid(accuracies, coverages)
            except AttributeError:
                auc = np.trapz(accuracies, coverages)
    else:
        auc = 0.0

    return {
        'thresholds': thresholds,
        'coverages': coverages,
        'accuracies': accuracies,
        'auc': float(auc)
    }


# =============================================================================
# DATASET LOADING
# =============================================================================

def load_dataset_from_folder(
    data_dir: Path,
    class_names: List[str] = None
) -> Tuple[List[Path], List[int]]:
    """
    Load image paths and labels from a folder structure.

    Expected structure:
    data_dir/
        glioma/
            image1.jpg
            ...
        meningioma/
            ...

    Args:
        data_dir: Root directory
        class_names: List of class names (folder names)

    Returns:
        image_paths: List of image paths
        labels: List of class indices
    """
    if class_names is None:
        class_names = ['glioma', 'meningioma', 'notumor', 'pituitary']

    image_paths = []
    labels = []

    for class_idx, class_name in enumerate(class_names):
        class_dir = data_dir / class_name
        if not class_dir.exists():
            # Try alternate names
            alt_names = [
                class_name.lower(),
                class_name.capitalize(),
                class_name.upper(),
                class_name.replace('_', ' '),
                'no_tumor' if class_name == 'notumor' else class_name,
                'no tumor' if class_name == 'notumor' else class_name,
            ]
            for alt in alt_names:
                alt_dir = data_dir / alt
                if alt_dir.exists():
                    class_dir = alt_dir
                    break
            else:
                print(f"Warning: Class directory not found: {class_dir}")
                continue

        # Find images
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']:
            for img_path in class_dir.glob(ext):
                image_paths.append(img_path)
                labels.append(class_idx)

    return image_paths, labels


# =============================================================================
# MAIN EVALUATION
# =============================================================================

def run_evaluation(
    data_dir: Path,
    output_dir: Path,
    use_mc_dropout: bool = False,
    use_tta: bool = False,
    device_str: str = 'auto',
    max_samples: int = None,
    verbose: bool = True
) -> Dict:
    """
    Run full uncertainty evaluation on a dataset.

    Args:
        data_dir: Directory with test images
        output_dir: Directory to save results
        use_mc_dropout: Use MC Dropout for uncertainty
        use_tta: Use TTA for uncertainty
        device_str: Device string ('auto', 'cpu', 'cuda', 'mps')
        max_samples: Limit number of samples (for testing)
        verbose: Print progress

    Returns:
        Dictionary with all evaluation metrics
    """
    from stage1_loader import load_stage1_models, get_class_names
    from uncertainty_quantification import (
        estimate_uncertainty,
        ensemble_uncertainty,
        UncertaintyConfig
    )

    # Setup
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Device
    if device_str == 'auto':
        if torch.cuda.is_available():
            device = torch.device('cuda')
        elif torch.backends.mps.is_available():
            device = torch.device('mps')
        else:
            device = torch.device('cpu')
    else:
        device = torch.device(device_str)

    if verbose:
        print(f"Device: {device}")

    # Load models
    if verbose:
        print("Loading models...")
    models_dir = ROOT / "models"
    models_info = load_stage1_models(models_dir, device, verbose=verbose)

    class_names = get_class_names()

    # Prepare model list for ensemble
    models_list = [
        (models_info['Maxwell']['model'], models_info['Maxwell']['T']),
        (models_info['Multidomain']['model'], models_info['Multidomain']['T']),
        (models_info['Motion']['model'], models_info['Motion']['T']),
    ]
    weights = [2.0, 2.0, 1.0]

    # Load dataset
    if verbose:
        print(f"Loading dataset from {data_dir}...")
    image_paths, labels = load_dataset_from_folder(data_dir, class_names)

    if len(image_paths) == 0:
        raise ValueError(f"No images found in {data_dir}")

    if max_samples and len(image_paths) > max_samples:
        # Random subset
        np.random.seed(42)
        indices = np.random.choice(len(image_paths), max_samples, replace=False)
        image_paths = [image_paths[i] for i in indices]
        labels = [labels[i] for i in indices]

    if verbose:
        print(f"Found {len(image_paths)} images")
        for i, name in enumerate(class_names):
            count = sum(1 for l in labels if l == i)
            print(f"  {name}: {count}")

    # Run inference
    if verbose:
        print("\nRunning inference...")

    all_probs = []
    all_predictions = []
    all_confidences = []
    all_entropies = []
    all_labels = []
    all_results = []

    config = UncertaintyConfig()

    for img_path, label in tqdm(zip(image_paths, labels), total=len(image_paths), disable=not verbose):
        try:
            img = Image.open(img_path).convert('L')

            # Run ensemble uncertainty
            method = 'ensemble'
            if use_mc_dropout:
                method = 'ensemble_mc_dropout'

            result = ensemble_uncertainty(
                models_list,
                img,
                device,
                weights=weights,
                class_names=class_names,
                use_mc_dropout=use_mc_dropout,
                config=config
            )

            all_probs.append(result.mean_probs)
            all_predictions.append(result.predicted_class)
            all_confidences.append(result.confidence)
            all_entropies.append(result.predictive_entropy)
            all_labels.append(label)

            all_results.append({
                'path': str(img_path),
                'true_label': label,
                'true_class': class_names[label],
                'predicted_class': result.predicted_class,
                'predicted_name': result.class_name,
                'correct': result.predicted_class == label,
                'confidence': result.confidence,
                'entropy': result.predictive_entropy,
                'mutual_information': result.mutual_information,
                'reliability_badge': result.reliability_badge
            })

        except Exception as e:
            print(f"Error processing {img_path}: {e}")
            continue

    # Convert to arrays
    all_probs = np.array(all_probs)
    all_predictions = np.array(all_predictions)
    all_confidences = np.array(all_confidences)
    all_entropies = np.array(all_entropies)
    all_labels = np.array(all_labels)

    # Compute metrics
    if verbose:
        print("\nComputing metrics...")

    # Accuracy
    accuracy = (all_predictions == all_labels).mean()

    # ECE
    ece, reliability_diagram = compute_ece(all_confidences, all_predictions, all_labels)

    # MCE
    mce = compute_mce(all_confidences, all_predictions, all_labels)

    # Brier score
    brier = compute_brier_score(all_probs, all_labels)

    # Coverage-accuracy curve
    coverage_curve = compute_coverage_accuracy_curve(all_confidences, all_predictions, all_labels)

    # Per-class metrics
    per_class_metrics = {}
    for class_idx, class_name in enumerate(class_names):
        mask = all_labels == class_idx
        if mask.sum() > 0:
            class_acc = (all_predictions[mask] == all_labels[mask]).mean()
            class_conf = all_confidences[mask].mean()
            class_entropy = all_entropies[mask].mean()
            per_class_metrics[class_name] = {
                'count': int(mask.sum()),
                'accuracy': float(class_acc),
                'mean_confidence': float(class_conf),
                'mean_entropy': float(class_entropy)
            }

    # Reliability badge distribution
    badge_counts = defaultdict(int)
    for r in all_results:
        badge_counts[r['reliability_badge']] += 1
    badge_distribution = dict(badge_counts)

    # Compile results
    results = {
        'metadata': {
            'timestamp': datetime.now().isoformat(),
            'data_dir': str(data_dir),
            'num_samples': len(all_labels),
            'method': 'ensemble_mc_dropout' if use_mc_dropout else 'ensemble',
            'device': str(device)
        },
        'overall_metrics': {
            'accuracy': float(accuracy),
            'ece': float(ece),
            'mce': float(mce),
            'brier_score': float(brier),
            'mean_confidence': float(all_confidences.mean()),
            'mean_entropy': float(all_entropies.mean())
        },
        'reliability_diagram': reliability_diagram,
        'coverage_accuracy': coverage_curve,
        'per_class_metrics': per_class_metrics,
        'badge_distribution': badge_distribution,
        'per_sample_results': all_results
    }

    # Print summary
    if verbose:
        print("\n" + "=" * 60)
        print("UNCERTAINTY EVALUATION RESULTS")
        print("=" * 60)
        print(f"\nOverall Metrics:")
        print(f"  Accuracy:        {accuracy:.4f} ({accuracy*100:.1f}%)")
        print(f"  ECE:             {ece:.4f}")
        print(f"  MCE:             {mce:.4f}")
        print(f"  Brier Score:     {brier:.4f}")
        print(f"  Mean Confidence: {all_confidences.mean():.4f}")
        print(f"  Mean Entropy:    {all_entropies.mean():.4f}")
        print(f"\nReliability Badge Distribution:")
        for badge, count in sorted(badge_distribution.items()):
            pct = count / len(all_labels) * 100
            print(f"  {badge}: {count} ({pct:.1f}%)")
        print(f"\nCoverage-Accuracy AUC: {coverage_curve['auc']:.4f}")
        print("=" * 60)

    # Save results
    results_path = output_dir / "calibration_metrics.json"
    with open(results_path, 'w') as f:
        # Convert numpy types for JSON
        def convert(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, np.integer):
                return int(obj)
            if isinstance(obj, np.floating):
                return float(obj)
            return obj

        json.dump(results, f, indent=2, default=convert)

    if verbose:
        print(f"\nResults saved to: {results_path}")

    # Save reliability diagram as CSV
    diagram_path = output_dir / "reliability_diagram.csv"
    with open(diagram_path, 'w') as f:
        f.write("bin_idx,lower,upper,count,accuracy,confidence,gap\n")
        for bin_info in reliability_diagram['bins']:
            f.write(f"{bin_info['bin_idx']},{bin_info['lower']:.4f},{bin_info['upper']:.4f},")
            f.write(f"{bin_info['count']},{bin_info['accuracy']:.4f},")
            f.write(f"{bin_info['confidence']:.4f},{bin_info['gap']:.4f}\n")

    if verbose:
        print(f"Reliability diagram saved to: {diagram_path}")

    # Save coverage curve as CSV
    coverage_path = output_dir / "coverage_accuracy.csv"
    with open(coverage_path, 'w') as f:
        f.write("threshold,coverage,accuracy\n")
        for t, c, a in zip(coverage_curve['thresholds'],
                          coverage_curve['coverages'],
                          coverage_curve['accuracies']):
            f.write(f"{t:.4f},{c:.4f},{a:.4f}\n")

    if verbose:
        print(f"Coverage curve saved to: {coverage_path}")

    return results


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate uncertainty calibration on a test dataset"
    )
    parser.add_argument(
        '--data-dir', '-d',
        type=Path,
        required=True,
        help="Directory with test images (class subfolders)"
    )
    parser.add_argument(
        '--output', '-o',
        type=Path,
        default=ROOT / "results" / "calibration",
        help="Output directory for results"
    )
    parser.add_argument(
        '--mc-dropout',
        action='store_true',
        help="Use MC Dropout for uncertainty estimation"
    )
    parser.add_argument(
        '--tta',
        action='store_true',
        help="Use Test-Time Augmentation"
    )
    parser.add_argument(
        '--device',
        type=str,
        default='auto',
        choices=['auto', 'cpu', 'cuda', 'mps'],
        help="Device to use"
    )
    parser.add_argument(
        '--max-samples',
        type=int,
        default=None,
        help="Maximum number of samples (for testing)"
    )
    parser.add_argument(
        '--quiet', '-q',
        action='store_true',
        help="Suppress output"
    )

    args = parser.parse_args()

    results = run_evaluation(
        data_dir=args.data_dir,
        output_dir=args.output,
        use_mc_dropout=args.mc_dropout,
        use_tta=args.tta,
        device_str=args.device,
        max_samples=args.max_samples,
        verbose=not args.quiet
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
